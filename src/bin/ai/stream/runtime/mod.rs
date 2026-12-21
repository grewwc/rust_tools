use super::inline_recovery::{
    collect_valid_tool_calls, ensure_tool_calls_section_open, normalize_inline_tool_call_markup,
    recover_inline_tool_calls,
};
use std::cell::RefCell;
use std::io::{self, IsTerminal, Write};
use std::time::{Duration, Instant};

use crate::ai::{
    config_schema::AiConfig,
    driver::{print::sanitize_for_terminal, runtime_ctx},
    models,
    provider::{self, ProviderAdapter},
    request::{StreamChunk, merge_reasoning_fragments},
    theme::{self, RESET},
    types::{App, StreamOutcome, StreamResult, take_stream_cancelled},
};
use crate::commonw::configw;

use super::{
    MarkdownStreamRenderer, PROVIDER_CONTROL_LEAK_FINISH_REASON,
    extract::{
        StreamTextEvent, extract_chunk_events_streaming, flush_hidden_meta, normalize_stream_text,
        push_text_with_hidden_meta,
    },
    framing, normalize,
    render::markdown::{
        clamp_line_to_terminal_row, clamp_line_to_terminal_row_with_reserve,
        live_preview_cursor_rows, raw_terminal_rows, wrap_line_to_terminal_rows_with_reserve,
    },
    splitter::{InternalToolCallStreamEvent, StreamSplitSegment},
    state::{
        StreamChunkStep, StreamContentState, StreamMarkers, StreamProcessingState,
        TerminalDedupeState, ToolCallBuilder, response_server_text_mismatch,
    },
    wire_log::WireOutcomeNote,
};
mod driver;
mod fold_render;
mod hints;
mod metrics;
mod quality;
mod tool_calls;

pub(super) use driver::*;
pub(super) use fold_render::*;
pub(super) use hints::*;
use metrics::*;
pub(super) use quality::*;
use tool_calls::*;

// Slices under runtime/ still address their old sibling modules via `super::state` and
// `super::side_note_input` (before the split those paths resolved through `runtime`
// itself). Re-bind the sibling module names here so the moved code keeps resolving
// without per-file path edits.
use crate::ai::stream::side_note_input;
use crate::ai::stream::state;

/// Maximum number of decode errors before giving up and returning partial content
/// Delay in milliseconds between retry attempts on transient errors
/// Grace window after an OpenAI-compatible `finish_reason` chunk. Some backends
/// do not emit `[DONE]` or close the HTTP body, while others can still send a
/// final snapshot immediately after the finish chunk.

/// Silence allowance on a connection with no provider-declared work in progress.
///
/// This stays a *connection* bound: a stream that already delivered something is worth preserving through a quiet
/// stretch, but not indefinitely — after this much silence it is treated as stalled and the attempt replays
/// through the retry ladder. Healthy streams on this wire keep refreshing it (visible text, reasoning summaries,
/// tool-argument deltas, item open/close events), so a provider that really stopped sending is discovered
/// quickly. Silences that are *expected* because the provider declared work are covered by
/// `STREAM_DECLARED_ITEM_TIMEOUT_SECS` instead of by widening this bound.
///
/// A model whose gateway hides long stretches of work behind silence without opening an output item may widen
/// this default per model (`stream_silence_timeout_secs` in the model registry).
/// Silence allowance while the provider holds an open output item (`response.output_item.added` without its
/// matching `.done`).
///
/// An open item is the provider's own declaration that work is under way, and both shapes this wire produces can
/// then stay completely quiet: hidden thinking streams no content at all (measured 111s of total wire silence
/// inside one reasoning item, and ~285s before the first output item, on muse-spark-1.3 at xhigh effort), and a
/// large tool-argument payload is generated server-side before it is delivered (a 20KB `write_file` argument
/// arrives as a single late delta).
///
/// Only that declared state gets the allowance: with no item open, silence is still cut by the connection bound
/// above, so a dead connection is normally discovered in seconds rather than minutes. Inside an open item a dead
/// connection is indistinguishable from a slow provider — no bytes arrive either way — so this is the accepted
/// cost of not discarding healthy generations; `MAX_TOOL_ARG_BYTES` and the tool-argument stall bound below stay
/// as the runaway guards for tool calls.
/// Tool-call argument stall timeout: an absolute bound on how long one tool call may stay open, even if the provider
/// keeps trickling argument deltas (the silence allowance only catches total silence; a server sending one small
/// delta every few minutes refreshes the meaningful-progress timer forever, leaving the terminal stuck on
/// "receiving `tool` arguments…" — observed incident: an apply_patch call whose arguments never completed for 13+
/// minutes). Generating the arguments of a large artifact is legitimate work that can take minutes, so this is a
/// backstop against a stream that never finishes, not a normal-path timeout; `MAX_TOOL_ARG_BYTES` remains the primary
/// runaway guard. On expiry the open call is dropped and the attempt replays through the truncation path.
/// First-chunk timeout: the request was sent but the server never sends the first byte (queued, stuck gateway, ...).
/// A stream that produced nothing yet gets this window: unlike a stall after work has been delivered, there is nothing
/// to preserve, so the retry may start earlier than a post-progress stall. It is still wide enough for a gateway that
/// queues the request before it starts generating — a slow first byte is not a dead connection.
/// Default visible-window height for `thinking` in the terminal. Only affects display, not reasoning accumulation.
/// Streaming shows the most recent N lines (default 2); when thinking ends, `finalize_fold` forces a pure-summary
/// fold (redraws with a 0-line window) so conclusions/questions restated at the tail of thinking are not shown twice
/// alongside the final answer in the terminal.
/// Physical rows the live fold window reserves outside its body budget: the anchored header (1), the fold-summary
/// marker (1), and one row of headroom so the cursor never sits on the very bottom row. Bounding the body to
/// `viewport_rows - this` keeps the whole window (header + body) inside the visible viewport, so the relative-cursor
/// erase (`\x1b[nA`) in `erase_fold_body` always reaches the top body row instead of being clamped at the viewport
/// top once the window scrolls into scrollback — the root cause of stacked `… more` / `… N earlier lines` markers.
/// Indentation for folded thinking/subagent bodies: header/footer use 2 spaces, body is indented one more level.
/// Terminals usually wrap at the right edge with delayed-wrap; folded redraws always leave two extra columns so that
/// a missing terminal flag or a one-column width/char-width drift cannot trigger an implicit wrap that was not counted
/// in cursor-up, leaving residue from the old window under the `✓`.
/// Shortest repeated fragment and decision count for reasoning-stream degeneration. Only reasoning is checked, so
/// legitimately repeated body the model was asked to produce (tables, code, test data) is not misjudged as degeneration.
/// Cap on accumulated streaming tool-call arguments (total across all tool calls in one turn).
/// Once the model opens a tool call it should close quickly; if arguments keep growing until the cap is hit (e.g.
/// an endless loop concatenating the same body in apply_patch), the output has degenerated. Existing degeneration
/// detection only covers reasoning/assistant text, not tool arguments; this total cap is a backstop against infinite waits and memory growth.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct StreamPayloadOutcome {
    should_stop: bool,
    meaningful_progress: bool,
    /// True when the payload contributed progress other than hidden reasoning
    /// (visible content, finish/control markers, tool activity). The watchdog
    /// refreshes such progress unconditionally; reasoning-only progress is gated
    /// on `MIN_REASONING_ACTIVITY_TOKENS_PER_SEC`.
    non_reasoning_progress: bool,
}

impl StreamPayloadOutcome {
    fn stop() -> Self {
        Self {
            should_stop: true,
            meaningful_progress: false,
            non_reasoning_progress: false,
        }
    }

    fn stop_with_progress() -> Self {
        Self {
            should_stop: true,
            meaningful_progress: true,
            non_reasoning_progress: true,
        }
    }

    fn continue_without_progress() -> Self {
        Self {
            should_stop: false,
            meaningful_progress: false,
            non_reasoning_progress: false,
        }
    }
}

/// Silence allowance for the current stream state.
///
/// A held open output item is a state the provider declared, so it selects the declared-item allowance (reasoning
/// items stream no content while they are open, and an open `function_call` item is an argument payload being
/// generated server-side). Every other case is a connection bound: anything delivered makes the stream worth
/// preserving through a quiet stretch, while a stream that has produced nothing at all gets the first-chunk window
/// (`STREAM_FIRST_CHUNK_TIMEOUT_SECS`): nothing has been delivered to preserve, but a queued first byte may still be
/// on its way. Empty packets, usage-only and heartbeat events do not refresh the timer, so a provider pushing useless
/// packets cannot keep the stream open forever.
///
/// A model may widen the connection bound through the registry (`stream_silence_timeout_secs`); the declared-item
/// and first-chunk allowances stay global.
fn stream_silence_timeout_secs(state: &StreamProcessingState) -> u64 {
    if state.content.open_output_items > 0 {
        return STREAM_DECLARED_ITEM_TIMEOUT_SECS;
    }
    let produced_something = !state.content.assistant_text.is_empty()
        || !state.content.tool_calls_map.is_empty()
        || state.content.finish_reason_seen;
    if produced_something {
        state
            .model_silence_timeout_secs
            .unwrap_or(STREAM_IDLE_TIMEOUT_SECS)
    } else {
        STREAM_FIRST_CHUNK_TIMEOUT_SECS
    }
}

fn should_refresh_stream_progress(
    meaningful_progress: bool,
    assistant_chars_before: usize,
    assistant_chars_after: usize,
    has_tool_calls: bool,
) -> bool {
    meaningful_progress
        && (assistant_chars_before == 0
            || assistant_chars_after > assistant_chars_before
            || has_tool_calls)
}

/// Whether estimated reasoning activity since the last watchdog refresh sustains
/// the minimum token rate. Hidden reasoning below the floor (for example one token
/// per 30s) must not keep the stream parked: it falls back to the normal silence
/// bound so the attempt retries instead of waiting indefinitely on a trickle.
fn reasoning_activity_rate_meets_floor(milli_tokens: u64, elapsed: Duration) -> bool {
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    milli_tokens >= elapsed_ms.saturating_mul(MIN_REASONING_ACTIVITY_TOKENS_PER_SEC)
}

/// Whether one processed stream step should extend the idle watchdog.
///
/// Deliverable progress and provider control/non-reasoning progress refresh the timer
/// immediately (as before). A step whose only progress is hidden reasoning (rendered
/// reasoning-text deltas or captured reasoning items) refreshes only when the estimated
/// reasoning activity since the previous refresh meets the minimum token rate, so a
/// healthy slow-thinking stream keeps running while a token every 30s does not keep
/// the attempt parked.
fn should_extend_watchdog(
    meaningful_progress: bool,
    non_reasoning_progress: bool,
    deliverable_progress: bool,
    reasoning_progress: bool,
    assistant_chars_before: usize,
    assistant_chars_after: usize,
    has_tool_calls: bool,
    reasoning_milli_since_refresh: u64,
    since_refresh: Duration,
) -> bool {
    let progressed = should_refresh_stream_progress(
        meaningful_progress || reasoning_progress,
        assistant_chars_before,
        assistant_chars_after,
        has_tool_calls,
    );
    if !progressed {
        return false;
    }
    let reasoning_only = reasoning_progress && !deliverable_progress && !non_reasoning_progress;
    !reasoning_only
        || reasoning_activity_rate_meets_floor(reasoning_milli_since_refresh, since_refresh)
}

fn initial_stream_processing_state(app: &App) -> StreamProcessingState {
    let mut state = StreamProcessingState::with_filters(app.hooks.stream_filters().clone());
    state.wire_log.arm(&app.current_model);
    state.model_silence_timeout_secs = models::stream_silence_timeout_for_model(&app.current_model);
    state
}

/// Mark the attempt as productive when visible text or tool-call arguments grew
/// since `assistant_len_before` / `tool_arg_bytes_before`. Reasoning and provider
/// lifecycle markers keep the idle watchdog alive but do not count as deliverable
/// progress, so a long hidden-reasoning replay is not retried indefinitely.
fn note_deliverable_progress(
    state: &mut StreamProcessingState,
    assistant_len_before: usize,
    tool_arg_bytes_before: usize,
) -> bool {
    if state.content.assistant_text.len() > assistant_len_before
        || total_tool_arg_bytes(&state.content) > tool_arg_bytes_before
    {
        state.content.had_meaningful_progress = true;
        true
    } else {
        false
    }
}

pub(super) async fn stream_response(
    app: &mut App,
    response: &mut reqwest::Response,
    current_history: &mut String,
    terminal_dedupe_candidate: Option<&str>,
    attempt_progress: &mut bool,
) -> Result<StreamResult, Box<dyn std::error::Error>> {
    let mut markers = StreamMarkers::new();
    let mut state = initial_stream_processing_state(app);
    state.render.terminal_dedupe = terminal_dedupe_candidate
        .map(str::trim)
        .filter(|candidate| !candidate.is_empty())
        .map(|candidate| TerminalDedupeState {
            candidate: candidate.to_string(),
            buffered_terminal_output: String::new(),
        });
    // Reasoners with a prefilled `thinking` template inline their chain in the content channel and only close with a dangling
    // `response`, never producing reasoning_content. Arm the splitter for such models to pull leaked
    // reasoning back into reasoning, so the chain is not dumped into visible body together with the final answer.
    if models::reasoning_in_content_enabled(&app.current_model) {
        state.content.content_think_demuxer.arm();
    }
    configure_thinking_fold(&mut state);
    configure_subagent_preview_fold(app, &mut state, &mut markers);
    // A completed answer is provisional until the driver's completion/citation
    // gates accept it. Keep assistant prose transactional while preserving live
    // thinking and tool activity.
    state.render.defer_assistant_body = runtime_ctx::terminal_output_enabled();
    let adapter = provider::adapter_for(
        models::model_adapter(&app.current_model),
        &models::endpoint_for_model(&app.current_model, &app.config.endpoint),
    );
    state.wire_log.set_wire(adapter.label());

    if should_show_waiting_hint(app) {
        print_waiting_hint(&mut state)?;
    }

    let mut last_meaningful_progress_at = Instant::now();
    let mut reasoning_activity_milli = state.content.reasoning_activity_milli_tokens();
    let mut reasoning_milli_at_refresh = reasoning_activity_milli;
    let mut idle_timeout_secs = None;
    let mut tool_args_open_at = None;
    let mut tool_args_absolute_open_at = None;
    let mut last_tool_arg_bytes = 0usize;
    let mut tool_args_stalled = false;

    while !app.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
        if let Some(result) = immediate_cancel_result(app, &mut state) {
            return Ok(result);
        }

        // A tool call that stops growing for too long is a stalled stream. Growing argument
        // bytes reset the growth window, so a long file write that keeps delivering tokens is
        // not cut at a fixed duration; a separate absolute bound still stops a pathological
        // trickle that never reaches MAX_TOOL_ARG_BYTES. On expiry fall through to the same
        // truncation path as the idle timeout (drops the unconfirmed tool call and retries).
        let now = Instant::now();
        let tool_arg_bytes = total_tool_arg_bytes(&state.content);
        tool_args_open_at = update_tool_args_open_at(
            &state.content,
            tool_args_open_at,
            tool_arg_bytes,
            &mut last_tool_arg_bytes,
            now,
        );
        tool_args_absolute_open_at = update_tool_args_absolute_open_at(
            &state.content,
            tool_args_absolute_open_at,
            now,
        );
        let tool_args_stall_timeout = if tool_args_stream_stalled(
            tool_args_open_at,
            now,
            Duration::from_secs(STREAM_TOOL_ARGS_STALL_TIMEOUT_SECS),
        ) {
            Some(STREAM_TOOL_ARGS_STALL_TIMEOUT_SECS)
        } else if tool_args_stream_stalled(
            tool_args_absolute_open_at,
            now,
            Duration::from_secs(STREAM_TOOL_ARGS_ABSOLUTE_TIMEOUT_SECS),
        ) {
            Some(STREAM_TOOL_ARGS_ABSOLUTE_TIMEOUT_SECS)
        } else {
            None
        };
        if let Some(timeout_secs) = tool_args_stall_timeout {
            tool_args_stalled = true;
            idle_timeout_secs = Some(timeout_secs);
            break;
        }

        let timeout_secs = stream_silence_timeout_secs(&state);
        // A provider-declared end (`response.completed`, or a stop declared as incomplete) also ends
        // the response, so only the grace window is still waited for: a socket that stays open after
        // the provider said the response is over cannot be read as a stalled stream and discard
        // delivered tool calls.
        let chunk_result = if state.content.finish_reason_seen
            || state.content.response_completed
            || state.content.response_incomplete
        {
            tokio::select! {
                chunk = response.chunk() => chunk,
                _ = wait_for_interrupt(app) => {
                    return Ok(cancelled_stream_result(&mut state));
                }
                _ = tokio::time::sleep(Duration::from_millis(FINISH_REASON_GRACE_MS)) => break,
            }
        } else {
            let idle_remaining = Duration::from_secs(timeout_secs)
                .saturating_sub(last_meaningful_progress_at.elapsed());
            tokio::select! {
                chunk = response.chunk() => chunk,
                _ = wait_for_interrupt(app) => {
                    return Ok(cancelled_stream_result(&mut state));
                }
                _ = tokio::time::sleep(idle_remaining) => {
                    idle_timeout_secs = Some(timeout_secs);
                    break;
                }
            }
        };

        let assistant_chars_before = state.content.assistant_text.len();
        let tool_arg_bytes_before = total_tool_arg_bytes(&state.content);
        let step = match process_chunk_result(
            app,
            current_history,
            &markers,
            &mut state,
            adapter,
            chunk_result,
        )
        .await
        {
            Ok(step) => step,
            Err(err) => {
                // Only `finalize` erases the fold's live header and body, and each attempt renders
                // through its own fresh state. Aborting on a stream error would leave a
                // `○ thinking · ...` row on screen that the next attempt's fold stacks a second
                // header below. Settle the fold before propagating the error.
                let _ = finalize_thinking_fold(&mut state);
                return Err(err.into());
            }
        };

        let deliverable_progress =
            note_deliverable_progress(&mut state, assistant_chars_before, tool_arg_bytes_before);
        if deliverable_progress {
            *attempt_progress = true;
        }

        let reasoning_milli_now = state.content.reasoning_activity_milli_tokens();
        let reasoning_progress = reasoning_milli_now > reasoning_activity_milli;
        reasoning_activity_milli = reasoning_milli_now;

        match step {
            StreamChunkStep::Continue {
                meaningful_progress,
                non_reasoning_progress,
            } => {
                if should_extend_watchdog(
                    meaningful_progress,
                    non_reasoning_progress,
                    deliverable_progress,
                    reasoning_progress,
                    assistant_chars_before,
                    state.content.assistant_text.len(),
                    !state.content.tool_calls_map.is_empty(),
                    reasoning_milli_now.saturating_sub(reasoning_milli_at_refresh),
                    last_meaningful_progress_at.elapsed(),
                ) {
                    last_meaningful_progress_at = Instant::now();
                    reasoning_milli_at_refresh = reasoning_milli_now;
                }
            }
            StreamChunkStep::Stop => break,
            StreamChunkStep::Return(result) => {
                // `Return` leaves the loop without going through the normal tail, and only fold
                // finalize erases the fold's live header/body; settle here so an aborted attempt
                // cannot leave a stale `○ thinking` row above the next attempt's output.
                let _ = finalize_thinking_fold(&mut state);
                return Ok(result);
            }
        }
    }

    let tail = match process_pending_tail(
        app,
        current_history,
        &markers,
        &mut state,
        adapter,
        attempt_progress,
    )
    .await
    {
        Ok(tail) => tail,
        Err(err) => {
            // Same as the chunk loop above: an error here aborts the attempt while the thinking
            // fold is still live on screen, leaving a header for the next attempt to stack on.
            let _ = finalize_thinking_fold(&mut state);
            return Err(err.into());
        }
    };
    if let Some(result) = tail {
        return Ok(result);
    }

    // A provider-declared end (a completion, or a declared incomplete stop) already delivered
    // everything it had, so silence after it is the socket closing rather than a stream failure, and
    // must not be reported as one. A stalled tool-argument stream is a runtime-side cut regardless
    // (`tool_args_stalled`), and stays an error so half-generated arguments are never executed.
    let provider_declared_end = (state.content.response_completed
        || state.content.response_incomplete)
        && !tool_args_stalled;
    let idle_timeout_secs =
        idle_timeout_secs.filter(|_| !state.content.finish_reason_seen && !provider_declared_end);
    if idle_timeout_secs.is_some() {
        state.content.stream_idle_timed_out = true;
    }

    // Live regions erase relative to the current cursor. Finish all buffered
    // output before the warning moves it, otherwise cleanup leaves an old
    // thinking header behind and can erase part of the warning instead.
    let result = finalize_stream_response(app, current_history, &markers, state);
    if let Some(timeout_secs) = idle_timeout_secs {
        if runtime_ctx::terminal_output_enabled() {
            // The advisory warning must not replace the finalization result,
            // including an error returned while flushing terminal output.
            let stdout = io::stdout();
            let mut out = stdout.lock();
            if tool_args_stalled {
                let message = if timeout_secs == STREAM_TOOL_ARGS_ABSOLUTE_TIMEOUT_SECS {
                    format!("  ⚠ 工具调用参数流超过 {timeout_secs} 秒总时限未完成，按流中断处理…")
                } else {
                    format!("  ⚠ 工具调用参数流连续 {timeout_secs} 秒无进展，按流中断处理…")
                };
                let _ = crate::ai::stream::side_note_input::write_output_line(&mut out, &message);
            } else {
                let _ = crate::ai::stream::side_note_input::write_output_line(
                    &mut out,
                    &format!("  ⚠ 响应流连续 {timeout_secs} 秒无有效进展，按流中断处理…"),
                );
            }
            let _ = out.flush();
        }
    }

    result
}

/// Whether to show a compact "waiting for model output" status hint in the terminal.
/// Applies to all TTY sessions. Written and flushed on its own line so it appears
/// immediately; once the first visible chunk arrives it is erased by moving the cursor back up over
/// the rows the hint occupies (see `erase_waiting_hint`), leaving no extra lines behind.

/// Write the hint as exactly one live-region row and remember its plain text: the hint owns its own line
/// and is erased by moving the cursor back up over it, and a terminal that narrowed re-wraps the row that
/// is already on screen, so the erase recomputes the physical row count from the text actually written.

/// Erase the hint row(s) currently on screen and park the cursor where the hint started, so the next
/// output prints in its place. Clears `waiting_hint_line` but leaves the hint flags to the caller:
/// `clear_waiting_hint` resets them, while the in-place rewrites (`upgrade_waiting_hint_for_buffering`,
/// `show_deferred_body_buffering_hint`, `refresh_deferred_body_rate_hint`,
/// `refresh_tool_call_rate_hint`) keep the hint active.

/// Label for the tool-call receiving hint. `rate_text` is the optional live
/// argument-throughput suffix: it stays `None` until a measurable argument window
/// exists, so the row keeps its original wording in the first moments of a call.

/// Show a compact "generating…" hint while the assistant body is being withheld
/// (defer_assistant_body) and thinking is closed. The final answer is streamed but
/// not rendered until the completion/citation gates accept it, so without this the
/// terminal stays blank for the whole generation. Upgrades the initial "waiting…"
/// line in place (cursor up + clear + rewrite) and stays put until
/// `clear_waiting_hint` fires — at the next renderable chunk or at stream end.

fn immediate_cancel_result(app: &App, state: &mut StreamProcessingState) -> Option<StreamResult> {
    stream_interrupt_requested(app).then(|| cancelled_stream_result(state))
}

fn flush_inline_markup_normalizer_on_cancel(state: &mut StreamProcessingState) {
    let normalized = state.content.inline_markup_normalizer.flush();
    let markers = StreamMarkers::new();
    let literal_markers = [markers.hidden_begin, markers.hidden_end];
    // Finish the protocol parsers so a partial tool call stays stripped, but discard
    // emitted tool events because an interrupted stream must never execute them.
    let (mut cleaned, _) = state.content.hermes_tool_call_streamer.push(&normalized);
    cleaned.push_str(
        &state
            .content
            .hermes_tool_call_streamer
            .flush_literal_marker_prefix(&literal_markers),
    );
    let (mut cleaned, _) = state.content.anthropic_tool_call_streamer.push(&cleaned);
    cleaned.push_str(
        &state
            .content
            .anthropic_tool_call_streamer
            .flush_literal_marker_prefix(&literal_markers),
    );
    let (mut cleaned, _) = state.content.bare_xml_tool_call_streamer.push(&cleaned);
    cleaned.push_str(
        &state
            .content
            .bare_xml_tool_call_streamer
            .flush_literal_marker_prefix(&literal_markers),
    );
    let mut events = Vec::new();
    push_text_with_hidden_meta(
        &mut events,
        normalize_stream_text(cleaned),
        false,
        markers.hidden_begin,
        markers.hidden_end,
        &mut state.content.hidden_meta_parse,
    );
    flush_hidden_meta(
        &mut events,
        markers.hidden_begin,
        markers.hidden_end,
        &mut state.content.hidden_meta_parse,
    );
    for event in events {
        match event {
            StreamTextEvent::AppendContent(mut text) => {
                trim_degenerate_repetition_before_restore(state, &mut text);
                state.content.assistant_text.push_str(&text);
            }
            StreamTextEvent::AppendHiddenMeta(text) => state.content.hidden_meta.push_str(&text),
            _ => {}
        }
    }
}

/// Thinking-fold cleanup on cancel/interrupt: if the fold window is still active we
/// must erase the current window and settle with a `✓`; otherwise a half-drawn
/// thinking window stays on screen, and the fresh state of the next retry draws a
/// new header below it — stacking into a "duplicate header + large blank area".
fn cancelled_stream_result(state: &mut StreamProcessingState) -> StreamResult {
    state.wire_log.note_cancelled();
    flush_inline_markup_normalizer_on_cancel(state);
    // A content-channel reasoner can keep all received text inside the demuxer until
    // it observes its response delimiter. Ctrl+C must not discard that received
    // prefix merely because the delimiter never arrived.
    let (residual_reasoning, residual_content) = state.content.content_think_demuxer.flush();
    state.content.reasoning_text.push_str(&residual_reasoning);
    state.content.assistant_text.push_str(&residual_content);
    state.content.count_reasoning_delta(&residual_reasoning);

    if runtime_ctx::terminal_output_enabled() {
        let _ = clear_waiting_hint(state);
        if state.render.thinking_fold.active {
            let _ = finalize_thinking_fold(state);
        } else if state.render.subagent_fold.active {
            let _ = finalize_subagent_preview_fold(state);
        } else if state.content.thinking_open {
            print!("\x1b[0m");
            let _ = io::stdout().flush();
        }
    }
    crate::ai::background::publish_serve_thinking_done(
        crate::ai::background::ServeThinkingStatus::Cancelled,
    );
    StreamResult {
        outcome: StreamOutcome::Cancelled,
        tool_calls: Vec::new(),
        assistant_text: std::mem::take(&mut state.content.assistant_text),
        hidden_meta: String::new(),
        reasoning_text: std::mem::take(&mut state.content.reasoning_text),
        plaintext_reasoning_source: None,
        reasoning_items: Vec::new(),
        skip_response_drain: true,
        truncated_by_length: false,
        stream_error: false,
        had_meaningful_progress: state.content.had_meaningful_progress,
        dropped_malformed_tool_call: false,
        response_incomplete: false,
        finish_reason_value: None,
        usage_prompt_tokens: 0,
        usage_cached_prompt_tokens: 0,
        usage_completion_tokens: 0,
        usage_reasoning_tokens: 0,
    }
}

async fn process_chunk_result<T: AsRef<[u8]>>(
    app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
    adapter: &'static dyn ProviderAdapter,
    chunk_result: Result<Option<T>, reqwest::Error>,
) -> Result<StreamChunkStep, Box<dyn std::error::Error>> {
    match chunk_result {
        Ok(Some(chunk)) => {
            framing::push_chunk(&mut state.framing, chunk.as_ref());
            state.framing.decode_error_count = 0;
            consume_pending_complete_lines(app, current_history, markers, state, adapter).await
        }
        Ok(None) => Ok(StreamChunkStep::Stop),
        Err(err) => {
            if let Some(result) = handle_stream_decode_error(app, markers, state, err).await {
                Ok(StreamChunkStep::Return(result))
            } else {
                Ok(StreamChunkStep::Continue {
                    meaningful_progress: false,
                    non_reasoning_progress: false,
                })
            }
        }
    }
}

async fn consume_pending_complete_lines(
    app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
    adapter: &'static dyn ProviderAdapter,
) -> Result<StreamChunkStep, Box<dyn std::error::Error>> {
    // Move the pending buffer out so line slices can borrow from it while `state`
    // remains available for mutation inside `process_stream_line()`.
    let lines = framing::take_complete_lines(&mut state.framing);
    let mut should_stop = false;
    let mut meaningful_progress = false;
    let mut non_reasoning_progress = false;
    for line in lines {
        let outcome = process_stream_line(app, current_history, markers, state, adapter, &line)?;
        meaningful_progress |= outcome.meaningful_progress;
        non_reasoning_progress |= outcome.non_reasoning_progress;
        if outcome.should_stop {
            should_stop = true;
            break;
        }
    }
    Ok(if should_stop {
        StreamChunkStep::Stop
    } else {
        StreamChunkStep::Continue {
            meaningful_progress,
            non_reasoning_progress,
        }
    })
}

async fn process_pending_tail(
    app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
    adapter: &'static dyn ProviderAdapter,
    attempt_progress: &mut bool,
) -> Result<Option<StreamResult>, Box<dyn std::error::Error>> {
    if state.framing.pending.is_empty() {
        // Even with pending empty, still check whether sse_event_data holds one last
        // unflushed event. Some providers don't send the final blank line (\n\n)
        // before closing the connection, which would drop the last SSE event.
        if !state.framing.sse_event_data.trim().is_empty() {
            let assistant_len_before = state.content.assistant_text.len();
            let tool_arg_bytes_before = total_tool_arg_bytes(&state.content);
            let should_stop = flush_sse_event(app, current_history, markers, state, adapter)?.should_stop;
            if note_deliverable_progress(state, assistant_len_before, tool_arg_bytes_before) {
                *attempt_progress = true;
            }
            if should_stop {
                let final_state = std::mem::replace(state, StreamProcessingState::new());
                return Ok(Some(finalize_stream_response(
                    app,
                    current_history,
                    markers,
                    final_state,
                )?));
            }
        }
        return Ok(None);
    }

    let Some(line) = framing::take_pending_tail(&mut state.framing) else {
        return Ok(None);
    };
    let assistant_len_before = state.content.assistant_text.len();
    let tool_arg_bytes_before = total_tool_arg_bytes(&state.content);
    if !line.is_empty() {
        let _ = process_stream_line(app, current_history, markers, state, adapter, &line)?;
    }
    let should_stop = flush_sse_event(app, current_history, markers, state, adapter)?.should_stop;
    if note_deliverable_progress(state, assistant_len_before, tool_arg_bytes_before) {
        *attempt_progress = true;
    }
    if should_stop {
        let final_state = std::mem::replace(state, StreamProcessingState::new());
        return Ok(Some(finalize_stream_response(
            app,
            current_history,
            markers,
            final_state,
        )?));
    }
    Ok(None)
}

fn finalize_stream_response(
    app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    mut state: StreamProcessingState,
) -> Result<StreamResult, Box<dyn std::error::Error>> {
    let thinking_finalizer = crate::ai::background::defer_serve_thinking_close();
    let render_terminal = runtime_ctx::terminal_output_enabled();
    let deferred_dedupe_candidate = state
        .render
        .terminal_dedupe
        .as_ref()
        .map(|dedupe| dedupe.candidate.clone());
    if render_terminal {
        clear_waiting_hint(&mut state)?;
    }

    if render_terminal && state.content.thinking_open {
        flush_terminal_filters_to_terminal(markers, &mut state, true)?;
        if state.render.thinking_fold.active {
            finalize_thinking_fold(&mut state)?;
        } else if !crate::ai::background::serve_live_streaming() {
            write_stream_content(
                &format!("\n{}\n", markers.end_thinking_tag),
                &mut state.render.markdown,
                false,
            )?;
        }
    }

    if render_terminal && state.render.subagent_fold.active {
        finalize_subagent_preview_fold(&mut state)?;
    }

    let deferred_bare_xml =
        flush_inline_markup_normalizer(app, current_history, markers, &mut state)?;

    // This check is the finalization linearization point for an interrupt. Keep an
    // unfinished bare-XML candidate private until after it so a Cancelled result
    // cannot publish protocol-shaped residue.
    if take_stream_cancelled(app) {
        let result = cancelled_stream_result(&mut state);
        return Ok(result);
    }

    if !deferred_bare_xml.is_empty() {
        let content = normalize_stream_text(deferred_bare_xml);
        if !content.is_empty() {
            commit_hidden_meta_tail(app, current_history, markers, &mut state, content, false)?;
        }
    }
    commit_hidden_meta_tail(
        app,
        current_history,
        markers,
        &mut state,
        String::new(),
        true,
    )?;

    // Flush whatever the inline `response` splitter still holds. Still capturing means `response` never arrived:
    // under withhold the whole buffer safely falls back as **content** (better to degrade to "thinking leaked into body"
    // than to lose the visible answer). Always empty for models that never arm the splitter.
    let (residual_reasoning, residual_content) = state.content.content_think_demuxer.flush();
    if !residual_reasoning.is_empty() {
        state.content.reasoning_text.push_str(&residual_reasoning);
        state.content.count_reasoning_delta(&residual_reasoning);
    }
    if !residual_content.is_empty() {
        commit_visible_content(app, current_history, markers, &mut state, residual_content)?;
    }

    if render_terminal {
        // Residue must still go through the dedup/fold/style pipeline; it cannot be written straight to the terminal.
        flush_terminal_filters_to_terminal(markers, &mut state, false)?;
        flush_terminal_splitter(&mut state, markers)?;
        let suppress_duplicate = final_assistant_matches_terminal_dedupe(&state);
        disable_terminal_dedupe(&mut state, suppress_duplicate)?;
        state.render.markdown.flush_pending()?;
        // Residual content committed below may have re-shown the deferred-body hint;
        // the stream is over, so clear it before the driver renders the final answer.
        clear_waiting_hint(&mut state)?;
    }

    let metrics_finished_at = Instant::now();
    // Idle timeout means the stream died before the provider could deliver a
    // trailing usage chunk; that path already warns separately, so only surface
    // missing usage on streams that actually completed.
    let stream_error = state.content.stream_idle_timed_out;

    // AIOS: flush any pending LLM usage to kernel `/dev/llm` before returning.
    // Prefer the model echoed by the provider; fall back to what we requested.
    // Snapshot usage stats first so StreamResult truncation diagnostics can use them (take() consumes).
    let usage_snapshot = state.pending_llm_usage.as_ref().map(|(_, u)| {
        let cached = u
            .prompt_tokens_details
            .as_ref()
            .map(|d| d.cached_tokens)
            .unwrap_or(0);
        let reasoning = u
            .completion_tokens_details
            .as_ref()
            .map(|d| d.reasoning_tokens)
            .unwrap_or(0);
        (u.prompt_tokens, cached, u.completion_tokens, reasoning)
    });
    if let Some((echoed_model, usage)) = state.pending_llm_usage.take() {
        let model_for_pricing = if echoed_model.is_empty() {
            app.current_model.clone()
        } else {
            echoed_model
        };
        let _ = crate::ai::request::charge_llm_usage_to_kernel(app, &model_for_pricing, &usage, 0);
        maybe_print_prompt_cache_metrics(&usage);
        maybe_print_token_throughput_metrics(&usage, &state.content, metrics_finished_at);
    } else if !stream_error && !state.content.tool_args_cap_exceeded {
        // The request explicitly asked for stream_options.include_usage, so a
        // completed stream without any usage block means the provider dropped
        // the accounting data: surface the gap instead of silently skipping
        // kernel charging (token stats would be missing with no trace).
        // crate::ai::request::emit_request_diagnostic(format_args!(
        //     "[Warning] 流式响应结束但未收到 usage (model={})：本次调用未计入 token 统计，/usage 将缺失此调用",
        //     app.current_model
        // ));
    }
    let (mut tool_calls, dropped_malformed) =
        collect_valid_tool_calls(&mut state.content.tool_calls_map);
    state.content.dropped_malformed_tool_call = dropped_malformed;
    let truncated_by_length = state
        .content
        .finish_reason_value
        .as_deref()
        .is_some_and(|reason| reason.eq_ignore_ascii_case("length"));
    let response_truncated =
        dropped_malformed || truncated_by_length || state.content.response_incomplete;
    if stream_error || state.content.tool_args_cap_exceeded || response_truncated {
        // Idle timeout before finish_reason does not prove the tool call is complete; even if the current
        // arguments happen to be valid JSON, an operation that may still be generating must not run early. The same
        // applies to an output cap, dropped arguments or a provider-declared incomplete response:
        // discard every call from the interrupted response before retrying, including otherwise-valid calls.
        tool_calls.clear();
    }

    // Fallback: some providers return function calls as plain content instead of going through
    // delta.tool_calls[]. When streaming parse misses, do one conservative recovery pass over the full assistant_text.
    // Same principle as idle timeout when arguments were cut off at the cap: the model was force-stopped, so any
    // suspected inline tool call in assistant_text is equally untrustworthy and is skipped, keeping the drop logic intact.
    if !stream_error
        && !state.content.tool_args_cap_exceeded
        && !response_truncated
        && tool_calls.is_empty()
    {
        if let Some(recovered) = recover_inline_tool_calls(&state.content.assistant_text) {
            tool_calls = recovered;
            // The protocol payload is neither assistant body nor a model self_note. After successful recovery, drop it
            // outright so a no-tool handoff does not persist DSML/JSON as an internal_note.
            state.content.assistant_text.clear();
        }
    }

    let degenerate_repetition = state
        .content
        .finish_reason_value
        .as_deref()
        .is_some_and(|reason| reason == DEGENERATE_REPETITION_FINISH_REASON);
    let provider_control_leak = state
        .content
        .finish_reason_value
        .as_deref()
        .is_some_and(|reason| reason == PROVIDER_CONTROL_LEAK_FINISH_REASON);
    let corrupted_reasoning = state
        .content
        .finish_reason_value
        .as_deref()
        .is_some_and(|reason| reason == CORRUPTED_REASONING_FINISH_REASON);

    let outcome = if stream_error {
        StreamOutcome::Truncated
    } else if response_truncated {
        // Any explicit truncation signal takes priority over valid tool calls and visible text.
        // Keep the partial body so the existing retry path can append its shrink hint.
        StreamOutcome::Truncated
    } else if provider_control_leak {
        // A leaked provider envelope makes the whole response structurally ambiguous.
        // Never execute even otherwise-valid calls accumulated before the leak.
        StreamOutcome::Truncated
    } else if corrupted_reasoning {
        // The reasoning channel decoded into non-text or leaked tokenizer
        // placeholders. Nothing from this response is trustworthy.
        StreamOutcome::Truncated
    } else if !tool_calls.is_empty() {
        StreamOutcome::ToolCall
    } else {
        let has_text = !state.content.assistant_text.trim().is_empty();
        let has_reasoning = !state.content.reasoning_text.trim().is_empty();
        if degenerate_repetition {
            StreamOutcome::Truncated
        } else if has_reasoning && !has_text && !state.content.finish_reason_seen {
            // Reasoning-only early stop: the stream ended (idle timeout / early EOF, common for GLM and other
            // enable_thinking models that sit on their chain without visible content and hit the idle timeout)
            // with only thinking emitted, no visible text and **no finish_reason at all**. Ending such a
            // "cut off mid-thinking" turn silently as Completed would leave the answer empty. Escalate to
            // retryable Truncated; the upper layer downgrades / disables thinking and retries.
            //
            // Complementary to the explicit truncation signals above: here the
            // stream stopped early without ever seeing the end marker. Distinct from a normal finish_reason=stop
            // reasoning-only response — there finish_reason_seen=true, so this branch is not entered and it stays Completed.
            StreamOutcome::Truncated
        } else if has_text
            && !state.content.finish_reason_seen
            && !state.content.response_completed
            && !state.content.done_seen
        {
            // Visible text but no end marker at all: no finish_reason, no
            // `response.completed`, no SSE `[DONE]` — the stream stopped
            // mid-generation instead of ending. Accepting the partial text as
            // Completed would finish the turn on a half answer, so escalate to
            // retryable Truncated: the turn loop keeps the partial text and lets
            // the model continue. Any provider-declared end stays Completed.
            StreamOutcome::Truncated
        } else if !has_text && !has_reasoning {
            // Detect empty responses: no text, no tool calls, no reasoning content.
            // Usually a provider-side problem (rate limit, model error); trigger a retry.
            StreamOutcome::EmptyResponse
        } else {
            StreamOutcome::Completed
        }
    };
    // Server-text reconciliation (Responses wire only): the provider declared completion
    // and shipped its assembled output array in the same terminal event. When the
    // delta-assembled body is a strict prefix of the server copy with a substantive
    // missing tail, the transport lost events — retry as Truncated instead of ending
    // the turn on a half answer. `Completed` here always has no tool calls (the
    // ToolCall branch above takes precedence), so no extra guard is needed.
    let response_reconciled = !state.content.response_server_text.is_empty();
    let response_server_mismatch = outcome == StreamOutcome::Completed
        && state.content.response_completed
        && response_server_text_mismatch(
            &state.content.assistant_text,
            &state.content.response_server_text,
        );
    let outcome = if response_server_mismatch {
        StreamOutcome::Truncated
    } else {
        outcome
    };
    thinking_finalizer.finish(match outcome {
        StreamOutcome::Cancelled => crate::ai::background::ServeThinkingStatus::Cancelled,
        StreamOutcome::Truncated => crate::ai::background::ServeThinkingStatus::Truncated,
        _ => crate::ai::background::ServeThinkingStatus::Completed,
    });
    // Serve children keep provisional prose private: a failed attempt must not
    // escape through stdout after its live FIFO deliberately withheld it.
    if render_terminal
        && state.render.defer_assistant_body
        && outcome != StreamOutcome::Completed
        && !crate::ai::background::serve_live_streaming()
    {
        // Failure-path echo of the whole body: apply the same runtime-owned region
        // projection the incremental terminal writes use.
        let visible_text = super::project_visible_body(&state.content.assistant_text);
        let duplicate = deferred_dedupe_candidate
            .as_deref()
            .is_some_and(|candidate| candidate.trim() == visible_text.trim());
        if !duplicate && !visible_text.trim().is_empty() {
            super::render_markdown_block(&visible_text)?;
        }
    }

    state.wire_log.note_outcome(WireOutcomeNote {
        outcome: outcome.clone(),
        truncated_by_length,
        stream_error,
        finish_reason: state.content.finish_reason_value.as_deref(),
        dropped_malformed_tool_call: state.content.dropped_malformed_tool_call,
        tool_calls: tool_calls.len(),
        assistant_chars: state.content.assistant_text.chars().count(),
        reasoning_chars: state.content.reasoning_text.chars().count(),
        response_completed: state.content.response_completed,
        response_incomplete: state.content.response_incomplete,
        response_reconciled,
        response_server_mismatch,
        server_chars: state.content.response_server_text.chars().count(),
        tool_args_cap_exceeded: state.content.tool_args_cap_exceeded,
        decode_errors: state.framing.decode_error_count,
        usage: usage_snapshot,
    });
    // Always-on minimal outcome line (independent of the opt-in verbose wire log).
    state.wire_log.append_outcome_record();

    Ok(StreamResult {
        outcome,
        tool_calls,
        assistant_text: state.content.assistant_text,
        hidden_meta: state.content.hidden_meta,
        reasoning_text: state.content.reasoning_text,
        plaintext_reasoning_source: None,
        reasoning_items: std::mem::take(&mut state.content.reasoning_items),
        skip_response_drain: true,
        truncated_by_length,
        stream_error,
        had_meaningful_progress: state.content.had_meaningful_progress,
        dropped_malformed_tool_call: state.content.dropped_malformed_tool_call,
        response_incomplete: state.content.response_incomplete,
        finish_reason_value: state.content.finish_reason_value.clone(),
        usage_prompt_tokens: usage_snapshot.map(|(p, _, _, _)| p).unwrap_or(0),
        usage_cached_prompt_tokens: usage_snapshot.map(|(_, cp, _, _)| cp).unwrap_or(0),
        usage_completion_tokens: usage_snapshot.map(|(_, _, c, _)| c).unwrap_or(0),
        usage_reasoning_tokens: usage_snapshot.map(|(_, _, _, r)| r).unwrap_or(0),
    })
}

/// When `ai.prompt_cache.show_metrics` (default on) is set and this request hit the prompt
/// cache, print one line of cache-hit metrics. OpenAI / DashScope etc. cache server-side;
/// this just visualizes the `cached_tokens` they already reported.

/// Print a heuristic generation-throughput line after a stream finishes. The timing split is an
/// estimate, not server-reported: the reasoning window ends at the first visible output token, so
/// interleaved thinking after output starts (or idle gaps between phases) skews the reasoning
/// rate. `completion_tokens` includes reasoning tokens and tool-call argument tokens; the output
/// slice is the non-reasoning remainder after subtracting
/// `completion_tokens_details.reasoning_tokens`, so it can exceed what was rendered.

/// Live reasoning-rate text for the in-progress thinking-fold header. It is
/// recomputed on every fold redraw (each thinking chunk) from the approximate
/// `~`-prefixed token estimate; the exact server-reported metrics are printed
/// separately at stream end. Returns `None` until the first reasoning token
/// arrives so the header stays stable during the pre-token window.

/// Approximate token count for live throughput display (heuristic, prefixed with `~`):
/// ASCII text averages ~4 chars/token, CJK characters ~1 token each (3 UTF-8 bytes each).
/// A pure byte/4 estimate under-counts CJK by ~25%, so split by character class instead.

/// Pure formatter for the split reasoning/output throughput line.
/// A missing timing sample is rendered as an em dash instead of inventing a rate.

/// Minimum elapsed window before an instantaneous rate is reported; shorter windows
/// (e.g. the first chunk right after output starts) would print misleadingly large rates.

/// Pure function: build a readable cache-hit line from prompt_tokens / cached_tokens.
/// Returns Some only when there really was a hit (cached > 0), to avoid pointless noise.

async fn wait_for_interrupt(app: &App) {
    let _ = wait_for_interrupt_or_timeout(app, None).await;
}

fn stream_interrupt_requested(app: &App) -> bool {
    app.shutdown.load(std::sync::atomic::Ordering::Relaxed)
        || app.cancel_stream.load(std::sync::atomic::Ordering::Relaxed)
        || crate::ai::driver::signal::request_interrupt_ready()
}

async fn wait_for_interrupt_or_timeout(app: &App, delay: Option<Duration>) -> bool {
    if stream_interrupt_requested(app) {
        return true;
    }

    match delay {
        Some(delay) => {
            tokio::select! {
                _ = tokio::time::sleep(delay) => false,
                _ = crate::ai::driver::signal::wait_for_interrupt_sources(None, None, Some(app.cancel_stream.as_ref())) => true,
            }
        }
        None => {
            crate::ai::driver::signal::wait_for_interrupt_sources(
                None,
                None,
                Some(app.cancel_stream.as_ref()),
            )
            .await;
            true
        }
    }
}

async fn handle_stream_decode_error<E: std::fmt::Display>(
    app: &mut App,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
    err: E,
) -> Option<StreamResult> {
    state.framing.decode_error_count += 1;
    if runtime_ctx::terminal_output_enabled() {
        let _ = suspend_live_terminal_regions(state);
        side_note_input::print_output_stderr_line(&format!(
            "[Warning] 读取响应流时出错：{} (错误次数：{}/{})",
            err, state.framing.decode_error_count, MAX_DECODE_ERRORS
        ));
    }

    if take_stream_cancelled(app) {
        return Some(cancelled_stream_result(state));
    }

    if state.framing.decode_error_count <= MAX_DECODE_ERRORS {
        if runtime_ctx::terminal_output_enabled() {
            side_note_input::print_output_stderr_line("[Warning] 尝试继续读取...");
        }
        if wait_for_interrupt_or_timeout(
            app,
            Some(Duration::from_millis(DECODE_ERROR_RETRY_DELAY_MS)),
        )
        .await
        {
            return Some(cancelled_stream_result(state));
        }
        return None;
    }

    let thinking_finalizer = crate::ai::background::defer_serve_thinking_close();
    let mut fold_settled = false;
    if runtime_ctx::terminal_output_enabled() {
        if state.content.thinking_open {
            let _ = flush_terminal_filters_to_terminal(markers, state, true);
        }
        fold_settled = finalize_live_folds_before_diagnostic(state);
        side_note_input::print_output_stderr_line("[Error] 响应流读取失败，返回已收集的内容");
    }

    if runtime_ctx::terminal_output_enabled() {
        if state.content.thinking_open {
            let _ = flush_terminal_filters_to_terminal(markers, state, true);
        }
        if state.content.thinking_open && !fold_settled {
            if !crate::ai::background::serve_live_streaming() {
                let _ = write_stream_content(
                    &format!("\n{}\n", markers.end_thinking_tag),
                    &mut state.render.markdown,
                    false,
                );
                print!("\x1b[0m");
                let _ = io::stdout().flush();
            }
        }
        if state.render.subagent_fold.active {
            let _ = finalize_subagent_preview_fold(state);
        }
        let _ = flush_terminal_filters_to_terminal(markers, state, false);
        let _ = flush_terminal_splitter(state, markers);
        let suppress_duplicate = final_assistant_matches_terminal_dedupe(state);
        let _ = disable_terminal_dedupe(state, suppress_duplicate);
        let _ = state.render.markdown.flush_pending();
    }

    // Repeated read failures cut the response before its completion can be trusted.
    // Discard all unconfirmed calls and replay through the existing stream-error retry path.
    let had_meaningful_progress = state.content.had_meaningful_progress;
    state.content.tool_calls_map.clear();
    let outcome = StreamOutcome::Truncated;
    thinking_finalizer.finish(crate::ai::background::ServeThinkingStatus::Truncated);
    let assistant_text = std::mem::take(&mut state.content.assistant_text);
    // Serve children keep provisional prose private: a failed attempt must not
    // escape through stdout after its live FIFO deliberately withheld it.
    if runtime_ctx::terminal_output_enabled()
        && state.render.defer_assistant_body
        && outcome != StreamOutcome::Completed
        && !crate::ai::background::serve_live_streaming()
    {
        let visible_text = super::project_visible_body(&assistant_text);
        if !visible_text.trim().is_empty() {
            let _ = super::render_markdown_block(&visible_text);
        }
    }

    state
        .wire_log
        .note_stream_cut(state.framing.decode_error_count);

    Some(StreamResult {
        outcome,
        tool_calls: Vec::new(),
        assistant_text,
        hidden_meta: String::new(),
        reasoning_text: std::mem::take(&mut state.content.reasoning_text),
        plaintext_reasoning_source: None,
        reasoning_items: std::mem::take(&mut state.content.reasoning_items),
        skip_response_drain: true,
        truncated_by_length: false,
        // Truncation caused by a stream read failure, not by over-long model output.
        stream_error: true,
        had_meaningful_progress,
        dropped_malformed_tool_call: false,
        response_incomplete: false,
        finish_reason_value: state.content.finish_reason_value.clone(),
        usage_prompt_tokens: 0,
        usage_cached_prompt_tokens: 0,
        usage_completion_tokens: 0,
        usage_reasoning_tokens: 0,
    })
}

/// The terminal does not print tool-call arguments; the streaming receive phase only shows an erasable
/// tool-name status line, while the actual execution lines are printed uniformly by the tool execution layer.

/// Incrementally resolves cumulative keys for chat-completions tool calls whose
/// `index` is missing. If everything fell onto the default key 0, parallel tool
/// calls would merge into one; instead group by id: reuse the key of an existing
/// builder with the same id, otherwise synthesize a stable key in
/// [10000, usize::MAX) from a hash of the id (real provider indexes are single
/// digits, so no collision). Parameter-continuation deltas with neither id nor
/// index attach to the most recent call without an index; if there is none, fall
/// back to the old-behavior key 0.

/// Consume internal tool-call stream events. The return value indicates whether this batch detected a hallucinated
/// internal tool-protocol marker (`HallucinatedProtocolMarker`) — the caller then stops the stream and retries downgraded.

fn commit_visible_content(
    _app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
    mut content: String,
) -> Result<(), Box<dyn std::error::Error>> {
    if content.is_empty() {
        return Ok(());
    }

    let render_terminal = runtime_ctx::terminal_output_enabled();
    if render_terminal {
        normalize_end_thinking_boundary(&mut content, markers, &state.render.markdown);
        if state.content.thinking_open || !state.render.defer_assistant_body {
            // Renderable content (thinking, or body with the deferral off): the
            // waiting/buffering hint is no longer needed.
            clear_waiting_hint(state)?;
        } else {
            // Deferred-body buffering: the final answer is withheld from the
            // terminal until the gates accept it. Keep a hint on its own line so
            // the terminal is never silently blank while the model generates.
            show_deferred_body_buffering_hint(state)?;
            refresh_deferred_body_rate_hint(state)?;
        }
    }

    // When thinking fold mode is active and an end_thinking_tag arrives, do the final fold render
    if render_terminal
        && !state.content.thinking_open
        && state.render.thinking_fold.active
        && is_standalone_stream_marker(&content, &markers.end_thinking_tag)
    {
        finalize_thinking_fold(state)?;
        // end_thinking_tag content is only a visual separator; it must not be appended to assistant_text
        let text = content.replace(&markers.end_thinking_tag, "");
        let text = text.trim_matches('\n');
        if !text.is_empty() {
            // Output timing starts only when real visible text is committed; a pure
            // end_thinking_tag separator (or trimmed-away residue) must not count as output.
            state.content.count_output_delta(text);
            current_history.push_str(text);
            state.content.assistant_text.push_str(text);
            // Live output for a real-time `/bg` handoff (best-effort, no-op
            // unless the backgrounded process opened its live-output FIFO).
            publish_live_assistant_text(text, state);
        }
        return Ok(());
    }

    if render_terminal && (state.content.thinking_open || !state.render.defer_assistant_body) {
        // Runtime-owned regions (image digest, audit envelope) exist for the model or for
        // machine validation; project them out of the terminal only (history/assistant_text
        // keep the original bytes).
        let terminal_content = state.render.push_terminal_text(&content);
        if markers.subagent_preview_enabled() {
            write_subagent_content_folded(terminal_content.as_str(), state)?;
        } else {
            maybe_write_stream_content(
                terminal_content.as_str(),
                state,
                markers,
                state.content.thinking_open,
            )?;
        }
    }
    if state.content.thinking_open {
        return Ok(());
    }

    let text = if is_standalone_stream_marker(&content, &markers.end_thinking_tag) {
        String::new()
    } else {
        content
    };
    if !text.is_empty() {
        state.content.count_output_delta(&text);
    }
    current_history.reserve(text.len());
    state.content.assistant_text.reserve(text.len());
    current_history.push_str(&text);
    state.content.assistant_text.push_str(&text);
    // Live output for a real-time `/bg` handoff (best-effort, no-op unless the
    // backgrounded process opened its live-output FIFO).
    publish_live_assistant_text(&text, state);

    Ok(())
}

fn publish_live_assistant_text(text: &str, state: &mut StreamProcessingState) {
    if text.is_empty() {
        return;
    }
    if crate::ai::background::serve_live_streaming()
        && crate::ai::driver::runtime_ctx::terminal_output_enabled()
        && !state.render.serve_body_pending_published
    {
        crate::ai::background::publish_serve_frame(
            crate::ai::background::ServeLiveKind::AssistantBodyPending,
            "",
        );
        state.render.serve_body_pending_published = true;
    }
    crate::ai::background::publish_live_output(text);
}

pub(super) fn format_end_thinking_line(
    markers: &StreamMarkers,
    markdown: &MarkdownStreamRenderer,
) -> String {
    let mut content = format!("{}\n", markers.end_thinking_tag);
    normalize_end_thinking_boundary(&mut content, markers, markdown);
    content
}

fn normalize_end_thinking_boundary(
    content: &mut String,
    markers: &StreamMarkers,
    markdown: &MarkdownStreamRenderer,
) {
    if content.starts_with(&markers.end_thinking_tag) && markdown.has_unfinished_line() {
        content.insert(0, '\n');
    }
}

/// At stream end, flush the tail cached by `InlineMarkupNormalizer` (a complete marker whose closing was never
/// delivered, or plain text) through the same parse chain as streaming. Recognized tool calls go into
/// tool_calls_map and ordinary visible text is appended to assistant_text. An unfinished bare-XML
/// candidate is returned separately so finalization can commit it only after cancellation is ruled out.
fn flush_inline_markup_normalizer(
    app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
) -> Result<String, Box<dyn std::error::Error>> {
    let normalized = state.content.inline_markup_normalizer.flush();
    let literal_markers = [markers.hidden_begin, markers.hidden_end];
    let (mut cleaned, mut tool_events) = state.content.hermes_tool_call_streamer.push(&normalized);
    cleaned.push_str(
        &state
            .content
            .hermes_tool_call_streamer
            .flush_literal_marker_prefix(&literal_markers),
    );
    let (mut cleaned, anthropic_events) = state.content.anthropic_tool_call_streamer.push(&cleaned);
    cleaned.push_str(
        &state
            .content
            .anthropic_tool_call_streamer
            .flush_literal_marker_prefix(&literal_markers),
    );
    let (mut cleaned, bare_xml_events) = state.content.bare_xml_tool_call_streamer.push(&cleaned);
    // Idle literal prefixes must reach hidden-meta parsing before the cancel
    // check; only active tool candidates belong in the deferred body below.
    cleaned.push_str(
        &state
            .content
            .bare_xml_tool_call_streamer
            .flush_literal_marker_prefix(&literal_markers),
    );
    tool_events.extend(anthropic_events);
    tool_events.extend(bare_xml_events);
    let deferred_bare_xml = state.content.bare_xml_tool_call_streamer.flush();
    if !tool_events.is_empty() {
        // The stream is over during flush, so we cannot stop and retry; even if a hallucination marker were detected,
        // the streamer already stripped the whole block and cleaned contains no protocol markers, so the return value is ignored (no hallucinated body persisted).
        let _ = process_internal_tool_calls(app, markers, state, tool_events);
    }
    if !cleaned.is_empty() {
        let content = normalize_stream_text(cleaned);
        if !content.is_empty() {
            commit_hidden_meta_tail(app, current_history, markers, state, content, false)?;
        }
    }
    Ok(deferred_bare_xml)
}

fn truncate_trailing_chars(text: &mut String, repeated_len: usize) {
    let keep = text.chars().count().saturating_sub(repeated_len);
    *text = text.chars().take(keep).collect();
}

fn mark_degenerate_visible_repetition(state: &mut StreamProcessingState) {
    state.content.finish_reason_seen = true;
    state.content.finish_reason_value = Some(DEGENERATE_REPETITION_FINISH_REASON.to_string());
    if runtime_ctx::terminal_output_enabled() {
        let _ = finalize_live_folds_before_diagnostic(state);
        side_note_input::print_output_stderr_line(
            "\n  ⚠ 检测到模型输出重复循环，停止当前响应并自动重试…",
        );
    }
}

/// Stop after the frame in which the parser's buffered bare-checkpoint body
/// exceeded its byte limit. The parser enforces the limit while accumulating,
/// so the decision depends on total received bytes, not on SSE framing: a
/// closing tag in the same frame cannot turn an oversized checkpoint into a
/// saved one. Repetition is judged separately on the complete text at stream end.
fn stop_for_oversized_bare_checkpoint(state: &mut StreamProcessingState) -> bool {
    if !state.content.hidden_meta_parse.bare_checkpoint_overflowed {
        return false;
    }
    state.content.finish_reason_seen = true;
    state.content.finish_reason_value = Some(DEGENERATE_REPETITION_FINISH_REASON.to_string());
    if runtime_ctx::terminal_output_enabled() {
        let _ = finalize_live_folds_before_diagnostic(state);
        side_note_input::print_output_stderr_line(
            "\n  ⚠ 上下文检查点正文超过上限，判定输出退化，停止当前响应并自动重试…",
        );
    }
    true
}

fn trim_degenerate_repetition_before_restore(
    state: &mut StreamProcessingState,
    text: &mut String,
) -> bool {
    let mut combined = String::with_capacity(state.content.assistant_text.len() + text.len());
    combined.push_str(&state.content.assistant_text);
    combined.push_str(text);
    let Some(repeated_len) = degenerate_repetition_strip_len(&combined) else {
        return false;
    };
    let keep = combined.chars().count().saturating_sub(repeated_len);
    let assistant_chars = state.content.assistant_text.chars().count();
    if keep <= assistant_chars {
        state.content.assistant_text =
            state.content.assistant_text.chars().take(keep).collect();
        text.clear();
    } else {
        *text = text.chars().take(keep - assistant_chars).collect();
    }
    mark_degenerate_visible_repetition(state);
    true
}

fn commit_hidden_meta_tail(
    app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
    content: String,
    finish: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut events = Vec::new();
    push_text_with_hidden_meta(
        &mut events,
        content,
        false,
        markers.hidden_begin,
        markers.hidden_end,
        &mut state.content.hidden_meta_parse,
    );
    if finish {
        flush_hidden_meta(
            &mut events,
            markers.hidden_begin,
            markers.hidden_end,
            &mut state.content.hidden_meta_parse,
        );
    }
    for event in events {
        match event {
            StreamTextEvent::AppendHiddenMeta(text) => state.content.hidden_meta.push_str(&text),
            StreamTextEvent::AppendContent(mut text) => {
                // Finalization has already closed the terminal fold. Recovered
                // body text must also leave thinking before history is committed.
                state.content.thinking_open = false;
                if finish {
                    // Only restored (unclosed) bare checkpoint bodies become visible
                    // content; checking here instead of while buffering avoids racing a
                    // closing tag that arrives in the next network chunk.
                    trim_degenerate_repetition_before_restore(state, &mut text);
                }
                if !text.is_empty() {
                    commit_visible_content(app, current_history, markers, state, text)?;
                }
            }
            other => render_thinking_event(markers, state, &other)?,
        }
    }
    Ok(())
}

fn flush_terminal_splitter(
    state: &mut StreamProcessingState,
    markers: &StreamMarkers,
) -> io::Result<()> {
    let marker_line = format!("{}\n", markers.end_thinking_tag);
    let marker_line_with_prefix = format!("\n{}\n", markers.end_thinking_tag);
    let segments = state
        .render
        .terminal_splitter
        .flush(&[marker_line_with_prefix.as_str(), marker_line.as_str()]);
    for segment in segments {
        write_stream_split_segment(segment, state)?;
    }
    Ok(())
}

fn write_stream_split_segment(
    segment: StreamSplitSegment,
    state: &mut StreamProcessingState,
) -> io::Result<()> {
    match segment {
        StreamSplitSegment::Text(text) => maybe_write_plain_stream_text(&text, state, false),
        StreamSplitSegment::Marker {
            marker_index: _,
            text,
        } => {
            let suppress_duplicate = terminal_dedupe_buffer_is_complete_match(state);
            disable_terminal_dedupe(state, suppress_duplicate)?;
            if crate::ai::background::serve_live_streaming() {
                // Serve children have no local fold: a marker reaching the
                // body path means thinking already closed when the chunk
                // arrived (typical for tool-call rounds), or a late splitter
                // flush. Keep it off child stdout — the SSE line pump would
                // forward it as a plain message and the chat client would
                // print a second close line under its folded `✓ thinking`
                // summary. The frame publisher drops a close for an already
                // closed phase, so this also safely covers markers the
                // CloseThinking event reported.
                crate::ai::background::publish_serve_frame(
                    crate::ai::background::ServeLiveKind::ThinkingDone,
                    "",
                );
                return Ok(());
            }
            write_stream_content_to_terminal(&text, &mut state.render.markdown, false)
        }
    }
}

fn maybe_write_plain_stream_text(
    content: &str,
    state: &mut StreamProcessingState,
    dimmed: bool,
) -> io::Result<()> {
    if content.is_empty() {
        return Ok(());
    }
    if dimmed {
        return write_stream_content_to_terminal(content, &mut state.render.markdown, true);
    }

    if let Some(dedupe) = state.render.terminal_dedupe.as_mut() {
        dedupe.buffered_terminal_output.push_str(content);
        if terminal_dedupe_still_matches(state) {
            return Ok(());
        }
        disable_terminal_dedupe(state, false)?;
        return Ok(());
    }

    write_stream_content_to_terminal(content, &mut state.render.markdown, false)
}

fn terminal_dedupe_still_matches(state: &StreamProcessingState) -> bool {
    let Some(dedupe) = state.render.terminal_dedupe.as_ref() else {
        return false;
    };
    let buffered = dedupe.buffered_terminal_output.as_str();
    let candidate = dedupe.candidate.as_str();
    candidate.starts_with(buffered)
        || (buffered.starts_with(candidate) && buffered[candidate.len()..].trim().is_empty())
}

fn terminal_dedupe_buffer_is_complete_match(state: &StreamProcessingState) -> bool {
    state
        .render
        .terminal_dedupe
        .as_ref()
        .is_some_and(|dedupe| dedupe.buffered_terminal_output.trim() == dedupe.candidate.trim())
}

fn final_assistant_matches_terminal_dedupe(state: &StreamProcessingState) -> bool {
    state.render.terminal_dedupe.as_ref().is_some_and(|dedupe| {
        crate::ai::stream::project_visible_body(&state.content.assistant_text).trim()
            == dedupe.candidate.trim()
    })
}

fn disable_terminal_dedupe(
    state: &mut StreamProcessingState,
    suppress_buffered: bool,
) -> io::Result<()> {
    let Some(dedupe) = state.render.terminal_dedupe.take() else {
        return Ok(());
    };
    if !suppress_buffered && !dedupe.buffered_terminal_output.is_empty() {
        write_stream_content_to_terminal(
            &dedupe.buffered_terminal_output,
            &mut state.render.markdown,
            false,
        )?;
    }
    Ok(())
}

fn is_standalone_stream_marker(content: &str, marker: &str) -> bool {
    content.trim_matches('\n') == marker
}

// Scratch buffer reused across thinking-fold body renders so each redraw does not
// rebuild a zero-capacity String. Purely an allocation-reuse optimization: the
// renderer clears the buffer before every rebuild, so the bytes handed to the
// terminal are identical to building a fresh String each time.
thread_local! {
    static THINKING_FOLD_BODY_BUF: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Make control characters literal before wrapping a rewritable fold row. Raw tabs
/// move to terminal-defined tab stops, while CR/ESC can move the cursor independently
/// of cell widths; either invalidates the erase footprint and leaks previous frames.
/// Use fixed four-space tab indentation and visible escapes for other controls.
/// This is display-only: the fold buffers and canonical model content stay unchanged.

/// Render the **body** of the fold window (fold summary + recent visible lines), without the header.
/// The header is anchored and printed separately by `write_fold_header`. Writes the body into
/// `out` (cleared first) and returns the number of physical body lines plus the plain-text rows
/// kept for later width recomputation; the body does not end with a newline and the cursor always
/// stays on the last line, so xterm.js does not interpret a trailing LF as extra scrolling.

fn maybe_write_stream_content(
    content: &str,
    state: &mut StreamProcessingState,
    markers: &StreamMarkers,
    dimmed: bool,
) -> io::Result<()> {
    if dimmed {
        return write_thinking_content_folded(content, state, markers);
    }

    let marker_line = format!("{}\n", markers.end_thinking_tag);
    let marker_line_with_prefix = format!("\n{}\n", markers.end_thinking_tag);
    let segments = state.render.terminal_splitter.push(
        content,
        &[marker_line_with_prefix.as_str(), marker_line.as_str()],
    );
    for segment in segments {
        write_stream_split_segment(segment, state)?;
    }
    Ok(())
}

/// A complete control envelope must close within this many bytes of its start marker;
/// markers further away belong to unrelated text, not to a leaked control block.
const PROVIDER_CONTROL_LEAK_MAX_SPAN: usize = 2_048;

const PROVIDER_CONTROL_LEAK_START: &str = "<|end|>assistant to=";
const PROVIDER_CONTROL_LEAK_FOLLOWING_MARKERS: [&str; 3] =
    ["<|channel|>", "<|constrain|>", "<|message|>"];

/// Streaming detector for a provider control envelope leaked into the reasoning channel.
///
/// The check runs after every reasoning fragment against the whole accumulation, so
/// re-examining every candidate envelope on every fragment is quadratic in the reasoning
/// length. The scanner keeps only the candidates whose verdict can still change: a start
/// marker either completes its envelope inside the bounded span, or falls past that span
/// and can never complete. Quoted masking is monotonic as well — spans only grow as text
/// is appended — so a masked candidate is dropped too. In the common case, a reasoning
/// body that never mentions the start marker, each fragment costs one search of the newly
/// appended bytes.
///
/// The verdict is true when the accumulation carries a live provider control envelope:
/// the envelope opens in live text rather than inside quoted content. A mention displays
/// the same bytes as data (fenced block, inline code, quoted string); only an envelope
/// the provider emits as protocol is malformed. Masked candidates are skipped while
/// earlier occurrences are still examined, so a quotation can never shield a genuine
/// earlier leak.
pub(super) struct ProviderControlLeakScanner {
    /// Bytes of the accumulation already searched for start markers.
    scanned: usize,
    /// Start markers whose envelope is incomplete but still inside the span window.
    pending: Vec<usize>,
}

impl ProviderControlLeakScanner {
    pub(super) fn new() -> Self {
        Self {
            scanned: 0,
            pending: Vec::new(),
        }
    }

    /// Feed the current accumulation (not just the new fragment) and report whether it
    /// carries a live, complete envelope.
    ///
    /// A first call with the whole text scans it once, so a non-streaming caller gets the
    /// plain whole-text verdict.
    pub(super) fn observe(&mut self, reasoning: &str) -> bool {
        if reasoning.len() < self.scanned {
            // The accumulation was replaced or truncated: offsets from the previous text
            // no longer address this one.
            self.scanned = 0;
            self.pending.clear();
        }
        let previously_scanned = self.scanned;
        // Re-read the tail of the scanned region so a start marker split across two
        // fragments is recognized once its remainder arrives.
        let mut search = floor_char_boundary(
            reasoning,
            previously_scanned.saturating_sub(PROVIDER_CONTROL_LEAK_START.len() - 1),
        );
        while let Some(relative) = reasoning[search..].find(PROVIDER_CONTROL_LEAK_START) {
            let start = search + relative;
            // A marker fully inside the already-searched prefix was handled by an earlier
            // call; only markers completed by this fragment are new candidates.
            if start + PROVIDER_CONTROL_LEAK_START.len() > previously_scanned {
                self.pending.push(start);
            }
            search = start + PROVIDER_CONTROL_LEAK_START.len();
        }
        self.scanned = reasoning.len();

        // A candidate that completed its envelope is decided below; one that is still
        // incomplete can only complete while the accumulation stays inside its span.
        let mut complete = Vec::new();
        self.pending.retain(|&start| {
            if envelope_completes(&reasoning[start..]) {
                complete.push(start);
                false
            } else {
                reasoning.len() - start <= PROVIDER_CONTROL_LEAK_MAX_SPAN
            }
        });
        if complete.is_empty() {
            return false;
        }
        // Quoted spans only matter once an envelope actually completed, which keeps the
        // whole-text mask scan off the per-fragment path.
        let quoted = quoted_content_spans(reasoning);
        complete
            .iter()
            .any(|&start| !quoted.iter().any(|&(lo, hi)| start >= lo && start < hi))
    }
}

/// Whether `suffix`, starting at a control start marker, carries the ordered following
/// markers within `PROVIDER_CONTROL_LEAK_MAX_SPAN`.
fn envelope_completes(suffix: &str) -> bool {
    // A marker ending past the span is rejected below, so clamping the search window to
    // the span cannot change the verdict while keeping the check constant-time.
    let window = &suffix[..floor_char_boundary(suffix, PROVIDER_CONTROL_LEAK_MAX_SPAN)];
    let mut cursor = PROVIDER_CONTROL_LEAK_START.len();
    for marker in PROVIDER_CONTROL_LEAK_FOLLOWING_MARKERS {
        let Some(relative) = window[cursor..].find(marker) else {
            return false;
        };
        cursor += relative + marker.len();
        if cursor > PROVIDER_CONTROL_LEAK_MAX_SPAN {
            return false;
        }
    }
    true
}

/// Largest char boundary at or before `index`, so slices derived from byte spans that may
/// land inside a multi-byte character stay valid.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// Byte ranges of `reasoning` that display text as data instead of emitting
/// it: fenced code blocks, inline code spans, and `"..."` strings. One
/// forward scan masks every quotation form, so the envelope matcher needs no
/// per-form rules. Inline spans end at a newline (a backslash-escaped newline
/// continues the span, matching string-continuation semantics) and only
/// balanced pairs mask. Residual risk: an unbalanced quote earlier on the
/// same line can still pair with a later quote past a live envelope and mask
/// it; observed leaks arrive as their own reasoning rather than mid-line
/// after prose, so this stays accepted. An unclosed fence masks to the end,
/// since the rest of a fenced paste is code by construction.
fn quoted_content_spans(reasoning: &str) -> Vec<(usize, usize)> {
    let bytes = reasoning.as_bytes();
    let mut spans = Vec::new();
    // Invariant: `i` is always a char boundary (fence/quote/span ends land
    // past ASCII delimiters or `find` results; anything else advances one
    // full char), so every `reasoning[i..]` slice below is safe.
    let mut i = 0;
    while i < bytes.len() {
        if reasoning[i..].starts_with("```") {
            let open = i;
            let after_open = i + 3;
            let close = reasoning[after_open..]
                .find("```")
                .map_or(reasoning.len(), |rel| after_open + rel + 3);
            spans.push((open, close));
            i = close;
        } else if bytes[i] == b'"' {
            match closing_quote_on_line(&reasoning[i + 1..]) {
                Some(end) => {
                    spans.push((i, i + 1 + end));
                    i += 1 + end;
                }
                None => i += 1,
            }
        } else if bytes[i] == b'`' {
            let rest = &reasoning[i + 1..];
            match rest.find(|c| c == '`' || c == '\n') {
                Some(rel) if rest[rel..].starts_with('`') => {
                    spans.push((i, i + 1 + rel + 1));
                    i += 1 + rel + 1;
                }
                _ => i += 1,
            }
        } else {
            i += reasoning[i..].chars().next().map_or(1, |c| c.len_utf8());
        }
    }
    spans
}

/// Byte offset (relative to `rest`, just past the opening `"`) one past the
/// closing quote, or `None` when the line holds no balanced closing quote. A
/// `\"` escape never closes the span.
fn closing_quote_on_line(rest: &str) -> Option<usize> {
    let mut escaped = false;
    for (idx, ch) in rest.char_indices() {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(idx + 1);
        } else if ch == '\n' {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests;

fn process_stream_payload(
    app: &mut App,
    current_history: &mut String,
    markers: &StreamMarkers,
    state: &mut StreamProcessingState,
    adapter: &'static dyn ProviderAdapter,
    event_type: Option<&str>,
    payload: &str,
) -> Result<StreamPayloadOutcome, Box<dyn std::error::Error>> {
    state.wire_log.observe(event_type, payload);
    let parsed = normalize::parse_stream_payload(adapter, payload, event_type);
    note_function_call_item_lifecycle(event_type, &parsed, &mut state.content);
    let (mut chunk, merge_mode, is_replayed) = match parsed {
        super::state::ParsedStreamPayload::Ignore => {
            return Ok(StreamPayloadOutcome::default());
        }
        super::state::ParsedStreamPayload::Done => {
            state.content.done_seen = true;
            return Ok(StreamPayloadOutcome::stop());
        }
        super::state::ParsedStreamPayload::Error(msg) => {
            return Err(format!("provider stream error: {msg}").into());
        }
        super::state::ParsedStreamPayload::ReasoningItem { item, open } => {
            // Track the provider's open items: while one is open the model is thinking, and this
            // wire streams nothing for that thinking, so the silence must not be read as a stalled
            // stream (see `stream_silence_timeout_secs`).
            if open {
                state.content.mark_reasoning_started();
                state.content.open_output_items = state.content.open_output_items.saturating_add(1);
                if !state.content.thinking_open {
                    state.content.thinking_open = true;
                    render_thinking_event(markers, state, &StreamTextEvent::OpenThinking)?;
                }
            } else {
                state.content.interleaved_generation |= state.content.output_started_at.is_some();
                state.content.generation_finished_at = Some(Instant::now());
                state.content.open_output_items = state.content.open_output_items.saturating_sub(1);
                if state.content.open_output_items == 0 && state.content.thinking_open {
                    state.content.thinking_open = false;
                    render_thinking_event(markers, state, &StreamTextEvent::CloseThinking)?;
                }
            }
            if let Some(item) = item {
                // Capture the full reasoning item (incl. encrypted_content) for same-turn tool-chain replay.
                // Produces no visible output and never enters persisted history. Models like Spark may emit multiple
                // reasoning segments (different ids) before one tool_call; all must be kept. The gateway re-sends the same
                // reasoning resource in .added (partial payload) and .done (full payload) with identical ids but
                // different content, so whole-field equality dedup would judge them unequal; converge by id and keep the
                // later one (.done always comes after .added and is the protocol's authoritative final state), otherwise the same
                // resource id appears twice during replay and modelhub returns 400 (-4003).
                state.content.reasoning_items.push(item);
                crate::ai::history::compress::dedup_reasoning_items_by_id(
                    &mut state.content.reasoning_items,
                );
                state.content.refresh_reasoning_item_milli_tokens();
            }
            // The lifecycle projects only the active thinking boundary; hidden reasoning remains
            // unpersisted. It must not refresh the meaningful-progress timer, or repeated hidden
            // items could keep an apparently dead turn alive indefinitely.
            return Ok(StreamPayloadOutcome::continue_without_progress());
        }
        super::state::ParsedStreamPayload::Chunk(chunk) => {
            (chunk, StreamEventMergeMode::Append, false)
        }
        super::state::ParsedStreamPayload::ResponseTerminal {
            status,
            chunk,
            server_text,
        } => {
            // The provider declared how this response ended (Responses wire). Record it before
            // the chunk is processed: a completed response ends at its own marker (`response.completed`),
            // and an incomplete one must stay retryable even when partial visible text exists.
            match status {
                crate::ai::request::ResponseTerminalStatus::Completed => {
                    state.content.response_completed = true;
                    state.content.response_server_text = server_text;
                }
                crate::ai::request::ResponseTerminalStatus::Incomplete => {
                    state.content.response_incomplete = true;
                }
            }
            (chunk, StreamEventMergeMode::Append, false)
        }
        super::state::ParsedStreamPayload::ReplayedChunk(chunk) => {
            (chunk, StreamEventMergeMode::Append, true)
        }
        super::state::ParsedStreamPayload::SnapshotChunk(chunk) => {
            (chunk, StreamEventMergeMode::AppendMissingSuffix, false)
        }
    };

    // AIOS: capture usage block from whichever chunk carries it. OpenAI emits
    // the final `usage` on a chunk with `choices: []`, so we must pull it *before*
    // the empty-choices early return below. Anthropic splits usage across
    // `message_start` (input_tokens) and `message_delta` (output_tokens on the
    // standard wire), so merge per-field instead of replacing: keeping the
    // previous value when the new chunk reports 0 for a component prevents the
    // delta-only snapshot from zeroing out the prompt count.
    if let Some(ref usage) = chunk.usage {
        match &mut state.pending_llm_usage {
            Some((_, prev)) => {
                prev.merge_snapshot(usage.clone());
            }
            None => {
                state.pending_llm_usage = Some((chunk.model.clone(), usage.clone().normalized()));
            }
        }
    }

    let saw_finish_reason = chunk.choices.iter().any(|choice| {
        choice
            .finish_reason
            .as_deref()
            .is_some_and(|reason| !reason.trim().is_empty())
    });
    if saw_finish_reason {
        state.content.finish_reason_seen = true;
    }

    // Record the most recent non-empty finish_reason value. `length` means the server cut output at the limit,
    // the key signal for escalating this turn to retryable Truncated.
    if let Some(reason) = chunk.choices.iter().find_map(|choice| {
        choice
            .finish_reason
            .as_deref()
            .map(str::trim)
            .filter(|reason| !reason.is_empty())
    }) {
        state.content.finish_reason_value = Some(reason.to_string());
    }

    if chunk.choices.is_empty() {
        state.content.empty_choice_chunks += 1;
        if should_show_waiting_hint(app) && state.content.empty_choice_chunks >= 3 {
            let _ = upgrade_waiting_hint_for_buffering(state);
        }
        return Ok(StreamPayloadOutcome {
            should_stop: false,
            meaningful_progress: saw_finish_reason,
            non_reasoning_progress: saw_finish_reason,
        });
    }

    state.content.empty_choice_chunks = 0;

    // content_part.added / output_text.done may re-send already-present body overlapping the output_text.delta
    // increments: compute unseen suffixes from the **raw content-channel text before demux**. Deduping only by
    // assistant_text fails once demux is closed: a re-sent `reasoning`answer` prefix no longer matches the visible
    // `answer` body, and reasoning would leak into the body again.
    let mut content_channel_progress = false;
    if let Some(choice) = chunk.choices.first_mut()
        && !choice.delta.content.is_empty()
    {
        if is_replayed || matches!(merge_mode, StreamEventMergeMode::AppendMissingSuffix) {
            choice.delta.content =
                unseen_suffix(&state.content.content_replay_text, &choice.delta.content);
        }
        if !choice.delta.content.is_empty() {
            state
                .content
                .content_replay_text
                .push_str(&choice.delta.content);
            content_channel_progress = true;
        }
    }

    // Prefilled `thinking` template splitting: such reasoners write the chain into the content channel and only close with a dangling
    // `response`. While capturing, withhold — content is buffered in the splitter and not emitted to any channel
    // incrementally until `response` arrives, when the whole prefix is attributed at once to delta.reasoning_content (reusing
    // the existing thinking fold & accumulation paths) and the body stays in content. If `response` never arrives,
    // flush falls back the whole segment as content safely. Models that never arm it pass through with zero impact. Snapshots (.done)
    // were deduped above on the raw content channel, so only unseen suffixes enter the stateful splitter and nothing is
    // double-counted. content_channel_progress refreshes the idle timer, so a long withheld chain is not misjudged as
    // first-packet/idle timeout.
    if let Some(choice) = chunk.choices.first_mut()
        && !choice.delta.content.is_empty()
        // Passthrough (initial state and after CLOSE_TAG) hands content through
        // unchanged: skip the demuxer push to avoid its full-chunk to_string copy.
        && !state.content.content_think_demuxer.is_passthrough()
    {
        state.content.mark_reasoning_started();
        let (reasoning, content) = state
            .content
            .content_think_demuxer
            .push(&choice.delta.content);
        choice.delta.content = content;
        if !reasoning.is_empty() {
            // Consistent with existing semantics: reasoning_content can concatenate with prior reasoning fragments.
            choice.delta.reasoning_content =
                merge_reasoning_fragments(&choice.delta.reasoning_content, &reasoning);
        }
    }

    // reasoning_content dedup: the Responses API re-sends the same reasoning summary through multiple event paths
    // (reasoning_summary_text.{delta,done} and content_part.{added,done} carry identical summary_text). Previously only
    // SnapshotChunk (.done) got unseen-suffix dedup; Append-mode (.delta/.added) reasoning_content was not deduped, causing
    // duplicated thinking across event paths. Here both modes compute unseen suffixes, so rendering outputs only the new part.
    // When accumulating into reasoning_text, distinguish modes: Append accumulates the original text to keep degeneration
    // detection of model repetition loops (has_degenerate_reasoning_repetition depends on consecutive repeats); Snapshot
    // accumulates the deduped suffix (a snapshot re-sends already-seen text whose original was accumulated during Append).
    let original_reasoning = chunk
        .choices
        .first()
        .map(|c| c.delta.reasoning_content.clone())
        .unwrap_or_default();
    let emitted_reasoning = match merge_mode {
        StreamEventMergeMode::Append => original_reasoning.clone(),
        StreamEventMergeMode::AppendMissingSuffix => {
            unseen_suffix(&state.content.reasoning_text, &original_reasoning)
        }
    };
    let reasoning_progress = !emitted_reasoning.is_empty();

    if !original_reasoning.is_empty() {
        state.content.saw_reasoning_output = true;
        state.content.reasoning_text.push_str(&emitted_reasoning);
        state.content.count_reasoning_delta(&emitted_reasoning);

        if state
            .content
            .provider_control_leak
            .observe(&state.content.reasoning_text)
        {
            state.content.finish_reason_seen = true;
            state.content.finish_reason_value =
                Some(PROVIDER_CONTROL_LEAK_FINISH_REASON.to_string());
            state.content.tool_calls_map.clear();
            return Ok(StreamPayloadOutcome::stop_with_progress());
        }

        // A provider can decode its token stream into non-text (replacement or
        // control characters) or leak special-token placeholders such as
        // `< | box | >` / `place__holder__no__114`. Those are machine-decidable
        // corruption, not a semantic judgement. Stop before the junk reaches
        // history and let the turn loop retry once.
        if state.content.assistant_text.trim().is_empty()
            && state.content.tool_calls_map.is_empty()
            && state
                .content
                .reasoning_corruption
                .observe(&state.content.reasoning_text)
        {
            state.content.finish_reason_seen = true;
            state.content.finish_reason_value = Some(CORRUPTED_REASONING_FINISH_REASON.to_string());
            if runtime_ctx::terminal_output_enabled() {
                let _ = finalize_live_folds_before_diagnostic(state);
                side_note_input::print_output_stderr_line(
                    "\n  ⚠ 检测到模型推理输出乱码（解码损坏或泄漏特殊 token），停止当前响应并自动重试…",
                );
            }
            return Ok(StreamPayloadOutcome::stop_with_progress());
        }

        // Some long tool-chain contexts make the model verbatim-repeat one sentence in thinking. Continuing to read only
        // burns the output budget and makes the terminal look stuck; escalate to retryable truncation and let the upper layer lower the reasoning tier.
        // Gate the reasoning-tail kill on "no productive output yet": once the model is emitting visible text or tool
        // calls, a repeating reasoning tail is cosmetic (the answer is already arriving) and killing the stream would
        // discard valid content. Visible-text repetition is guarded separately below by its own detector, so a genuine
        // content loop is still caught.
        if state.content.assistant_text.trim().is_empty()
            && state.content.tool_calls_map.is_empty()
            && has_degenerate_repetition(&state.content.reasoning_text)
        {
            state.content.finish_reason_seen = true;
            state.content.finish_reason_value =
                Some(DEGENERATE_REPETITION_FINISH_REASON.to_string());
            if runtime_ctx::terminal_output_enabled() {
                let _ = finalize_live_folds_before_diagnostic(state);
                side_note_input::print_output_stderr_line(
                    "\n  ⚠ 检测到模型推理重复循环，停止当前响应并自动重试…",
                );
            }
            return Ok(StreamPayloadOutcome::stop_with_progress());
        }
    }

    let recovered_inline_events =
        recover_protocol_only_inline_tool_call_snapshot(&mut chunk, merge_mode, state);

    // Incremental events keep the model's original text; snapshot events only render unseen suffixes to avoid protocol re-sends.
    if let Some(choice) = chunk.choices.first_mut() {
        choice.delta.reasoning_content = emitted_reasoning;
    }

    let external_tool_progress =
        process_external_tool_calls_delta(app, markers, state, &chunk, merge_mode);

    let (events, mut internal_tool_call_events) = extract_chunk_events_streaming(
        &chunk,
        markers.hidden_begin,
        markers.hidden_end,
        &mut state.content.thinking_open,
        &mut state.content.hidden_meta_parse,
        &mut state.content.internal_tool_call_streamer,
        &mut state.content.hermes_tool_call_streamer,
        &mut state.content.anthropic_tool_call_streamer,
        &mut state.content.bare_xml_tool_call_streamer,
        &mut state.content.inline_markup_normalizer,
    );
    internal_tool_call_events.extend(recovered_inline_events);
    let (saw_hallucinated_marker, internal_tool_progress) =
        process_internal_tool_calls(app, markers, state, internal_tool_call_events);
    let mut non_reasoning_progress = content_channel_progress
        || saw_finish_reason
        || external_tool_progress
        || internal_tool_progress;
    let mut meaningful_progress = non_reasoning_progress || reasoning_progress;
    if saw_hallucinated_marker {
        // The model acts out "tool call → tool result" in visible body, emitting internal protocol markers that the system
        // never generates (`<function_results>` etc.). The streamer already strips the whole block; here we stop the stream and
        // reuse the degenerate_repetition downgrade-retry path so hallucinated body is never persisted to poison the next request. This is a
        // zero-false-positive signal: legitimate repeated code/wording never contains internal protocol markers, so no text-statistical threshold is needed.
        state.content.finish_reason_seen = true;
        state.content.finish_reason_value = Some(DEGENERATE_REPETITION_FINISH_REASON.to_string());
        if runtime_ctx::terminal_output_enabled() {
            let _ = finalize_live_folds_before_diagnostic(state);
            side_note_input::print_output_stderr_line(
                "\n  ⚠ 检测到模型伪造工具结果标记（输出退化），停止当前响应并自动重试…",
            );
        }
        return Ok(StreamPayloadOutcome::stop_with_progress());
    }

    // Total tool-argument cap as a backstop: after the model opens a tool call it should close quickly (id/name/few args).
    // If the argument stream keeps growing until it passes MAX_TOOL_ARG_BYTES, the model is looping forever emitting arguments
    // (the incident was apply_patch arguments streaming for 20+ minutes). Such degeneration has no text-repetition signature
    // (new content every time), so repetition detection cannot catch it; only this total cap can. On hit, stop the stream and
    // reuse the degenerate_repetition downgrade-retry path instead of waiting forever for End/finish_reason.
    let tool_arg_bytes = state
        .content
        .tool_calls_map
        .iter()
        .map(|(_index, builder)| builder.arguments.len())
        .sum::<usize>();
    if tool_arg_bytes > MAX_TOOL_ARG_BYTES {
        state.content.finish_reason_seen = true;
        state.content.finish_reason_value = Some(DEGENERATE_REPETITION_FINISH_REASON.to_string());
        // The stream was cut off: the model may still be generating arguments, so even JSON that happens to be valid at
        // the cut instant must not run as a complete tool call (same principle as stream_idle_timed_out).
        state.content.tool_args_cap_exceeded = true;
        if runtime_ctx::terminal_output_enabled() {
            let _ = finalize_live_folds_before_diagnostic(state);
            side_note_input::print_output_stderr_line(&format!(
                "\n  ⚠ 工具调用参数累积超过上限（{tool_arg_bytes} 字节 > {MAX_TOOL_ARG_BYTES}），判定输出退化，停止当前响应并自动重试…"
            ));
        }
        return Ok(StreamPayloadOutcome::stop_with_progress());
    }

    if events.is_empty() {
        if stop_for_oversized_bare_checkpoint(state) {
            return Ok(StreamPayloadOutcome::stop_with_progress());
        }
        return Ok(StreamPayloadOutcome {
            should_stop: false,
            meaningful_progress,
            non_reasoning_progress,
        });
    }
    for event in events {
        match event {
            StreamTextEvent::AppendHiddenMeta(text) => {
                state.content.hidden_meta.push_str(&text);
            }
            StreamTextEvent::OpenThinking
            | StreamTextEvent::AppendThinking(_)
            | StreamTextEvent::CloseThinking => {
                render_thinking_event(markers, state, &event)?;
            }
            other => {
                let Some(content) = stream_text_event_to_content(
                    &other,
                    markers,
                    merge_mode,
                    &state.content.assistant_text,
                ) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                // Step 6: pluggable stream filters (`state.filters`; the port lives in ports/stream.rs).
                // An empty chain passes through (zero behavior change); None = drop this chunk's visible text, keep it out of
                // assistant_text / the terminal, and out of the degeneration-repeat detection below.
                let Some(content) = state.filters.apply(content) else {
                    continue;
                };
                if content.is_empty() {
                    continue;
                }
                let assistant_len_before = state.content.assistant_text.len();
                commit_visible_content(app, current_history, markers, state, content)?;
                let appended = state.content.assistant_text.len() > assistant_len_before;
                meaningful_progress |= appended;
                non_reasoning_progress |= appended;

                // Symmetric to the reasoning path: the model can also degenerate into verbatim repetition of one phrase in the
                // **visible output** (the incident was assistant content repeating one phrase verbatim until it filled the
                // output budget, producing 160k chars of junk that got persisted and poisoned the next request, triggering a provider
                // 400 InvalidParameter). Previously the degeneration guard only hung on reasoning_content, leaving visible
                // text completely unguarded. On hit, strip the repeated junk tail so the preserved partial text is clean,
                // set finish_reason and stop the stream; the upper layer retries downgraded.
                if let Some(repeated_len) =
                    degenerate_repetition_strip_len(&state.content.assistant_text)
                {
                    // Drop the entire looped suffix from the partial text: without this, the junk would ride into
                    // the retry/finalize as "partial progress" and could be persisted, poisoning the next request.
                    truncate_trailing_chars(&mut state.content.assistant_text, repeated_len);
                    mark_degenerate_visible_repetition(state);
                    return Ok(StreamPayloadOutcome::stop_with_progress());
                }
            }
        }
    }

    if stop_for_oversized_bare_checkpoint(state) {
        return Ok(StreamPayloadOutcome::stop_with_progress());
    }

    // Keep streaming until explicit stream end ([DONE]/EOF) or the outer loop's
    // short post-finish grace window expires. Some providers can set
    // finish_reason before all visible content chunks are delivered.
    Ok(StreamPayloadOutcome {
        should_stop: false,
        meaningful_progress,
        non_reasoning_progress,
    })
}
