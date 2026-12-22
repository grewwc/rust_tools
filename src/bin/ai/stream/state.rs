use std::{cell::RefCell, collections::VecDeque, time::Instant};

use rust_tools::cw::SkipMap;

pub(in crate::ai) use crate::ai::request::ParsedStreamPayload;
use crate::ai::{
    ports::stream::FilterChain,
    request::{DIGEST_BEGIN, DIGEST_END},
    types::{AUDIT_REPORT_CLOSE, AUDIT_REPORT_OPEN, FunctionCall, StreamResult, ToolCall},
};

use super::{
    MarkdownStreamRenderer,
    inline_recovery::InlineMarkupNormalizer,
    runtime::{ProviderControlLeakScanner, ReasoningCorruptionScanner},
    splitter::{
        AnthropicXmlToolCallStreamer, BareXmlToolCallStreamer, HermesXmlToolCallStreamer,
        InternalToolCallStreamer, StreamSplitter,
    },
    think_demux::ContentThinkDemuxer,
    wire_log::StreamWireLog,
};

/// Stream text protocol markers (embedded into history / assistant_text, and re-mapped to
/// header/footer labels at terminal display time; see `ThinkingFoldState` and the markdown renderer).
pub(super) const THINKING_TAG_TEXT: &str = "╭─ thinking";
pub(super) const END_THINKING_TAG_TEXT: &str = "╰─ done thinking";
pub(super) const HIDDEN_META_OPEN: &str = "<meta:self_note>";
pub(super) const HIDDEN_META_CLOSE: &str = "</meta:self_note>";

pub(super) struct StreamMarkers {
    pub(super) thinking_tag: String,
    pub(super) end_thinking_tag: String,
    pub(super) hidden_begin: &'static str,
    pub(super) hidden_end: &'static str,
    pub(super) subagent_fold_header: Option<String>,
    pub(super) subagent_fold_footer: Option<String>,
}

impl StreamMarkers {
    pub(super) fn new() -> Self {
        Self {
            thinking_tag: THINKING_TAG_TEXT.to_string(),
            end_thinking_tag: END_THINKING_TAG_TEXT.to_string(),
            hidden_begin: HIDDEN_META_OPEN,
            hidden_end: HIDDEN_META_CLOSE,
            subagent_fold_header: None,
            subagent_fold_footer: None,
        }
    }

    pub(super) fn enable_subagent_preview(&mut self, agent_name: &str) {
        let agent_name = agent_name.trim();
        let suffix = if agent_name.is_empty() {
            String::new()
        } else {
            format!(" {agent_name}")
        };
        self.subagent_fold_header = Some(format!("subagent{suffix}"));
        self.subagent_fold_footer = Some(format!("done subagent{suffix}"));
    }

    pub(super) fn subagent_preview_enabled(&self) -> bool {
        self.subagent_fold_header.is_some() && self.subagent_fold_footer.is_some()
    }
}

pub(super) struct StreamProcessingState {
    pub(super) framing: StreamFramingState,
    pub(super) render: StreamRenderState,
    pub(super) content: StreamContentState,
    /// Pluggable stream filter chain (Step 6: applied at the visible-content commit point of
    /// `process_stream_payload`; empty chain = pass-through, zero behavior change).
    pub(super) filters: FilterChain,
    /// Last-seen `(echoed_model, usage)` from any chunk during this stream.
    /// Handed to the kernel's `/dev/llm` when the stream finalizes.
    pub(super) pending_llm_usage: Option<(String, super::super::request::StreamUsage)>,
    /// Raw-wire recorder (see `wire_log`): inert when the
    /// `AIOS_STREAM_WIRE_LOG` switch is set to `0` when the response stream starts.
    pub(super) wire_log: StreamWireLog,
    /// Per-model silence allowance (`models/*.json` → `stream_silence_timeout_secs`) resolved when
    /// the response stream starts; `None` keeps the runtime's calibrated connection bound.
    pub(super) model_silence_timeout_secs: Option<u64>,
}

impl StreamProcessingState {
    pub(super) fn new() -> Self {
        Self::with_filters(FilterChain::new())
    }

    pub(super) fn with_filters(filters: FilterChain) -> Self {
        Self {
            framing: StreamFramingState::new(),
            render: StreamRenderState::new(),
            content: StreamContentState::new(),
            filters,
            pending_llm_usage: None,
            wire_log: StreamWireLog::disabled(),
            model_silence_timeout_secs: None,
        }
    }
}

pub(super) struct StreamFramingState {
    pub(super) decode_error_count: usize,
    pub(super) pending: Vec<u8>,
    /// Byte offset into `pending` already checked for a newline. Scanning resumes
    /// here after each chunk so a long line split across many chunks is examined
    /// once instead of from the start on every read.
    pub(super) pending_scan_offset: usize,
    pub(super) sse_event_type: Option<String>,
    pub(super) sse_event_data: String,
}

impl StreamFramingState {
    fn new() -> Self {
        Self {
            decode_error_count: 0,
            pending: Vec::with_capacity(4096),
            pending_scan_offset: 0,
            sse_event_type: None,
            sse_event_data: String::with_capacity(4096),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct SseEvent {
    pub(super) event_type: Option<String>,
    pub(super) payload: String,
}

pub(super) struct StreamRenderState {
    pub(super) markdown: MarkdownStreamRenderer,
    /// Withhold non-thinking assistant prose until the stream outcome and the
    /// driver's final-response gates are known.
    pub(super) defer_assistant_body: bool,
    /// Whether this model stream already told a remote client that assistant
    /// prose is about to stream. Retries create a fresh render state.
    pub(super) serve_body_pending_published: bool,
    pub(super) waiting_hint_active: bool,
    pub(super) waiting_hint_buffering: bool,
    pub(super) waiting_hint_tool_call: bool,
    /// Plain text of the waiting-hint row currently drawn on its own line (empty when none is drawn).
    /// The erase recomputes the hint's physical row count from this text, because a terminal that
    /// narrowed after the hint was written re-wraps the row that is already on screen.
    pub(super) waiting_hint_line: String,
    /// Throttle stamp for in-place live-rate rewrites of a waiting hint — the
    /// deferred-body "generating…" hint and the tool-call "receiving `X` arguments…"
    /// hint share it (see `refresh_deferred_body_rate_hint` /
    /// `refresh_tool_call_rate_hint` in runtime/hints.rs); it bounds terminal repaints
    /// while chunks keep flowing.
    pub(super) waiting_hint_rate_refreshed_at: Option<Instant>,
    pub(super) printed_tool_calls_header: bool,
    pub(super) current_printing_index: Option<usize>,
    pub(super) terminal_dedupe: Option<TerminalDedupeState>,
    pub(super) terminal_splitter: StreamSplitter,
    pub(super) thinking_fold: ThinkingFoldState,
    pub(super) subagent_fold: ThinkingFoldState,
    /// Terminal display only: strips `<<<IMAGE_DIGEST>>> ... <<<END_IMAGE_DIGEST>>>` ranges
    /// (model-visible text / history are unaffected), and handles sentinels split across chunks.
    pub(super) digest_filter: HiddenRegionTerminalFilter,
    /// Terminal display only: replaces `<audit_report>...</audit_report>` with a short
    /// notice so the machine-checked payload never reaches the terminal verbatim.
    pub(super) audit_filter: HiddenRegionTerminalFilter,
}

impl StreamRenderState {
    fn new() -> Self {
        Self {
            markdown: MarkdownStreamRenderer::new(),
            defer_assistant_body: false,
            serve_body_pending_published: false,
            waiting_hint_active: false,
            waiting_hint_buffering: false,
            waiting_hint_tool_call: false,
            waiting_hint_line: String::new(),
            waiting_hint_rate_refreshed_at: None,
            printed_tool_calls_header: false,
            current_printing_index: None,
            terminal_dedupe: None,
            terminal_splitter: StreamSplitter::new(),
            thinking_fold: ThinkingFoldState::new(),
            subagent_fold: ThinkingFoldState::new_with_labels("subagent", "done subagent", false),
            digest_filter: HiddenRegionTerminalFilter::strip(DIGEST_BEGIN, DIGEST_END),
            audit_filter: HiddenRegionTerminalFilter::replace(
                AUDIT_REPORT_OPEN,
                AUDIT_REPORT_CLOSE,
                AUDIT_REPORT_HIDDEN_NOTICE,
            ),
        }
    }

    /// Terminal projection of streamed text: runtime-owned regions (image digest,
    /// audit envelope) never reach the terminal, while `current_history` /
    /// `assistant_text` keep the original bytes.
    pub(super) fn push_terminal_text(&mut self, content: &str) -> String {
        let digest_stripped = self.digest_filter.push(content);
        self.audit_filter.push(&digest_stripped)
    }

    /// Flush both terminal projections at a stream boundary.
    pub(super) fn flush_terminal_text(&mut self) -> String {
        let mut out = self.digest_filter.flush();
        out.push_str(&self.audit_filter.flush());
        out
    }
}

/// Terminal notice written in place of a hidden `<audit_report>` envelope.
pub(super) const AUDIT_REPORT_HIDDEN_NOTICE: &str = "[audit report · machine-checked JSON hidden from the terminal; full text stays in session history]";

/// Hidden-region filter for terminal display: removes `begin ... end` ranges from
/// **terminal output only**, correctly handling sentinels split across chunks;
/// model-visible text and history do not go through here.
pub(super) struct HiddenRegionTerminalFilter {
    begin: &'static str,
    end: &'static str,
    /// Written to the terminal in place of a closed region; empty drops it silently.
    replacement: &'static str,
    /// The stream ended with the region still open: `true` restores the staged body
    /// (narration must not vanish), `false` shows `replacement` instead (a machine
    /// payload must never be dumped verbatim).
    restore_unclosed: bool,
    /// Whether the BEGIN sentinel has been passed (currently inside the region).
    in_region: bool,
    /// Pending tail: held while confirming whether it forms a sentinel prefix (at most longest sentinel length - 1).
    pending: String,
    /// Text staged after the region is confirmed entered (only flushed back out if the stream ends while still unclosed).
    suppressed: String,
}

impl HiddenRegionTerminalFilter {
    /// Drops the region from the terminal; an unclosed region is restored at flush.
    pub(super) fn strip(begin: &'static str, end: &'static str) -> Self {
        Self {
            begin,
            end,
            replacement: "",
            restore_unclosed: true,
            in_region: false,
            pending: String::new(),
            suppressed: String::new(),
        }
    }

    /// Replaces the region with `replacement`; an unclosed region shows the
    /// replacement instead of the staged body.
    pub(super) fn replace(
        begin: &'static str,
        end: &'static str,
        replacement: &'static str,
    ) -> Self {
        Self {
            begin,
            end,
            replacement,
            restore_unclosed: false,
            in_region: false,
            pending: String::new(),
            suppressed: String::new(),
        }
    }

    /// Feeds in a chunk of streamed content and returns the part that **can be written to the terminal**.
    pub(super) fn push(&mut self, content: &str) -> String {
        let mut out = String::with_capacity(content.len());
        self.pending.push_str(content);
        loop {
            let target = if self.in_region { self.end } else { self.begin };
            let Some(idx) = self.pending.find(target) else {
                break;
            };
            if self.in_region {
                // Drop the region body and its END sentinel, then show the replacement notice.
                self.in_region = false;
                self.suppressed.clear();
                self.pending.drain(..idx + target.len());
                out.push_str(self.replacement);
            } else {
                // Emit the text before BEGIN and enter the region
                out.push_str(&self.pending[..idx]);
                self.in_region = true;
                self.pending.drain(..idx + target.len());
            }
        }
        if self.in_region {
            // Inside the region, keep only the suffix that could genuinely form END; move the rest into suppressed.
            let hold_len = marker_prefix_suffix_len(&self.pending, self.end);
            let commit_len = self.pending.len() - hold_len;
            if commit_len > 0 {
                let committed: String = self.pending.drain(..commit_len).collect();
                self.suppressed.push_str(&committed);
            }
        } else {
            // Normal state keeps only the suffix that could genuinely form BEGIN. Ordinary body text must pass through immediately,
            // not be held back as a fixed tail only to bypass the dedup/style pipeline at flush time.
            let hold_len = marker_prefix_suffix_len(&self.pending, self.begin);
            let emit_len = self.pending.len() - hold_len;
            out.push_str(&self.pending[..emit_len]);
            self.pending.drain(..emit_len);
        }
        out
    }

    /// Flush at stream end: an unclosed region is either restored (narration must not
    /// vanish) or replaced by the notice (a machine payload is never dumped verbatim);
    /// the sentinel-prefix tail of ordinary text is emitted too.
    pub(super) fn flush(&mut self) -> String {
        let mut out = String::new();
        if self.in_region {
            if self.restore_unclosed {
                out.push_str(&std::mem::take(&mut self.suppressed));
            } else {
                self.suppressed.clear();
                self.pending.clear();
                out.push_str(self.replacement);
            }
            self.in_region = false;
        }
        out.push_str(&std::mem::take(&mut self.pending));
        out
    }
}

/// Returns the longest number of bytes at the end of `text` that overlap the prefix of `marker`.
fn marker_prefix_suffix_len(text: &str, marker: &str) -> usize {
    let max_len = text.len().min(marker.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && marker.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

/// Thinking fold state: maintains a rolling window so only the most recent N body physical lines are shown in the terminal,
/// older content is folded away, while streaming output stays real-time.
pub(super) struct ThinkingFoldState {
    /// Maximum visible body physical lines (excluding the one-line fold hint)
    pub(super) max_visible_lines: usize,
    /// Completed thinking logical lines (ring buffer holding only the most recent max_visible_lines candidate lines)
    pub(super) recent_lines: VecDeque<String>,
    /// The incomplete line currently being streamed
    pub(super) current_line: String,
    /// Total completed line count (including folded lines)
    pub(super) total_lines: usize,
    /// Number of terminal physical rows occupied by the current fold window (body only, excluding the header). The cursor sits on the last
    /// body line, or on the blank row below the header when the body is empty.
    pub(super) window_rows: usize,
    /// Body plain-text physical lines actually written to the terminal last time (including indentation/wrapping, excluding ANSI / header), used to
    /// recompute how many physical rows the old window occupies at the **current** column width after a terminal resize, so cursor-up leaves no residue.
    pub(super) rendered_body_lines: Vec<String>,
    /// Extra right-side columns reserved when redrawing the body. xterm.js uses delayed-wrap on the last column; if the body
    /// exactly fills a line, the next line break may occupy an extra physical row not counted by cursor-up and push the old frame into scrollback.
    pub(super) rewrite_right_margin_cols: usize,
    /// Whether active thinking fold mode is in effect
    pub(super) active: bool,
    /// Whether a fold header is on screen. Streaming redraws clear and replace it along with the body; thinking completion changes it
    /// in place to `✓ thinking`. When the body is empty, the cursor is one row below this header.
    pub(super) header_drawn: bool,
    /// Plain text of the header row currently drawn on screen (empty before the first header write).
    /// The erase steps recompute its physical row count from this text instead of assuming exactly one
    /// row, so a header re-wrapped by a narrowed terminal is still fully covered by the cursor-up erase.
    pub(super) header_rendered_line: String,
    /// Fold-block header text (e.g. `○ thinking` / `subagent explore`).
    pub(super) header_label: String,
    /// Fold-block footer text (e.g. `✓ thinking` / `done subagent explore`).
    pub(super) footer_label: String,
    /// Whether to skip blank lines inside the fold window. Thinking suits compact display; subagent body text stays as-is.
    pub(super) skip_blank_lines: bool,
    /// Append-only line layouts, rebuilt when terminal geometry or the row budget changes.
    pub(super) wrap_cache: RefCell<ThinkingFoldWrapCache>,
}

#[derive(Default)]
pub(super) struct ThinkingFoldWrapCache {
    pub(super) cols: usize,
    pub(super) max_rows: usize,
    pub(super) lines: VecDeque<ThinkingFoldWrappedLine>,
}

#[derive(Default)]
pub(super) struct ThinkingFoldWrappedLine {
    pub(super) index: usize,
    pub(super) source_bytes: usize,
    pub(super) completed_rows: usize,
    pub(super) recent_rows: VecDeque<String>,
    pub(super) current_row: String,
}

impl ThinkingFoldState {
    pub(super) fn new() -> Self {
        // The thinking phase is marked in progress with `○ thinking` and closed out with `✓ thinking`
        // (a checkmark instead of "done"), avoiding the redundant "thinking / done thinking" pair of words.
        Self::new_with_labels("○ thinking", "✓ thinking", true)
    }

    pub(super) fn new_with_labels(
        header_label: impl Into<String>,
        footer_label: impl Into<String>,
        skip_blank_lines: bool,
    ) -> Self {
        Self {
            max_visible_lines: usize::MAX,
            recent_lines: VecDeque::new(),
            current_line: String::new(),
            total_lines: 0,
            window_rows: 0,
            rendered_body_lines: Vec::new(),
            rewrite_right_margin_cols: 0,
            active: false,
            header_drawn: false,
            header_rendered_line: String::new(),
            header_label: header_label.into(),
            footer_label: footer_label.into(),
            skip_blank_lines,
            wrap_cache: RefCell::new(ThinkingFoldWrapCache::default()),
        }
    }

    pub(super) fn set_labels(
        &mut self,
        header_label: impl Into<String>,
        footer_label: impl Into<String>,
    ) {
        self.header_label = header_label.into();
        self.footer_label = footer_label.into();
    }

    pub(super) fn reset(&mut self) {
        self.recent_lines.clear();
        self.current_line.clear();
        self.total_lines = 0;
        self.window_rows = 0;
        self.rendered_body_lines.clear();
        self.active = false;
        self.header_drawn = false;
        self.header_rendered_line.clear();
        self.wrap_cache.get_mut().lines.clear();
    }
}

pub(super) struct TerminalDedupeState {
    pub(super) candidate: String,
    pub(super) buffered_terminal_output: String,
}

/// Text-based live estimate with one rounding step across all received chunks.
#[derive(Default)]
pub(super) struct StreamTokenEstimate {
    ascii: u64,
    non_ascii: u64,
}

impl StreamTokenEstimate {
    pub(super) fn observe(&mut self, text: &str) -> u64 {
        for ch in text.chars() {
            if ch.is_ascii() {
                self.ascii = self.ascii.saturating_add(1);
            } else {
                self.non_ascii = self.non_ascii.saturating_add(1);
            }
        }
        self.non_ascii.saturating_add(self.ascii.div_ceil(4))
    }
}

pub(super) struct StreamContentState {
    pub(super) thinking_open: bool,
    pub(super) empty_choice_chunks: usize,
    pub(super) finish_reason_seen: bool,
    /// Before finish_reason was received, the response stream made no valid progress for a sustained period and hit the idle timeout.
    /// This is a transport interruption; unconfirmed-incomplete tool calls must not be handed to the execution layer.
    pub(super) stream_idle_timed_out: bool,
    /// This attempt delivered deliverable model output (visible text or growing tool-call
    /// arguments) before it ended. Hidden reasoning keeps the idle watchdog alive but does
    /// not set this flag; retry policy uses it to distinguish a productive long generation
    /// from a dead connection without replaying long hidden reasoning indefinitely.
    pub(super) had_meaningful_progress: bool,
    /// The exact value of the most recent non-empty `finish_reason` (e.g. `stop` / `length` / `tool_calls`).
    /// `length` means the server truncated due to the output limit — an earlier, more accurate truncation
    /// signal than "tool JSON parse failure", used to upgrade this turn's outcome to retryable `Truncated`.
    pub(super) finish_reason_value: Option<String>,
    /// Whether this turn had tool calls dropped due to incomplete arguments JSON. Typical case: a large `write_file`
    /// hits the output limit and gets truncated: half a JSON → dropped → the turn has no valid tool calls.
    /// Judging only by "no tool calls + some text" would misread it as normal completion and end silently.
    pub(super) dropped_malformed_tool_call: bool,
    /// The provider declared this response finished (`response.completed`): every item has been
    /// delivered, so the silence that follows is the socket closing rather than a stalled stream.
    /// It must neither be reported as a stream failure nor discard the tool calls already received.
    pub(super) response_completed: bool,
    /// The provider declared this response incomplete (`response.incomplete`, or a terminal event
    /// whose status is not `completed`): the model was stopped, not finished, so partial visible
    /// text is not an answer and the turn must stay retryable.
    pub(super) response_incomplete: bool,
    /// Server-assembled visible text carried by the terminal event (`response.completed`
    /// `output[]`; see `ParsedStreamPayload::ResponseTerminal::server_text`). Empty when
    /// the wire has no server-side copy. The finalize path reconciles it against the
    /// delta-assembled text to catch a tail lost in transport despite declared completion.
    pub(super) response_server_text: String,
    /// The SSE `[DONE]` terminator (or `done` event name) was observed: the provider closed
    /// its end of the stream deliberately. Together with `finish_reason_seen` and
    /// `response_completed` this distinguishes a declared end from a connection that
    /// simply stopped mid-generation with no end marker at all.
    pub(super) done_seen: bool,
    /// Accumulated tool-call arguments exceeded the `MAX_TOOL_ARG_BYTES` cap and the stream was force-stopped. Same reasoning as
    /// `stream_idle_timed_out`: the stream was cut off by the runtime and the model may still be generating,
    /// so JSON that merely happens to be valid at the cut-off moment must not be handed to the execution layer as a complete tool call.
    pub(super) tool_args_cap_exceeded: bool,
    pub(super) saw_reasoning_output: bool,
    /// First observed reasoning/output timestamps, used for display-only throughput metrics.
    pub(super) reasoning_started_at: Option<Instant>,
    pub(super) output_started_at: Option<Instant>,
    /// Last generated text/item arrival, excluding trailing usage and socket grace.
    pub(super) generation_finished_at: Option<Instant>,
    pub(super) interleaved_generation: bool,
    /// Approximate reasoning token total used by the in-progress thinking-fold header
    /// rate before provider usage arrives.
    pub(super) live_reasoning_tokens: u64,
    /// Approximate non-reasoning (output) token total used by the deferred-body
    /// "generating…" rate hint before provider usage arrives. Counts committed
    /// non-thinking body text; arguments use a separate live counter while
    /// sharing the output timing window.
    pub(super) live_output_tokens: u64,
    /// First received argument delta of the tool call currently named on the receiving hint
    /// (`receiving `X` arguments…`) and the approximate token total of the arguments received
    /// since. Arguments are never rendered, so this window is the only measure of how fast a
    /// large payload (apply_patch / execute_command / task / …) is still arriving; both fields
    /// reset when the hint opens for another tool call.
    pub(super) tool_args_started_at: Option<Instant>,
    pub(super) live_tool_arg_tokens: u64,
    reasoning_token_estimate: StreamTokenEstimate,
    output_token_estimate: StreamTokenEstimate,
    tool_arg_token_estimate: StreamTokenEstimate,
    pub(super) tool_calls_map: SkipMap<usize, ToolCallBuilder>,
    /// Composite key resolved for the most recent tool call without an `index`,
    /// used to attach later parameter-continuation deltas (which have neither id
    /// nor index) onto that same tool call.
    pub(super) last_indexless_tool_call_key: Option<usize>,
    pub(super) assistant_text: String,
    /// Raw text already consumed on the content channel (prior to think demux).
    /// Responses-compatible gateways re-send parts already streamed via
    /// `output_text.delta` through `content_part.added` in full; dedupe by raw
    /// content here so a complete `thinking...` response body is not appended
    /// again as new text once demux is closed.
    pub(super) content_replay_text: String,
    pub(super) hidden_meta: String,
    /// Raw `reasoning_content` returned by the model (without the display-only
    /// `thinking` markers), forwarded to history via StreamResult at the end of
    /// the turn so the next turn can send it back verbatim to the backend
    /// (required for DeepSeek thinking-mode).
    pub(super) reasoning_text: String,
    /// Incremental scan over `reasoning_text` for a leaked provider control envelope
    /// (see `ProviderControlLeakScanner`); keeps the per-fragment check linear.
    pub(super) provider_control_leak: ProviderControlLeakScanner,
    /// Incremental guard for a reasoning stream that decodes into garbage
    /// (replacement/control characters or leaked special-token placeholders).
    pub(super) reasoning_corruption: ReasoningCorruptionScanner,
    /// Complete `reasoning` output items captured from the Responses stream this
    /// turn (including encrypted_content). Only used for same-turn tool-chain
    /// replay; never persisted to history.
    pub(super) reasoning_items: Vec<serde_json::Value>,
    /// Cumulative estimated millitokens (1/1000 token) of reasoning activity seen on
    /// this stream: rendered reasoning-text deltas plus captured reasoning items. The
    /// idle watchdog extends the wait for hidden reasoning only while this grows at
    /// or above `MIN_REASONING_ACTIVITY_TOKENS_PER_SEC`, so a trickle cannot keep an
    /// otherwise dead stream open forever.
    pub(super) reasoning_delta_milli_tokens: u64,
    pub(super) reasoning_item_milli_tokens: u64,
    /// Output items the provider declared open (`response.output_item.added`) and has not closed
    /// yet, of any kind: a reasoning item while the model thinks (this wire streams no content for
    /// the thinking itself) or a `function_call` item while that call's argument payload is
    /// generated server-side. While this is non-zero the silence is declared work, so the stream
    /// layer allows it the window documented at `STREAM_DECLARED_ITEM_TIMEOUT_SECS` instead of the
    /// connection bound.
    pub(super) open_output_items: usize,
    pub(super) hidden_meta_parse: HiddenMetaParseState,
    pub(super) internal_tool_call_idx: usize,
    pub(super) internal_tool_call_streamer: InternalToolCallStreamer,
    pub(super) hermes_tool_call_streamer: HermesXmlToolCallStreamer,
    pub(super) anthropic_tool_call_streamer: AnthropicXmlToolCallStreamer,
    pub(super) bare_xml_tool_call_streamer: BareXmlToolCallStreamer,
    /// Stateful namespace marker normalizer: reassembles a truncated `<｜｜DSML｜｜…>` across chunks.
    pub(super) inline_markup_normalizer: InlineMarkupNormalizer,
    /// Splits reasoning chains inlined in the content channel (pre-filled `<think>` template) back out into reasoning using a dangling `</think>`.
    /// Pass-through by default (zero impact on models that are not armed); armed only in `stream_response` for models declaring
    /// `reasoning_in_content`.
    pub(super) content_think_demuxer: ContentThinkDemuxer,
}

/// Project the raw server snapshot to the visible form the client assembled:
/// hidden `<meta:self_note>` regions and bare context checkpoints are not part
/// of the delta-assembled assistant body even though the snapshot carries them.
/// This reuses the streaming parser so literal tags inside Markdown code stay
/// visible and nested/unclosed regions follow the same rules as the live stream.
fn reconciliation_text(text: &str) -> String {
    let without_digest = crate::ai::request::strip_digest_blocks(text);
    super::extract::visible_body_after_hidden_meta(&without_digest)
}

/// Whether the delta-assembled body lost its tail in transport: the server copy is
/// longer, the client body is its strict prefix after hidden-region normalization,
/// and the missing tail carries non-whitespace content. Any other difference
/// (rephrasing, reordering, extra whitespace) is not machine-decidable and must
/// never trigger a retry.
pub(super) fn response_server_text_mismatch(client_text: &str, server_text: &str) -> bool {
    if server_text.is_empty() {
        return false;
    }
    // The client body is already the visible output of the streaming parser;
    // running hidden-region parsing over it again would reinterpret restored
    // literal text (for example `<meta:self_note>` inside an unclosed checkpoint).
    let client = crate::ai::request::strip_digest_blocks(client_text);
    let server = reconciliation_text(server_text);
    let (client, server) = (client.trim(), server.trim());
    if client.is_empty() || client == server {
        return false;
    }
    // `starts_with` guarantees `client.len()` is a char boundary of `server`.
    server.len() > client.len()
        && server.starts_with(client)
        && !server[client.len()..].trim().is_empty()
}

impl StreamContentState {
    fn new() -> Self {
        Self {
            thinking_open: false,
            empty_choice_chunks: 0,
            finish_reason_seen: false,
            stream_idle_timed_out: false,
            had_meaningful_progress: false,
            finish_reason_value: None,
            dropped_malformed_tool_call: false,
            response_completed: false,
            response_incomplete: false,
            response_server_text: String::new(),
            done_seen: false,
            tool_args_cap_exceeded: false,
            saw_reasoning_output: false,
            reasoning_started_at: None,
            output_started_at: None,
            generation_finished_at: None,
            interleaved_generation: false,
            live_reasoning_tokens: 0,
            live_output_tokens: 0,
            tool_args_started_at: None,
            live_tool_arg_tokens: 0,
            reasoning_token_estimate: StreamTokenEstimate::default(),
            output_token_estimate: StreamTokenEstimate::default(),
            tool_arg_token_estimate: StreamTokenEstimate::default(),
            tool_calls_map: SkipMap::default(),
            last_indexless_tool_call_key: None,
            assistant_text: String::new(),
            content_replay_text: String::new(),
            hidden_meta: String::new(),
            reasoning_text: String::new(),
            provider_control_leak: ProviderControlLeakScanner::new(),
            reasoning_corruption: ReasoningCorruptionScanner::new(),
            reasoning_items: Vec::new(),
            reasoning_delta_milli_tokens: 0,
            reasoning_item_milli_tokens: 0,
            open_output_items: 0,
            hidden_meta_parse: HiddenMetaParseState::default(),
            internal_tool_call_idx: 0,
            internal_tool_call_streamer: InternalToolCallStreamer::new(),
            hermes_tool_call_streamer: HermesXmlToolCallStreamer::new(),
            anthropic_tool_call_streamer: AnthropicXmlToolCallStreamer::new(),
            bare_xml_tool_call_streamer: BareXmlToolCallStreamer::new(),
            inline_markup_normalizer: InlineMarkupNormalizer::new(),
            content_think_demuxer: ContentThinkDemuxer::new(),
        }
    }

    pub(super) fn mark_reasoning_started(&mut self) {
        self.interleaved_generation |= self.output_started_at.is_some();
        self.generation_finished_at = Some(Instant::now());
        if self.reasoning_started_at.is_none() {
            self.reasoning_started_at = self.generation_finished_at;
        }
    }

    pub(super) fn mark_output_started(&mut self) {
        self.generation_finished_at = Some(Instant::now());
        if self.output_started_at.is_none() {
            self.output_started_at = self.generation_finished_at;
        }
    }

    pub(super) fn count_reasoning_delta(&mut self, text: &str) {
        if !text.is_empty() {
            self.mark_reasoning_started();
            self.live_reasoning_tokens = self.reasoning_token_estimate.observe(text);
            self.reasoning_delta_milli_tokens = self
                .reasoning_delta_milli_tokens
                .saturating_add(reasoning_text_milli_tokens(text));
        }
    }

    /// Estimated reasoning activity in millitokens (1/1000 token): rendered reasoning
    /// text deltas plus captured reasoning output items.
    pub(super) fn reasoning_activity_milli_tokens(&self) -> u64 {
        self.reasoning_delta_milli_tokens
            .saturating_add(self.reasoning_item_milli_tokens)
    }

    /// Recompute captured reasoning items' estimated activity after a capture or dedup.
    /// Runs only on reasoning item lifecycle events, not on every chunk.
    pub(super) fn refresh_reasoning_item_milli_tokens(&mut self) {
        // When the stream already rendered reasoning text deltas, that text was counted
        // already; a captured item repeating the same text must not count twice.
        let count_plaintext = !self.saw_reasoning_output;
        self.reasoning_item_milli_tokens = self
            .reasoning_items
            .iter()
            .map(|item| reasoning_item_milli_tokens(item, count_plaintext))
            .sum();
    }

    pub(super) fn count_output_delta(&mut self, text: &str) {
        if !text.is_empty() {
            self.mark_output_started();
            self.live_output_tokens = self.output_token_estimate.observe(text);
        }
    }

    /// Start a fresh argument-throughput window, because the receiving hint is about to
    /// name another tool call. The rate text describes whichever call the hint shows.
    pub(super) fn reset_tool_args_metrics(&mut self) {
        self.tool_args_started_at = None;
        self.live_tool_arg_tokens = 0;
        self.tool_arg_token_estimate = StreamTokenEstimate::default();
    }

    /// Record one received tool-call argument delta: the first one stamps the window start,
    /// every one adds to the estimate the receiving hint's `~N tok @ R tok/s` text is built from.
    pub(super) fn count_tool_arg_delta(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.mark_output_started();
        if self.tool_args_started_at.is_none() {
            self.tool_args_started_at = Some(Instant::now());
        }
        self.live_tool_arg_tokens = self.tool_arg_token_estimate.observe(text);
    }
}

#[derive(Default)]
pub(super) struct HiddenMetaParseState {
    pub(super) hidden_open: bool,
    pub(super) open_marker_probe: String,
    pub(super) open_marker_thinking: bool,
    pub(super) hidden_end_match: usize,
    pub(super) bare_checkpoint_open: bool,
    pub(super) bare_checkpoint_body: String,
    pub(super) bare_checkpoint_close_match: usize,
    /// The buffered bare-checkpoint body passed its byte limit; the stream
    /// stops after this frame and the body is discarded instead of restored.
    pub(super) bare_checkpoint_overflowed: bool,
    pub(super) content_markdown: super::extract::HiddenMetaMarkdownState,
    pub(super) thinking_markdown: super::extract::HiddenMetaMarkdownState,
}

pub(super) enum StreamChunkStep {
    Continue {
        meaningful_progress: bool,
        /// Progress beyond hidden reasoning (visible content, finish/control markers,
        /// tool activity). The watchdog refreshes it unconditionally; reasoning-only
        /// progress is gated on `MIN_REASONING_ACTIVITY_TOKENS_PER_SEC`.
        non_reasoning_progress: bool,
    },
    Stop,
    Return(StreamResult),
}

/// Estimated millitokens (1/1000 token) of one text fragment, matching the
/// character classes of `StreamTokenEstimate` without its per-chunk rounding step
/// (ASCII ~4 chars/token, non-ASCII ~1 token/char).
fn reasoning_text_milli_tokens(text: &str) -> u64 {
    text.chars()
        .map(|ch| if ch.is_ascii() { 250 } else { 1000 })
        .sum()
}

/// Observed encrypted reasoning items run about 17 base64 chars per reported
/// reasoning token (80 KB of payload ~ 4.7k reasoning tokens). 16 gives a simple
/// integer estimate of the tokens hidden in an encrypted item, whose plaintext
/// length is not observable on this wire.
const ENCRYPTED_REASONING_CHARS_PER_TOKEN: usize = 16;

/// Estimated millitokens of one captured reasoning output item: its encrypted
/// payload size plus, unless the stream already counted reasoning text deltas,
/// any plaintext `content` / `summary` text the item carries.
fn reasoning_item_milli_tokens(item: &serde_json::Value, count_plaintext: bool) -> u64 {
    let mut milli = 0u64;
    if let Some(encrypted) = item
        .get("encrypted_content")
        .and_then(serde_json::Value::as_str)
    {
        milli = milli.saturating_add(
            (encrypted.len() as u64).saturating_mul(1000)
                / ENCRYPTED_REASONING_CHARS_PER_TOKEN as u64,
        );
    }
    if count_plaintext {
        for field in ["content", "summary"] {
            for part in item
                .get(field)
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(text) = part.get("text").and_then(serde_json::Value::as_str) {
                    milli = milli.saturating_add(reasoning_text_milli_tokens(text));
                }
            }
        }
    }
    milli
}

#[derive(Default)]
pub(super) struct ToolCallBuilder {
    pub(super) id: String,
    pub(super) tool_type: String,
    pub(super) function_name: String,
    pub(super) arguments: String,
    pub(super) printed_arguments_len: usize,
}

impl ToolCallBuilder {
    pub(super) fn build(self) -> ToolCall {
        ToolCall {
            id: self.id,
            // Some providers do not return the type field in stream deltas; default to "function"
            // to satisfy the OpenAI protocol and avoid a 400 error from sending "type":"".
            tool_type: if self.tool_type.is_empty() {
                "function".to_string()
            } else {
                self.tool_type
            },
            function: FunctionCall {
                name: self.function_name,
                arguments: self.arguments,
            },
        }
    }
}

pub(super) struct InternalToolCall {
    pub(super) function_name: String,
    pub(super) arguments: String,
}

#[cfg(test)]
mod tests {
    use super::{
        AUDIT_REPORT_HIDDEN_NOTICE, HiddenRegionTerminalFilter, response_server_text_mismatch,
    };
    use crate::ai::request::{DIGEST_BEGIN, DIGEST_END};
    use crate::ai::types::{AUDIT_REPORT_CLOSE, AUDIT_REPORT_OPEN};

    #[test]
    fn digest_filter_strips_region_across_chunk_boundaries() {
        let mut f = HiddenRegionTerminalFilter::strip(DIGEST_BEGIN, DIGEST_END);
        let mut out = String::new();
        // Ordinary narration passes through immediately.
        out.push_str(&f.push("我先看一下界面。"));
        // BEGIN sentinel split across two chunks
        out.push_str(&f.push(&DIGEST_BEGIN[..10]));
        out.push_str(&f.push(&DIGEST_BEGIN[10..]));
        // digest range content is swallowed
        out.push_str(&f.push("界面上有一个搜索框，右下角是按钮"));
        // END sentinel split apart
        out.push_str(&f.push(&DIGEST_END[..8]));
        out.push_str(&f.push(&DIGEST_END[8..]));
        // subsequent narration passes through again
        out.push_str(&f.push("接下来我操作一下。"));
        out.push_str(&f.flush());
        assert_eq!(out, "我先看一下界面。接下来我操作一下。");
    }

    #[test]
    fn digest_filter_flush_recovers_unclosed_region() {
        let mut f = HiddenRegionTerminalFilter::strip(DIGEST_BEGIN, DIGEST_END);
        let mut out = String::new();
        out.push_str(&f.push("叙述开始"));
        out.push_str(&f.push(DIGEST_BEGIN));
        let body = "被截断的摘要正文很长，必须保持原始顺序，不能把尾部移到开头。";
        out.push_str(&f.push(body));
        // Stream ended while still unclosed: flush the staged content back out to avoid silently losing narration
        out.push_str(&f.flush());
        assert_eq!(out, format!("叙述开始{body}"));
        assert_eq!(f.flush(), "");
    }

    #[test]
    fn digest_filter_multiple_regions_and_adjacent_text() {
        let mut f = HiddenRegionTerminalFilter::strip(DIGEST_BEGIN, DIGEST_END);
        let text = format!("a{DIGEST_BEGIN}1{DIGEST_END}b{DIGEST_BEGIN}2{DIGEST_END}c");
        let mut out = f.push(&text);
        out.push_str(&f.flush());
        assert_eq!(out, "abc");
    }

    #[test]
    fn digest_filter_keeps_partial_sentinel_tail_until_flush() {
        let mut f = HiddenRegionTerminalFilter::strip(DIGEST_BEGIN, DIGEST_END);
        // Stream ends inside ordinary text: a tail that may be part of a sentinel prefix is emitted at flush
        assert_eq!(f.push("结尾写着 <<<IMAGE_"), "结尾写着 ");
        assert_eq!(f.flush(), "<<<IMAGE_");
    }

    #[test]
    fn audit_filter_replaces_envelope_with_notice_across_chunks() {
        let mut f = HiddenRegionTerminalFilter::replace(
            AUDIT_REPORT_OPEN,
            AUDIT_REPORT_CLOSE,
            AUDIT_REPORT_HIDDEN_NOTICE,
        );
        let mut out = String::new();
        out.push_str(&f.push("审计完成。"));
        // BEGIN and END sentinels each split across two chunks
        out.push_str(&f.push(&AUDIT_REPORT_OPEN[..5]));
        out.push_str(&f.push(&AUDIT_REPORT_OPEN[5..]));
        out.push_str(&f.push("{\"findings\":[{\"severity\":\"high\"}]}"));
        out.push_str(&f.push(&AUDIT_REPORT_CLOSE[..7]));
        out.push_str(&f.push(&AUDIT_REPORT_CLOSE[7..]));
        out.push_str(&f.push("以上。"));
        out.push_str(&f.flush());
        assert_eq!(out, format!("审计完成。{AUDIT_REPORT_HIDDEN_NOTICE}以上。"));
    }

    #[test]
    fn audit_filter_never_dumps_an_unclosed_payload() {
        let mut f = HiddenRegionTerminalFilter::replace(
            AUDIT_REPORT_OPEN,
            AUDIT_REPORT_CLOSE,
            AUDIT_REPORT_HIDDEN_NOTICE,
        );
        assert_eq!(f.push("前文"), "前文");
        assert_eq!(f.push(AUDIT_REPORT_OPEN), "");
        assert_eq!(f.push("{\"findings\":["), "");
        assert_eq!(f.flush(), AUDIT_REPORT_HIDDEN_NOTICE);
    }

    #[test]
    fn terminal_projection_hides_the_audit_envelope_end_to_end() {
        let mut render = super::StreamRenderState::new();
        let mut out = String::new();
        out.push_str(
            &render.push_terminal_text("结论。\n<audit_report>{\"a\":1}</audit_report>\n完。"),
        );
        out.push_str(&render.flush_terminal_text());
        assert!(!out.contains("<audit_report>"), "{out}");
        assert!(!out.contains("\"a\":1"), "{out}");
        assert!(out.starts_with("结论。"), "{out}");
        assert!(out.trim_end().ends_with("完。"), "{out}");
    }

    #[test]
    fn server_text_mismatch_only_fires_on_lost_tail() {
        // No server copy (chat wires, incomplete terminals): nothing to compare.
        assert!(!response_server_text_mismatch("hello", ""));
        // Identical after normalization: healthy stream.
        assert!(!response_server_text_mismatch("hello world", "hello world"));
        // Strict prefix with a substantive missing tail: transport lost events.
        assert!(response_server_text_mismatch("hello", "hello world"));
        // Whitespace-only tail: formatting noise, never a retry.
        assert!(!response_server_text_mismatch("hello", "hello   "));
        // Divergent text (not a prefix): rephrasing/reordering is not
        // machine-decidable, so it must not trigger a retry.
        assert!(!response_server_text_mismatch("hello world", "hello there"));
        assert!(!response_server_text_mismatch(
            "longer client text",
            "short"
        ));
        // Empty client body carries no comparison signal.
        assert!(!response_server_text_mismatch("", "hello world"));
        assert!(!response_server_text_mismatch("   ", "hello world"));
        // Hidden regions are absent from the client body but present in the server
        // snapshot; both sides share the same projection before prefix comparison.
        let checkpoint = "<context_checkpoint>\nsummary: Saved\nbody\n</context_checkpoint>";
        assert!(!response_server_text_mismatch(
            "answer",
            &format!("answer{checkpoint}")
        ));
        assert!(response_server_text_mismatch(
            "answer",
            &format!("answer{checkpoint} lost tail")
        ));
        assert!(!response_server_text_mismatch(
            "answer",
            "answer<meta:self_note>private</meta:self_note>"
        ));
        assert!(!response_server_text_mismatch(
            "answer",
            "answer<meta:self_note>unclosed private"
        ));
        // An unclosed bare checkpoint restores its body on both sides, so a
        // substantive missing tail is still detected.
        assert!(response_server_text_mismatch(
            "answer",
            "answer<context_checkpoint>\nsummary: partial\nlost tail"
        ));
        // Tags inside Markdown code are literal text on both sides; losing the
        // code tail must still be reported instead of normalized away.
        let indented_checkpoint =
            "    <context_checkpoint>\n    summary: literal\n    </context_checkpoint>";
        assert!(response_server_text_mismatch(
            "answer",
            &format!("answer\n{indented_checkpoint}")
        ));
        // A literal `<meta:self_note>` mention inside a complete checkpoint summary
        // is checkpoint body text, not a hidden-region opener.
        let checkpoint_with_literal_meta = "<context_checkpoint>\nsummary: mentions <meta:self_note> marker\nbody\n</context_checkpoint>";
        assert!(!response_server_text_mismatch(
            "answer",
            &format!("answer{checkpoint_with_literal_meta}")
        ));
        assert!(response_server_text_mismatch(
            "answer",
            &format!("answer{checkpoint_with_literal_meta}lost tail")
        ));
        // An unclosed bare checkpoint is restored verbatim by the live stream;
        // the already-restored client body must not be reparsed as hidden markup.
        let unclosed_restored =
            "answer\nsummary: mentions <meta:self_note> literal\nbody";
        assert!(!response_server_text_mismatch(
            unclosed_restored,
            "answer<context_checkpoint>\nsummary: mentions <meta:self_note> literal\nbody"
        ));
    }
}
