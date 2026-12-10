//! HTTP transport layer: request sending, retries, timeouts, authentication.
//!
//! Coordinates normalized request projections, prompt budgets, HTTP sends,
//! retries, and provider authentication.

use std::time::{Duration, Instant};

use bytes::Bytes;
use reqwest::Response;
use rust_tools::commonw;
use serde_json::Value;

use super::super::{
    history::{Message, SessionStore, generate_session_summary},
    models,
    provider::{ProviderAdapter, ThinkingOffCapability, adapter_for},
    types::App,
};
use crate::ai::theme::{self, RESET};
use crate::ai::types::{ReasoningItemMap, ToolDefinition};

use super::aux::charge_llm_usage_to_kernel;
use super::builder::{
    PromptCounts, RequestModelInputs, build_request_body_from_parts_with_replay_owners,
    clamp_with_estimated_prompt, measure_request_prompt, measure_request_prompt_from_definitions,
    resolve_wire_enable_search,
};
use super::current_budget::CurrentRequestBudget;
use super::error::{
    REQUEST_MAX_ATTEMPTS, RequestError, RequestErrorKind, RequestRetryPolicy,
    STREAM_RESPONSE_HEADER_TIMEOUT_SECS, api_key_for_request_model, apply_request_auth,
    clear_stale_request_interrupt_before_request, config_forces_thinking,
    endpoint_for_request_model, is_cross_resource_replay_rejection, is_deterministic_status_error,
    is_retryable_reqwest_error, is_retryable_status_with_body, is_retryable_transport_error,
    parse_retry_after, request_retry_policy_for_current_context, retry_delay, retry_delay_429,
    should_retry_status, should_rotate_key, sleep_with_cancel,
};
use super::normalize::{
    agent_tools_for_request, fold_resolved_tool_failures, normalize_messages_for_model,
    normalize_messages_for_model_with_receipts, request_tool_names_for_model,
    strip_unavailable_tool_hints_from_messages,
};
use super::prompt_feedback::PromptTokenFeedback;
use super::reasoning::{
    SplicedReplayKeys, apply_thinking_force_off_effort, commit_dropped_replay_tiers,
    drop_next_rejected_replay_tier, model_effort_graded, model_thinking_off_capability,
    normalize_reasoning_content_replay_for_model, prompt_cache_enabled_for_model,
    reasoning_replay_owners_for_messages, reconstruct_encrypted_reasoning_items_for_model_recorded,
    resolve_reasoning_effort, resolve_reasoning_wire_controls,
};
use super::thinking::resolve_thinking;
use super::token_budget;
use super::types::{RequestBody, StreamChunk, StreamUsage};

/// Concurrent requests (foreground turn + subagents) retry independently, and their `attempt N/M` counters
/// interleave with no way to tell them apart. An aios scheduler pid is used as a scope tag binding each retry log to
/// its process; without a pid (no TASK_PID scope) it returns an empty string and the log degrades to plain text.
fn retry_scope_tag() -> String {
    match aios_kernel::kernel::current_task_pid() {
        Some(pid) => format!("[pid {pid}] "),
        None => String::new(),
    }
}

/// Max characters of the error-response body shown in status-retry warnings.
const RETRY_BODY_SNIPPET_CHARS: usize = 200;

/// Collapses an error-response body into a single-line snippet for status
/// retry warnings: whitespace runs become single spaces so the diagnostic
/// stays on one terminal line, then hard-truncates to `max_chars` with an
/// ellipsis. Including the body helps distinguish transient gateway failures
/// from deterministic rejections in terminal diagnostics.
fn retry_body_snippet(body: &str, max_chars: usize) -> String {
    let collapsed = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    format!("{}…", collapsed.chars().take(max_chars).collect::<String>())
}

/// Whether a failed status response is retried inside the current key's ladder.
///
/// `deterministic_rejection` (from `is_deterministic_status_error`) suppresses
/// the ladder even when the status otherwise looks transient to
/// `is_retryable_status_with_body`: a deterministic 400 relayed with "upstream"
/// wording can never succeed by resending the byte-identical payload, so
/// retrying would burn all `max_attempts` (~2.5 min at 12 attempts) before the
/// driver's reactive compaction or final error handling runs.
///
/// `body` is the raw response body: the status-text prefix that
/// `RequestError::status` adds carries no retry marker, so classifying the body
/// directly is equivalent to classifying the built message and lets the caller
/// keep ownership of the body until the error is actually constructed.
fn should_retry_status_in_ladder(
    status: reqwest::StatusCode,
    body: &str,
    deterministic_rejection: bool,
    attempt: usize,
    max_attempts: usize,
) -> bool {
    !deterministic_rejection
        && is_retryable_status_with_body(status, body)
        && attempt < max_attempts
}

async fn wait_for_app_request_interrupt(app: &App) {
    crate::ai::driver::signal::wait_for_interrupt_sources(
        None,
        None,
        Some(app.cancel_stream.as_ref()),
    )
    .await
}

pub(super) async fn response_text_with_cancel(
    app: &App,
    response: Response,
    cancel_reason: &'static str,
) -> Result<String, RequestError> {
    tokio::select! {
        body = response.text() => Ok(body.unwrap_or_default()),
        _ = wait_for_app_request_interrupt(app) => Err(RequestError::cancelled(cancel_reason)),
    }
}

async fn response_json_with_cancel(
    app: &App,
    response: Response,
    cancel_reason: &'static str,
) -> Result<Value, RequestError> {
    tokio::select! {
        body = response.json::<Value>() => body.map_err(RequestError::network),
        _ = wait_for_app_request_interrupt(app) => Err(RequestError::cancelled(cancel_reason)),
    }
}

fn maybe_emit_responses_reasoning_replay_diagnostic(
    model: &str,
    endpoint: &str,
    messages: &[Message],
    reasoning_items: &ReasoningItemMap,
) {
    if !models::reasoning_encrypted_replay_enabled(model)
        || models::request_protocol_dialect(model, endpoint)
            != crate::ai::request_protocol::RequestProtocolDialect::Responses
    {
        return;
    }
    // Count only the current turn's tool groups; historical replay markers may
    // already have been reconstructed into reasoning_items.
    // Synthetic user messages (evidence handoff, image followup) do not form a turn boundary.
    let current_turn_start = crate::ai::history::last_real_user_index(messages).unwrap_or(0);
    let stats = super::protocol::responses_reasoning_replay_stats(
        &messages[current_turn_start..],
        Some(reasoning_items),
    );
    if stats.tool_call_groups == 0 || stats.missing_groups == 0 {
        return;
    }
    // A missing group is a tool round whose reasoning the model will not see
    // again: either the provider sent none, or the replay state was dropped
    // (endpoint/model mismatch, disabled replay). Report it so a degraded
    // multi-turn exchange is observable instead of silent.
    super::emit_request_diagnostic(format_args!(
        "[Info] reasoning replay: {} of {} tool-call groups in this turn have no replayed reasoning (model `{}`)",
        stats.missing_groups, stats.tool_call_groups, model
    ));
}

/// Hedged send with TPM preflight.
///
/// The budget must be counted per actual physical send, not per logical request: when no hedged backup
/// fires, only one slot is taken; when the tail triggers a backup, every additional request re-reserves before sending.
/// This avoids 429s while preventing the one-shot `hedged_max_sends` reservation from throttling normal throughput by 3x.
async fn send_with_budgeted_hedged_backup(
    app: &App,
    model: &str,
    endpoint: &str,
    request_model_label: &str,
    api_key: &str,
    estimated_prompt_tokens: usize,
    build_request: impl Fn() -> reqwest::RequestBuilder,
    backup_after_secs: u64,
    max_sends: usize,
) -> Result<Response, RequestError> {
    use futures_util::stream::{FuturesUnordered, StreamExt};

    let max_sends = max_sends.max(1);
    let hedge = Duration::from_secs(backup_after_secs);
    let mut in_flight = FuturesUnordered::new();

    // Track the most recent retryable HTTP response / network failure: a single failure must not short-circuit other in-flight requests;
    // return only when a non-retryable response arrives or all requests have finished.
    let mut last_retryable_response: Option<Response> = None;
    let mut last_err: Option<RequestError> = None;
    for round in 1..=max_sends {
        token_budget::wait_for_request_budget(
            app,
            model,
            endpoint,
            request_model_label,
            api_key,
            estimated_prompt_tokens,
            1,
        )
        .await?;
        in_flight.push(build_request().send());
        if round == max_sends {
            break;
        }
        tokio::select! {
            result = in_flight.next() => {
                match result.expect("in_flight 非空") {
                    Ok(resp) if should_retry_status(resp.status()) => {
                        last_retryable_response = Some(resp);
                    }
                    Ok(resp) => return Ok(resp),
                    Err(e) => last_err = Some(RequestError::network(e)),
                }
            }
            _ = tokio::time::sleep(hedge) => {
                super::emit_request_diagnostic(format_args!(
                    "[Info] 第 {round} 次请求 {}s 内未返回响应头，发起 hedged backup request",
                    backup_after_secs
                ));
            }
            _ = crate::ai::driver::signal::wait_for_interrupt_sources(
                None,
                None,
                Some(app.cancel_stream.as_ref()),
            ) => {
                return Err(RequestError::cancelled(
                    "request canceled by user while waiting for response headers",
                ));
            }
        }
    }

    // All hedged requests are dispatched; keep waiting on in-flight ones. Retryable HTTP statuses (429/5xx etc.)
    // and network errors are kept only as candidate failures, so they cannot outrun requests that may still succeed.
    while !in_flight.is_empty() {
        let result = tokio::select! {
            result = in_flight.next() => {
                let Some(result) = result else {
                    break;
                };
                result
            }
            _ = crate::ai::driver::signal::wait_for_interrupt_sources(
                None,
                None,
                Some(app.cancel_stream.as_ref()),
            ) => {
                return Err(RequestError::cancelled(
                    "request canceled by user while waiting for response headers",
                ));
            }
        };
        match result {
            Ok(resp) if should_retry_status(resp.status()) => {
                last_retryable_response = Some(resp);
            }
            Ok(resp) => return Ok(resp),
            Err(e) => last_err = Some(RequestError::network(e)),
        }
    }
    if let Some(resp) = last_retryable_response {
        return Ok(resp);
    }
    Err(last_err.unwrap_or_else(|| RequestError {
        kind: RequestErrorKind::Network,
        message: "hedged request set unexpectedly empty".to_string(),
        retry_after: None,
    }))
}

/// Try a single API key for `do_request_messages`, with retry logic for
/// header timeout, network errors, and retryable server statuses (5xx / 400+upstream).
///
/// 429 (quota/rate limit) is **not** retried with backoff inside this function: it returns directly with the (clamped) `retry_after`,
/// letting the upper `do_request_messages` rotate other keys first before deciding whether to back off and retry.
/// Returns `Ok` on success or `Err` after exhausting per-key retries.
async fn request_messages_with_key(
    app: &mut App,
    model: &str,
    api_key: &str,
    request_body: &mut RequestBody<'_>,
    retry_policy: &RequestRetryPolicy,
    endpoint: &str,
    estimated_prompt_tokens: usize,
) -> Result<Response, RequestError> {
    let http_body = super::protocol::build_http_body_for_request(model, endpoint, request_body);
    // Serialized once into a shared, reference-counted buffer: every retry and
    // hedged send below clones a handle instead of copying the whole body.
    let http_body = Bytes::from(http_body);
    super::outcome_log::append_request_record(
        &app.session_id,
        model,
        endpoint,
        app.cli.thinking_disabled_override,
        app.cli
            .reasoning_effort_override
            .map(|override_value| override_value.map(|level| level.as_str())),
        request_body,
    );
    for attempt in 1..=retry_policy.max_attempts {
        let client = app.client.clone();
        let build_request = || {
            apply_request_auth(client.post(endpoint), endpoint, api_key, &app.session_id)
                .header("Content-Type", "application/json")
                .body(http_body.clone())
        };
        let response = match tokio::time::timeout(
            Duration::from_secs(retry_policy.header_timeout_secs),
            send_with_budgeted_hedged_backup(
                app,
                model,
                endpoint,
                &request_body.model,
                api_key,
                estimated_prompt_tokens,
                build_request,
                retry_policy.hedged_backup_after_secs(),
                retry_policy.hedged_max_sends(),
            ),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => {
                let err = RequestError::response_header_timeout(retry_policy.header_timeout_secs);
                if attempt < retry_policy.max_attempts {
                    let delay = retry_delay(attempt);
                    super::emit_request_diagnostic(format_args!(
                        "[Warning] {}{} - sleep {} 秒后重试 (attempt {}/{})",
                        retry_scope_tag(),
                        err,
                        delay.as_secs_f32(),
                        attempt,
                        retry_policy.max_attempts
                    ));
                    // Cancellation is observed while waiting, so Ctrl+C still
                    // ends the turn instead of waiting out the retry budget.
                    if sleep_with_cancel(app, delay).await {
                        return Err(RequestError::cancelled(
                            "request canceled by user during retry wait",
                        ));
                    }
                    continue;
                }
                return Err(err);
            }
        };

        match response {
            Ok(response) => {
                if response.status().is_success() {
                    return Ok(response);
                }
                let status = response.status();
                let status_code = status.as_u16();
                let retry_after_delay = if status_code == 429 {
                    parse_retry_after(response.headers())
                } else {
                    None
                };
                let body = response_text_with_cancel(
                    app,
                    response,
                    "request canceled by user while reading error response body",
                )
                .await?;
                // Classify the body before it is moved into the error:
                // deterministic 400s skip the retry ladder below (an
                // over-window payload or a validation rejection can never
                // succeed by resending the identical request).
                let deterministic_400 = is_deterministic_status_error(status, &body);

                // 429 (quota/rate limit) is not backed off within a single key: return immediately with the clamped retry_after,
                // let the upper layer rotate other keys first, and only then decide on backoff retry once keys are exhausted.
                if status_code == 429 {
                    super::outcome_log::append_request_error(
                        &app.session_id,
                        model,
                        endpoint,
                        status.as_u16(),
                        &body,
                    );
                    let mut err = RequestError::status(status, body);
                    err.retry_after = retry_after_delay;
                    return Err(err);
                }

                if should_retry_status_in_ladder(
                    status,
                    &body,
                    deterministic_400,
                    attempt,
                    retry_policy.max_attempts,
                ) {
                    let delay = retry_delay(attempt);
                    // Built only when a warning is actually emitted, so 429 and
                    // non-retryable statuses never pay for the snippet.
                    let snippet = retry_body_snippet(&body, RETRY_BODY_SNIPPET_CHARS);
                    let body_note = if snippet.is_empty() {
                        String::new()
                    } else {
                        format!(": {snippet}")
                    };
                    super::emit_request_diagnostic(format_args!(
                        "[Warning] {}{}{} - sleep {} 秒后重试 (attempt {}/{})",
                        retry_scope_tag(),
                        status,
                        body_note,
                        delay.as_secs_f32(),
                        attempt,
                        retry_policy.max_attempts
                    ));
                    if sleep_with_cancel(app, delay).await {
                        return Err(RequestError::cancelled(
                            "request canceled by user during retry wait",
                        ));
                    }
                    continue;
                }
                super::outcome_log::append_request_error(
                    &app.session_id,
                    model,
                    endpoint,
                    status.as_u16(),
                    &body,
                );
                return Err(RequestError::status(status, body));
            }
            Err(err) => {
                let retryable = is_retryable_transport_error(&err);
                if retryable && attempt < retry_policy.max_attempts {
                    let delay = retry_delay(attempt);
                    super::emit_request_diagnostic(format_args!(
                        "[Warning] {}传输错误 - sleep {} 秒后重试 (attempt {}/{})",
                        retry_scope_tag(),
                        delay.as_secs_f32(),
                        attempt,
                        retry_policy.max_attempts
                    ));
                    if sleep_with_cancel(app, delay).await {
                        return Err(RequestError::cancelled(
                            "request canceled by user during retry wait",
                        ));
                    }
                    continue;
                }
                return Err(err);
            }
        }
    }
    unreachable!("retry loop always returns or breaks")
}

#[commonw::debug_measure_time("do_request_message")]
pub(crate) async fn do_request_messages(
    app: &mut App,
    model: &str,
    messages: &[Message],
    stream: bool,
    prepared: Option<&PreparedProjection>,
) -> Result<Response, RequestError> {
    do_request_messages_with_tool_mode(app, model, messages, stream, true, prepared).await
}

/// Send a request that exposes no tools.
///
/// Used for the wrap-up round after the tool loop or iteration cap. The `tools` field must be removed at the wire request layer here,
/// rather than relying only on the prompt to ask the model to stop calling tools.
pub(crate) async fn do_request_messages_without_tools(
    app: &mut App,
    model: &str,
    messages: &[Message],
    stream: bool,
    prepared: Option<&PreparedProjection>,
) -> Result<Response, RequestError> {
    do_request_messages_with_tool_mode(app, model, messages, stream, false, prepared).await
}

/// Preview the same normalized input and output reservation used by transport.
/// This borrows feedback without consuming it, never sends a request, and leaves
/// canonical messages untouched. Thinking resolution is local: nonempty user
/// text is decided by the heuristic and the empty-question gate skips its LLM.
/// Call again after changing messages, model, tools, or output/effort overrides.
pub(crate) async fn preview_request_budget(
    app: &App,
    model: &str,
    messages: &[Message],
    stream: bool,
    tools_enabled: bool,
) -> CurrentRequestBudget {
    // Receipt locators are wire-only navigation. Neither their text nor the
    // handoff they can create belongs in the compaction or summary gate input.
    let core = prepare_projection_core(app, model, messages, tools_enabled, None).await;
    preview_budget_from_core(app, model, stream, tools_enabled, &core)
}

/// Preview that also returns its receipt-free projection, so the send that
/// follows can reuse it instead of preparing the same projection again.
pub(crate) async fn preview_request_budget_with_projection(
    app: &App,
    model: &str,
    messages: &[Message],
    stream: bool,
    tools_enabled: bool,
) -> (CurrentRequestBudget, PreparedProjection) {
    let core = prepare_projection_core(app, model, messages, tools_enabled, None).await;
    let prepared = PreparedProjection::new(core, model, messages, tools_enabled);
    let budget = preview_budget_from_core(app, model, stream, tools_enabled, &prepared.core);
    (budget, prepared)
}

/// Budget of one prepared receipt-free projection.
fn preview_budget_from_core(
    app: &App,
    model: &str,
    stream: bool,
    tools_enabled: bool,
    core: &ProjectionCore,
) -> CurrentRequestBudget {
    // Preview estimates skip the tool-schema `Value`: the send path still builds
    // it once for the wire body, but budgets only need its token estimate and
    // settings fingerprint, both derived directly from the definitions
    // (parity-tested in builder/prompt_feedback).
    // `Some` exactly when the send path would carry tools (non-empty and
    // model-enabled, as in `agent_tools_for_request`), so effort-conflict
    // handling and fingerprints agree between preview and send.
    let tools_defs: Option<&[ToolDefinition]> = if tools_enabled {
        app.agent_context
            .as_ref()
            .filter(|ctx| !ctx.tools.is_empty() && models::tools_enabled(model))
            .map(|ctx| ctx.tools.as_slice())
    } else {
        None
    };
    let reasoning_effort = if core.reasoning_effort.is_some()
        && tools_defs.is_some()
        && models::reasoning_effort_conflicts_with_tools(model)
    {
        None
    } else {
        core.reasoning_effort
    };
    let reasoning_effort = apply_thinking_force_off_effort(
        app.cli.thinking_disabled_override,
        models::model_adapter(model),
        model,
        &core.endpoint,
        reasoning_effort,
    );
    // `build_request_body` resolves thinking/search wire controls against the
    // registry endpoint (`endpoint_for_model(model, "")`), while calibration
    // identity uses the request endpoint: mirror each call site exactly.
    let wire_endpoint = models::endpoint_for_model(model, "");
    let (thinking, wire_effort, reasoning) = resolve_reasoning_wire_controls(
        model,
        &wire_endpoint,
        core.enable_thinking,
        reasoning_effort,
    );
    let enable_search = resolve_wire_enable_search(
        model,
        &wire_endpoint,
        models::search_enabled(model).then_some(true),
    );
    let tool_choice = tools_defs.map(|_| Value::String("auto".to_string()));
    let measure = |messages: &[Message]| {
        let counts = measure_request_prompt_from_definitions(
            messages,
            tools_defs,
            Some(&core.reasoning_items),
            Some(core.spliced_replay_keys.message_owners()),
        );
        let feedback = PromptTokenFeedback::capture_preview(
            &app.session_id,
            model,
            &core.endpoint,
            messages,
            &thinking,
            enable_search,
            tools_defs,
            tool_choice.as_ref(),
            wire_effort,
            reasoning.as_ref(),
            models::reasoning_encrypted_replay_enabled(model),
            stream,
            counts.lower_tokens(),
            counts.upper_tokens(),
            counts.message_counts(),
        );
        CurrentRequestBudget::measure(
            model,
            app.cli.max_tokens_override,
            &feedback,
            app.last_known_prompt_tokens
                .as_ref()
                .and_then(PromptTokenFeedback::compaction_feedback),
        )
    };
    measure(&core.messages)
}

/// Owns the send path's wire projection so measurement can borrow it without
/// borrowing App across the mutable transport path.
struct RequestProjection {
    messages: Vec<Message>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    enable_thinking: bool,
    reasoning_effort: Option<&'static str>,
    reasoning_items: ReasoningItemMap,
    /// Replay owners this projection splices into a Responses body, by tier.
    /// The send path consumes them tier by tier in the cross-resource repair;
    /// previews ignore them.
    spliced_replay_keys: SplicedReplayKeys,
    tool_errors: rustc_hash::FxHashMap<String, bool>,
    includes_receipt_locators: bool,
    endpoint: String,
}

/// Normalized wire projection shared by preview estimates and the send path,
/// minus the tool schema value (built only for sends). Preview budgets derive
/// their token estimate and settings fingerprint directly from the tool
/// definitions, skipping the per-request `to_value` deep clone.
#[derive(Clone, Debug)]
struct ProjectionCore {
    messages: Vec<Message>,
    enable_thinking: bool,
    reasoning_effort: Option<&'static str>,
    reasoning_items: ReasoningItemMap,
    spliced_replay_keys: SplicedReplayKeys,
    includes_receipt_locators: bool,
    endpoint: String,
}

/// Message normalization plus thinking/reasoning/endpoint resolution shared by
/// both projection paths. No `tools` value is built here: the send path adds
/// it for the wire body, the preview path reads the definitions directly.
async fn prepare_projection_core(
    app: &App,
    model: &str,
    messages: &[Message],
    tools_enabled: bool,
    receipt_locators: Option<String>,
) -> ProjectionCore {
    prepare_projection_core_with_thinking(
        app,
        model,
        messages,
        tools_enabled,
        receipt_locators,
        async |question_source: &[Message]| resolve_thinking(app, model, question_source).await,
    )
    .await
}

fn project_request_messages(
    app: &App,
    model: &str,
    messages: &[Message],
    tools_enabled: bool,
    receipt_locators: Option<String>,
) -> (Vec<Message>, bool) {
    let (mut normalized_messages, includes_receipt_locators) = if receipt_locators.is_some() {
        normalize_messages_for_model_with_receipts(model, messages, receipt_locators)
    } else {
        (normalize_messages_for_model(model, messages), false)
    };
    // Revision-cached: the outcomes table only changes when a tool result is
    // appended or history is rewritten (both bump `history_revision`), so
    // repeated previews within a tool round hit the in-process cache instead of
    // reopening SQLite and rescanning the table.
    if let Ok(outcomes) =
        crate::ai::history::read_tool_execution_outcomes_cached(&app.session_history_file)
    {
        fold_resolved_tool_failures(&mut normalized_messages, outcomes.as_slice());
    }
    let request_tool_names = tools_enabled
        .then(|| request_tool_names_for_model(app, model))
        .unwrap_or_default();
    strip_unavailable_tool_hints_from_messages(&mut normalized_messages, &request_tool_names);
    (normalized_messages, includes_receipt_locators)
}

async fn prepare_projection_core_with_thinking(
    app: &App,
    model: &str,
    messages: &[Message],
    tools_enabled: bool,
    receipt_locators: Option<String>,
    thinking_resolver: impl std::ops::AsyncFnOnce(&[Message]) -> bool,
) -> ProjectionCore {
    let (mut normalized_messages, includes_receipt_locators) =
        project_request_messages(app, model, messages, tools_enabled, receipt_locators);
    let thinking_start = Instant::now();
    // The raw source retains synthetic origins and internal-note roles;
    // normalization clears those markers and adds user-role context handoffs.
    let enable_thinking = thinking_resolver(messages).await;
    crate::ai::agent_hang_debug!(
        "pre-fix",
        "G",
        "request::do_request_messages:resolve_thinking:end",
        "[DEBUG] resolve thinking finished",
        {
            "enable_thinking": enable_thinking,
            "elapsed_ms": thinking_start.elapsed().as_secs_f64() * 1000.0,
        },
    );
    // Resolved before the rebuild below: the encoded replay marker is bound to
    // the backing resource that produced it, so decoding must compare against
    // the endpoint that will actually serve this request.
    let endpoint = endpoint_for_request_model(app, model);
    // Encrypted reasoning side-channel rebuild: must run before `normalize_reasoning_content_replay_for_model`,
    // because the latter strips the `reasoning_content` (our persisted encoded blob) for encrypted-replay models.
    // The in-memory side channel wins; persisted blobs fill historical gaps.
    // Capture message-position owners here as well, before clearing markers,
    // so serialization, counting and rejection repair retain the same keys.
    let mut spliced_replay_keys = SplicedReplayKeys::default();
    let turn_reasoning_items = reconstruct_encrypted_reasoning_items_for_model_recorded(
        model,
        &endpoint,
        &app.session_id,
        &app.session_history_file,
        &normalized_messages,
        &app.turn_reasoning_items,
        &mut spliced_replay_keys,
    );
    // Normalize replay for every request by dialect and model capability.
    // Echo dialects retain provider text and required field shapes; exact replay
    // is limited to same-model tool rounds. Other models strip hidden reasoning.
    normalize_reasoning_content_replay_for_model(model, &mut normalized_messages);
    let reasoning_effort = resolve_reasoning_effort(app, model).map(|e| e.as_str());
    ProjectionCore {
        messages: normalized_messages,
        enable_thinking,
        reasoning_effort,
        reasoning_items: turn_reasoning_items,
        spliced_replay_keys,
        includes_receipt_locators,
        endpoint,
    }
}

async fn prepare_request_projection(
    app: &App,
    model: &str,
    messages: &[Message],
    tools_enabled: bool,
) -> RequestProjection {
    let receipt_locators = crate::ai::tools::decision_receipts::projection();
    let core = prepare_projection_core(app, model, messages, tools_enabled, receipt_locators).await;
    request_projection_from_core(core, app, model, tools_enabled)
}

/// Send-path projection from a prepared core: adds the tool schema value and
/// resolves the wire effort against it.
fn request_projection_from_core(
    core: ProjectionCore,
    app: &App,
    model: &str,
    tools_enabled: bool,
) -> RequestProjection {
    let (tools_value, tool_choice) = if tools_enabled {
        agent_tools_for_request(app, model)
    } else {
        (None, None)
    };
    // Some gateways (e.g. bytedance modelhub) reject /v1/chat/completions requests that carry
    // `tools` + `reasoning_effort` together (returning 400). When the model declares
    // `reasoning_effort_conflicts_with_tools` and this turn's request carries tools,
    // reasoning_effort is omitted automatically to avoid the 400; requests without tools keep it to preserve thinking.
    let reasoning_effort = if core.reasoning_effort.is_some()
        && tools_value.is_some()
        && models::reasoning_effort_conflicts_with_tools(model)
    {
        None
    } else {
        core.reasoning_effort
    };
    // Runtime force-off override (`thinking_disabled_override`, set by the reasoning-only
    // recovery; truncation never disables thinking). For EffortNone dialects (OpenAI family /
    // Responses) resolve_thinking=false emits nothing on the wire (NoThinkingDialect sends no
    // thinking field) and the ladder's Low effort keeps thinking on, making the override a
    // no-op; map it to `reasoning_effort: "none"`, the only value that actually disables
    // thinking there. Switch-based dialects keep their effort (their off-switch is already
    // driven by enable_thinking=false), as do Unsupported dialects (MiniMax, beam), whose
    // gateways reject "none".
    let reasoning_effort = apply_thinking_force_off_effort(
        app.cli.thinking_disabled_override,
        models::model_adapter(model),
        model,
        &core.endpoint,
        reasoning_effort,
    );
    RequestProjection {
        messages: core.messages,
        tools: tools_value,
        tool_choice,
        enable_thinking: core.enable_thinking,
        reasoning_effort,
        reasoning_items: core.reasoning_items,
        spliced_replay_keys: core.spliced_replay_keys,
        // Turn-scoped tool failure flags ride on the wire body only; previews
        // never read them, so only the send path pays for the copy.
        tool_errors: app.turn_tool_errors.clone(),
        includes_receipt_locators: core.includes_receipt_locators,
        endpoint: core.endpoint,
    }
}

/// Session-scoped `prompt_cache_key` for a main Responses request.
///
/// Besides prompt-cache sharding, the key carries the session's routing hint
/// for encrypted reasoning replay: replayed item ids belong to one backing
/// resource, so every request in the session must keep reaching that resource.
fn main_request_prompt_cache_key(model: &str, session_id: &str, endpoint: &str) -> Option<String> {
    let session_id = session_id.trim();
    if session_id.is_empty() {
        return None;
    }
    // Encrypted reasoning replay persists server-generated item ids scoped to
    // one backing resource; a gateway that spreads a session across resources
    // rejects them. OpenCode already receives `x-opencode-session`, its
    // gateway's affinity header, so `prompt_cache_key` stays off there.
    let needs_session_affinity = models::prompt_cache_key_enabled(model)
        || (models::reasoning_encrypted_replay_enabled(model)
            && !super::error::is_opencode_gateway_endpoint(endpoint));
    needs_session_affinity.then(|| session_id.to_string())
}

impl RequestProjection {
    fn measure<'a>(
        &'a mut self,
        app: &App,
        model: &'a str,
        stream: bool,
        previous: Option<&PromptTokenFeedback>,
    ) -> (RequestBody<'a>, PromptTokenFeedback, CurrentRequestBudget) {
        let mut body = build_request_body_from_parts_with_replay_owners(
            &RequestModelInputs::resolve(model),
            &self.messages,
            stream,
            self.enable_thinking,
            models::search_enabled(model).then_some(true),
            self.tools.take(),
            self.tool_choice.take(),
            self.reasoning_effort,
            app.cli.max_tokens_override,
            None,
            Some(&self.reasoning_items),
            Some(self.spliced_replay_keys.message_owners()),
        );
        // Turn-scoped tool failure flags ride on the main request body only;
        // auxiliary builders construct their own bodies without the side
        // channel (nothing failed in their tool-less flows).
        body.tool_errors = Some(&self.tool_errors);
        // Session-scoped cache and affinity routing rides on the main request
        // boundary only, like `tool_errors`: auxiliary calls (summaries, titles)
        // have their own prefixes and must not share or evict this session's
        // cache shard.
        body.prompt_cache_key =
            main_request_prompt_cache_key(model, &app.session_id, &self.endpoint);
        body.explicit_cache_breakpoints = prompt_cache_enabled_for_model(model);
        let mut feedback =
            PromptTokenFeedback::capture(&app.session_id, model, &self.endpoint, &body);
        feedback.set_receipt_locators(self.includes_receipt_locators);
        let budget =
            CurrentRequestBudget::measure(model, app.cli.max_tokens_override, &feedback, previous);
        // Auxiliary builders lack request-scoped usage. Only this shared main
        // request boundary calibrates the raw estimate, including tools once.
        // An adaptive output override may lower, never defeat, the context cap.
        body.max_tokens = models::max_output_tokens(model).map(|model_max| {
            let cap = clamp_with_estimated_prompt(model, budget.prompt_tokens, model_max);
            app.cli
                .max_tokens_override
                .map_or(cap, |value| cap.min(value))
        });
        (body, feedback, budget)
    }
}

fn receipt_free_compaction_inputs(
    app: &App,
    model: &str,
    messages: &[Message],
    tools_enabled: bool,
    wire: &RequestBody<'_>,
) -> (Vec<Message>, PromptCounts) {
    let (mut clean, _) = project_request_messages(app, model, messages, tools_enabled, None);
    // Use the same items and tools the accepted wire request carried, including
    // after replay repair. Rebuild only the position map for the bare messages;
    // no thinking resolution or model call is needed for this local projection.
    let owners = reasoning_replay_owners_for_messages(&clean);
    normalize_reasoning_content_replay_for_model(model, &mut clean);
    let counts = measure_request_prompt(
        &clean,
        wire.tools.as_ref(),
        wire.reasoning_items,
        Some(&owners),
    );
    (clean, counts)
}

/// Receipt-free projection prepared by a budget preview and offered to the
/// send that follows. The send consumes it only when the raw input is
/// unchanged and no decision receipts decorate the wire; see
/// [`send_projection_core`]. The fingerprint covers the raw messages in
/// order, so the position-keyed replay owners stay valid for the consumer.
#[derive(Debug)]
pub(crate) struct PreparedProjection {
    core: ProjectionCore,
    model: String,
    tools_enabled: bool,
    input_fingerprint: u64,
}

impl PreparedProjection {
    fn new(core: ProjectionCore, model: &str, messages: &[Message], tools_enabled: bool) -> Self {
        Self {
            core,
            model: model.to_string(),
            tools_enabled,
            input_fingerprint: prepared_input_fingerprint(messages),
        }
    }

    /// Whether this projection was prepared from exactly these raw inputs.
    fn reusable_for(&self, model: &str, messages: &[Message], tools_enabled: bool) -> bool {
        self.tools_enabled == tools_enabled
            && self.model == model
            && self.input_fingerprint == prepared_input_fingerprint(messages)
    }
}

/// Fingerprint of the raw messages a projection was prepared from. The tag
/// keeps it distinct from the usage-calibration fingerprints.
fn prepared_input_fingerprint(messages: &[Message]) -> u64 {
    use std::hash::{Hash, Hasher};
    const PREPARED_PROJECTION_TAG: u64 = 0x5052_4f4a_5052_4550;
    let mut hasher = rustc_hash::FxHasher::default();
    PREPARED_PROJECTION_TAG.hash(&mut hasher);
    messages.len().hash(&mut hasher);
    for message in messages {
        super::hash_message(message, &mut hasher);
    }
    hasher.finish()
}

/// Core for one send. A prepared projection is consumed only when it still
/// describes this exact request and the wire carries no decision receipts;
/// every other send prepares afresh, receipts included.
async fn send_projection_core(
    app: &App,
    model: &str,
    messages: &[Message],
    tools_enabled: bool,
    prepared: Option<&PreparedProjection>,
) -> ProjectionCore {
    let receipt_locators = crate::ai::tools::decision_receipts::projection();
    if receipt_locators.is_none()
        && let Some(prepared) = prepared
        && prepared.reusable_for(model, messages, tools_enabled)
    {
        return prepared.core.clone();
    }
    prepare_projection_core(app, model, messages, tools_enabled, receipt_locators).await
}

async fn do_request_messages_with_tool_mode(
    app: &mut App,
    model: &str,
    messages: &[Message],
    stream: bool,
    tools_enabled: bool,
    prepared: Option<&PreparedProjection>,
) -> Result<Response, RequestError> {
    clear_stale_request_interrupt_before_request(app);
    // Take feedback before any await: failed/cancelled requests must not leave
    // an older pending request available for an unrelated response to fill.
    let previous_prompt = app.last_known_prompt_tokens.take();
    let previous_cached = app.last_known_cached_prompt_tokens.take();
    // Explicit off decisions are not evidence that the model lacks thinking.
    if config_forces_thinking() && !models::enable_thinking(model) {
        super::emit_request_diagnostic(format_args!(
            "[Info] thinking 已请求，但当前模型 `{}` 不支持 thinking；本轮将继续以普通模式输出。",
            model
        ));
    }
    // Thinking, tools and endpoint are resolved once per request: the
    // cross-resource repair below only changes which replay items ride along,
    // so it must not re-run the thinking gate or rebuild the tool schema.
    let mut projection = request_projection_from_core(
        send_projection_core(app, model, messages, tools_enabled, prepared).await,
        app,
        model,
        tools_enabled,
    );
    let includes_receipt_locators = projection.includes_receipt_locators;
    let endpoint = projection.endpoint.clone();
    maybe_emit_responses_reasoning_replay_diagnostic(
        model,
        &endpoint,
        &projection.messages,
        &projection.reasoning_items,
    );
    let retry_policy = request_retry_policy_for_current_context();
    let primary_key = api_key_for_request_model(app, model);
    let adapter = adapter_for(models::model_adapter(model), &endpoint);
    let keys_to_try = adapter.collect_api_keys(&primary_key);
    let mut first_key_idx = 0;
    // Cross-resource replay repair: the rejection is deterministic for a fixed
    // payload, but dropping replayed items changes it. The provider does not
    // name the offending item, so each rejection drops one more replay tier
    // (persisted, then live) and resends the same projection. The tier count
    // allows at most two payload repairs; each send can also rotate keys or retry.
    // Dropped owners are recorded in the rejected-replay ledger only when a
    // resend without them is accepted, so a repair that never gets through
    // leaves innocent groups of the dropped tiers replayable.
    //
    // The persisted marker's endpoint identity already filters items whose
    // endpoint URL changed, but it hashes only the URL, so it cannot tell two
    // backing resources behind one gateway URL apart. That same-URL,
    // different-resource case is only caught here, by the provider's rejection.
    loop {
        let (mut request_body, mut prompt_feedback, budget) =
            projection.measure(app, model, stream, previous_prompt.as_ref());
        prompt_feedback.record_prefix_reuse(previous_prompt.as_ref());
        let (result, failed_key_idx) = send_with_key_rotation(
            app,
            model,
            &mut request_body,
            prompt_feedback,
            budget.prompt_tokens,
            previous_prompt.as_ref(),
            previous_cached,
            &retry_policy,
            &endpoint,
            adapter,
            &keys_to_try,
            first_key_idx,
        )
        .await;
        let err = match result {
            Ok(response) => {
                if includes_receipt_locators {
                    let (clean, counts) = receipt_free_compaction_inputs(
                        app,
                        model,
                        messages,
                        tools_enabled,
                        &request_body,
                    );
                    if let Some(feedback) = app.last_known_prompt_tokens.as_mut() {
                        feedback.prepare_clean_compaction_feedback(previous_prompt, &clean, counts);
                    }
                }
                commit_dropped_replay_tiers(
                    &app.session_id,
                    model,
                    &endpoint,
                    &app.session_history_file,
                    &projection.spliced_replay_keys,
                );
                return Ok(response);
            }
            Err(err) if is_cross_resource_replay_rejection(&err) => err,
            Err(err) => return Err(err),
        };
        // `measure` moved the tool schema into the body; reclaim it so the
        // retry can measure the same projection again.
        let tools = request_body.tools.take();
        let tool_choice = request_body.tool_choice.take();
        drop(request_body);
        projection.tools = tools;
        projection.tool_choice = tool_choice;
        let Some((tier, dropped)) = drop_next_rejected_replay_tier(
            &mut projection.reasoning_items,
            &mut projection.spliced_replay_keys,
        ) else {
            return Err(err);
        };
        // Keys before the one that answered already failed with a rotatable
        // error for this request, so the retry resumes from the answering key.
        first_key_idx = failed_key_idx;
        super::emit_request_diagnostic(format_args!(
            "[Info] {}replayed encrypted reasoning was created by a different Azure OpenAI resource; dropped {} {} group(s) and retrying",
            retry_scope_tag(),
            dropped,
            tier.label()
        ));
    }
}

/// Key rotation + 429 backoff for one measured wire body.
///
/// Each round tries every key in rotation order starting at `first_key_idx`;
/// only when every key failed with 429 (quota/rate limit) does the whole round
/// retry with backoff (up to max_attempts_429 rounds). Other rotatable errors
/// (401/403) return directly if they still fail after key rotation; retrying is
/// pointless. Returns the outcome with the index of the key that produced it,
/// so a payload repair can resume from that key.
#[allow(clippy::too_many_arguments)]
async fn send_with_key_rotation(
    app: &mut App,
    model: &str,
    request_body: &mut RequestBody<'_>,
    mut prompt_feedback: PromptTokenFeedback,
    context_prompt_tokens: usize,
    previous_prompt: Option<&PromptTokenFeedback>,
    previous_cached: Option<u64>,
    retry_policy: &RequestRetryPolicy,
    endpoint: &str,
    adapter: &dyn ProviderAdapter,
    keys_to_try: &[String],
    first_key_idx: usize,
) -> (Result<Response, RequestError>, usize) {
    let total_keys = keys_to_try.len();
    let first_key_idx = if first_key_idx < total_keys {
        first_key_idx
    } else {
        0
    };
    let mut last_key_err: Option<RequestError> = None;
    for attempt in 1..=retry_policy.max_attempts_429 {
        let mut all_rate_limited = true;
        let mut round_retry_after: Option<Duration> = None;
        let mut previous_key_idx = first_key_idx;
        for position in 0..total_keys {
            let key_idx = (first_key_idx + position) % total_keys;
            let api_key = &keys_to_try[key_idx];
            if position > 0 {
                super::emit_request_diagnostic(format_args!(
                    "[{}] key #{} failed, trying next key #{} ({} remaining)",
                    adapter.label(),
                    previous_key_idx,
                    key_idx,
                    total_keys - position
                ));
            }
            previous_key_idx = key_idx;
            match request_messages_with_key(
                app,
                model,
                api_key,
                request_body,
                retry_policy,
                endpoint,
                token_budget::tpm_prompt_tokens(
                    context_prompt_tokens,
                    prompt_feedback.reusable_cached_tokens(
                        previous_prompt,
                        previous_cached,
                        api_key,
                    ),
                ),
            )
            .await
            {
                Ok(response) => {
                    prompt_feedback.mark_sent_with_key(api_key);
                    app.last_known_prompt_tokens = Some(prompt_feedback);
                    return (Ok(response), key_idx);
                }
                Err(err) if should_rotate_key(&err) => {
                    if err.is_rate_limited() {
                        round_retry_after = err.retry_after.or(round_retry_after);
                    } else {
                        all_rate_limited = false;
                    }
                    last_key_err = Some(err);
                }
                Err(err) => return (Err(err), key_idx),
            }
        }

        // All keys failed. Retry the whole round with backoff only if every failure was 429 rate limiting and retries remain.
        if !all_rate_limited || attempt >= retry_policy.max_attempts_429 {
            break;
        }
        let delay = round_retry_after.unwrap_or_else(|| retry_delay_429(attempt));
        crate::ai::driver::runtime_ctx::publish_subagent_phase(&format!(
            "retrying rate-limited request ({attempt}/{})",
            retry_policy.max_attempts_429
        ));
        super::emit_request_diagnostic(format_args!(
            "[Warning] {}429 Too Many Requests - {} 个 key 均配额超限，sleep {} 秒后重试 (attempt {}/{})",
            retry_scope_tag(),
            total_keys,
            delay.as_secs_f32(),
            attempt,
            retry_policy.max_attempts_429
        ));
        if sleep_with_cancel(app, delay).await {
            return (
                Err(RequestError::cancelled(
                    "request canceled by user during retry wait",
                )),
                first_key_idx,
            );
        }
    }
    (
        Err(last_key_err.unwrap_or_else(|| RequestError {
            kind: RequestErrorKind::Network,
            message: adapter.keys_exhausted_message().to_string(),
            retry_after: None,
        })),
        first_key_idx,
    )
}

#[cfg(test)]
mod thinking_tests {
    use super::super::normalize::{DERIVED_CONTEXT_HANDOFF, DERIVED_CONTEXT_RETURN};
    use super::super::thinking::{
        latest_user_message_text, local_thinking_decision, resolve_thinking_static,
    };
    use super::*;
    use crate::ai::provider::ThinkingOffCapability;
    use futures_util::FutureExt;

    #[test]
    fn auto_thinking_uses_real_user_question_after_compressed_tool_round() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let app = super::super::tests::test_app();
        let model = crate::ai::model_names::all()
            .into_iter()
            .find(|entry| !models::reasoning_encrypted_replay_enabled(&entry.key))
            .expect("registry must contain a model without encrypted reasoning replay");
        let question = "hi";
        let message = |role: &str, content: &str| Message {
            role: role.to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        let messages = vec![
            message("system", "base system"),
            message("user", question),
            message(
                crate::ai::history::ROLE_INTERNAL_NOTE,
                "compressed_tool_round: 1 tool call (folded for context budget)\n\
                 assistant_checkpoint: prior tool result retained",
            ),
        ];
        let normalized = normalize_messages_for_model(&model.key, &messages);
        assert_eq!(
            normalized[2].content.as_str(),
            Some(DERIVED_CONTEXT_HANDOFF)
        );
        assert_eq!(normalized[4].content.as_str(), Some(DERIVED_CONTEXT_RETURN));
        assert_eq!(
            latest_user_message_text(&normalized).as_deref(),
            Some(DERIVED_CONTEXT_RETURN)
        );
        assert_eq!(local_thinking_decision(question), Some(false));
        assert_eq!(local_thinking_decision(DERIVED_CONTEXT_RETURN), Some(true));

        // Exercise auto thinking without a default effort independently of the
        // live registry, whose thinking models currently bypass the heuristic.
        let static_decision = resolve_thinking_static(
            false,
            None,
            ThinkingOffCapability::RealSwitch,
            false,
            true,
            true,
            None,
        );
        assert_eq!(static_decision, None);
        let mut selected_question = None;
        let projection = prepare_projection_core_with_thinking(
            &app,
            &model.key,
            &messages,
            false,
            None,
            async |question_source: &[Message]| {
                let text = latest_user_message_text(question_source).unwrap();
                let decision = static_decision
                    .or_else(|| local_thinking_decision(&text))
                    .expect("nonempty questions must be decided locally");
                selected_question = Some(text);
                decision
            },
        )
        .now_or_never()
        .expect("projection preparation must finish without an auxiliary model");

        assert!(!projection.enable_thinking);
        assert_eq!(selected_question.as_deref(), Some(question));
        assert_eq!(projection.messages, normalized);
    }
}

#[cfg(test)]
mod budget_tests {
    use super::super::current_budget::PromptCountSource;
    use super::*;
    use futures_util::FutureExt;
    use serde_json::json;

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.to_owned(),
            content: Value::String(content.to_owned()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    fn model() -> String {
        crate::ai::model_names::all()
            .iter()
            .find(|entry| {
                models::tools_enabled(&entry.key)
                    && models::max_output_tokens(&entry.key).is_some()
                    && !prompt_cache_enabled_for_model(&entry.key)
                    && !models::reasoning_encrypted_replay_enabled(&entry.key)
            })
            .expect("registry must contain a tool model without cache breakpoints or opaque replay")
            .key
            .clone()
    }

    fn app() -> App {
        let mut app = super::super::tests::test_app();
        app.cli.thinking_disabled_override = true;
        app.agent_context = Some(crate::ai::types::AgentContext {
            tools: vec![
                serde_json::from_value(json!({
                    "type": "function",
                    "function": {
                        "name": "budget_fixture",
                        "description": "large schema content ".repeat(100),
                        "parameters": {"type": "object", "properties": {}}
                    }
                }))
                .unwrap(),
            ],
            ..Default::default()
        });
        app
    }

    #[tokio::test]
    async fn decision_receipt_locator_does_not_flip_compaction_or_summary_budget() {
        assert_decision_receipt_locator_budget_parity(true).await;
    }

    #[tokio::test]
    async fn decision_receipt_locator_budget_parity_without_system_message() {
        assert_decision_receipt_locator_budget_parity(false).await;
    }

    fn record_budget_test_receipt(root: &std::path::Path) -> String {
        use crate::ai::tools::storage::decision_receipts::{Decision, Ledger, Sources};

        let data = root.join("source.txt");
        std::fs::write(&data, "known source").unwrap();
        let source = Sources::File(data);
        Ledger::current()
            .unwrap()
            .write(Decision {
                kind: "selection".into(),
                target_tool: "example_create".into(),
                target_args: json!({}),
                cwd: root.to_path_buf(),
                source_fingerprint: source.fingerprint().unwrap(),
                source,
                numeric_params: json!({}),
                selected_ids: Vec::new(),
            })
            .unwrap()
            .id
    }

    async fn assert_decision_receipt_locator_budget_parity(include_system: bool) {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::McpClient;
        use std::sync::{Arc, Mutex};

        let root = std::env::temp_dir().join(format!("receipt-budget-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let mut app = app();
        app.session_id = "receipt-budget".into();
        app.session_history_file = root.join("session.sqlite");
        app.config.history_file = root.join("history.sqlite");
        let model = model();
        let mut messages = Vec::new();
        if include_system {
            messages.push(message("system", "runtime policy"));
        }
        messages.push(message("user", "inspect the decision"));
        let context = DriverContext::from_app_snapshot(
            &app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        DRIVER_CTX
            .scope(context, async {
                let limits = preview_request_budget(&app, &model, &messages, true, true)
                    .await
                    .limits;
                let mut clean_cases = Vec::new();
                // Calibrate exactly to each strict boundary without depending on a
                // particular registry model's window or its character/token ratio.
                for boundary in [limits.soft_target_tokens, limits.input_allowance_tokens] {
                    let mut clean = prepare_request_projection(&app, &model, &messages, true).await;
                    assert!(!clean.includes_receipt_locators);
                    let (_, mut feedback, _) = clean.measure(&app, &model, true, None);
                    assert!(feedback.record_usage(
                        &app.session_id,
                        Some(&model),
                        Some(boundary as u64)
                    ));
                    app.last_known_prompt_tokens = Some(feedback);
                    let baseline =
                        preview_request_budget(&app, &model, &messages, true, true).await;
                    assert_eq!(baseline.prompt_tokens, boundary);
                    assert!(!baseline.exceeds_input_allowance());
                    assert_eq!(
                        baseline.exceeds_soft_target(),
                        boundary > limits.soft_target_tokens
                    );
                    clean_cases.push((baseline, app.last_known_prompt_tokens.take()));
                }

                let receipt_id = record_budget_test_receipt(&root);

                for (baseline, clean) in clean_cases {
                    app.last_known_prompt_tokens = clean;
                    let before_send =
                        preview_request_budget(&app, &model, &messages, true, true).await;
                    assert_eq!(before_send, baseline);
                    let mut decorated =
                        prepare_request_projection(&app, &model, &messages, true).await;
                    assert!(decorated.includes_receipt_locators);
                    assert!(decorated.messages.iter().any(|message| {
                        message
                            .content
                            .as_str()
                            .is_some_and(|text| text.contains(&receipt_id))
                    }));
                    let (wire, mut wire_feedback, _) = decorated.measure(&app, &model, true, None);
                    let (clean, counts) =
                        receipt_free_compaction_inputs(&app, &model, &messages, true, &wire);
                    wire_feedback.prepare_clean_compaction_feedback(
                        app.last_known_prompt_tokens.take(),
                        &clean,
                        counts,
                    );
                    assert!(wire_feedback.record_usage(
                        &app.session_id,
                        Some(&model),
                        Some(baseline.prompt_tokens as u64 + 1)
                    ));
                    app.last_known_prompt_tokens = Some(wire_feedback);
                    let after_send =
                        preview_request_budget(&app, &model, &messages, true, true).await;
                    assert_eq!(after_send, baseline);
                }
            })
            .await;
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn decision_receipt_calibration_refreshes_after_incompatible_prefix() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::McpClient;
        use std::sync::{Arc, Mutex};

        let root = std::env::temp_dir().join(format!("receipt-refresh-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let mut app = app();
        app.session_id = "receipt-refresh".into();
        app.session_history_file = root.join("session.sqlite");
        app.config.history_file = root.join("history.sqlite");
        let model = model();
        let original = [
            message("system", "runtime policy"),
            message("user", "inspect the decision"),
        ];
        let revised = [
            message("system", "updated runtime policy"),
            message("user", "inspect the decision"),
        ];
        let context = DriverContext::from_app_snapshot(
            &app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        DRIVER_CTX
            .scope(context, async {
                let mut clean = prepare_request_projection(&app, &model, &original, true).await;
                let (_, mut feedback, _) = clean.measure(&app, &model, true, None);
                assert!(feedback.record_usage(&app.session_id, Some(&model), Some(4000)));
                app.last_known_prompt_tokens = Some(feedback);
                record_budget_test_receipt(&root);

                // The first decorated response retains the exact observation.
                observe_receipt_bearing_usage(&mut app, &model, &original, |wire| wire * 2).await;
                assert_eq!(
                    preview_request_budget(&app, &model, &original, true, true)
                        .await
                        .prompt_tokens,
                    4000
                );
                let estimate = preview_request_budget(&app, &model, &revised, true, true).await;
                assert_eq!(estimate.source, PromptCountSource::NormalizedEstimate);

                // A rewritten prefix is incompatible. A decorated response that
                // reports twice its wire estimate refreshes the display estimate only.
                observe_receipt_bearing_usage(&mut app, &model, &revised, |wire| wire * 2).await;
                let refreshed = preview_request_budget(&app, &model, &revised, true, true).await;
                assert_eq!(refreshed.source, PromptCountSource::NormalizedEstimate);
                assert_eq!(refreshed.prompt_tokens, estimate.prompt_tokens);
                assert_eq!(
                    refreshed.receipt_adjusted_display_tokens,
                    Some(estimate.prompt_tokens * 2)
                );

                observe_receipt_bearing_usage(&mut app, &model, &revised, |wire| wire * 3).await;
                assert_eq!(
                    preview_request_budget(&app, &model, &revised, true, true).await,
                    refreshed
                );
            })
            .await;
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn decision_receipt_nonproportional_locator_usage_cannot_flip_compaction_gates() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::McpClient;
        use std::sync::{Arc, Mutex};

        let root = std::env::temp_dir().join(format!("receipt-threshold-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let mut app = app();
        app.session_id = "receipt-threshold".into();
        app.session_history_file = root.join("session.sqlite");
        app.config.history_file = root.join("history.sqlite");
        let model = model();
        let messages = [
            message("system", "runtime policy"),
            message("user", "inspect the decision"),
        ];
        let context = DriverContext::from_app_snapshot(
            &app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        DRIVER_CTX
            .scope(context, async {
                let before = preview_request_budget(&app, &model, &messages, true, true).await;
                assert_eq!(before.source, PromptCountSource::NormalizedEstimate);
                // Test each strict gate at equality without relying on a registry
                // window size or padding a prompt up to that window.
                let at_boundary = |mut budget: CurrentRequestBudget| {
                    budget.limits.soft_target_tokens = before.prompt_tokens;
                    budget.limits.input_allowance_tokens = before.prompt_tokens;
                    (
                        budget.exceeds_soft_target(),
                        budget.exceeds_input_allowance(),
                    )
                };
                assert_eq!(at_boundary(before), (false, false));
                record_budget_test_receipt(&root);

                // The bare prompt costs its estimate. The aggregate overage is
                // entirely extra locator usage, not proportional to the base.
                observe_receipt_bearing_usage(&mut app, &model, &messages, |wire| wire + 100).await;
                let after = preview_request_budget(&app, &model, &messages, true, true).await;
                assert_eq!(at_boundary(after), at_boundary(before));
                assert!(after.receipt_adjusted_display_tokens.unwrap() > before.prompt_tokens);
                assert_eq!(after.source, PromptCountSource::NormalizedEstimate);
                assert_eq!(after.prompt_tokens, before.prompt_tokens);
                assert_eq!(after.upper_tokens(), before.upper_tokens());
                assert_eq!(after.chars_per_token_milli, before.chars_per_token_milli);
            })
            .await;
        std::fs::remove_dir_all(root).unwrap();
    }

    async fn observe_receipt_bearing_usage(
        app: &mut App,
        model: &str,
        messages: &[Message],
        reported_usage: impl FnOnce(usize) -> usize,
    ) {
        let mut decorated = prepare_request_projection(app, model, messages, true).await;
        assert!(decorated.includes_receipt_locators);
        let (wire, mut feedback, _) = decorated.measure(app, model, true, None);
        let (clean, counts) = receipt_free_compaction_inputs(app, model, messages, true, &wire);
        assert!(wire.estimated_prompt_tokens > counts.lower_tokens());
        feedback.prepare_clean_compaction_feedback(
            app.last_known_prompt_tokens.take(),
            &clean,
            counts,
        );
        let actual = reported_usage(wire.estimated_prompt_tokens) as u64;
        assert!(feedback.record_usage(&app.session_id, Some(model), Some(actual)));
        app.last_known_prompt_tokens = Some(feedback);
    }

    #[test]
    fn plain_replay_projection_retains_owners_for_wire_budget_and_disable_switch() {
        use crate::ai::history::compress::encode_encrypted_reasoning_replay_state;
        use crate::ai::request_protocol::RequestProtocolDialect;
        use crate::ai::types::{FunctionCall, ToolCall};
        use std::sync::Arc;
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct RestoreReplayEnv(Option<std::ffi::OsString>);
        impl Drop for RestoreReplayEnv {
            fn drop(&mut self) {
                // SAFETY: this test holds ENV_LOCK through restoration.
                unsafe {
                    match &self.0 {
                        Some(value) => std::env::set_var("AIOS_DISABLE_ENCRYPTED_REPLAY", value),
                        None => std::env::remove_var("AIOS_DISABLE_ENCRYPTED_REPLAY"),
                    }
                }
            }
        }
        let _restore = RestoreReplayEnv(std::env::var_os("AIOS_DISABLE_ENCRYPTED_REPLAY"));
        let model = crate::ai::model_names::all()
            .iter()
            .find(|entry| {
                entry.reasoning_encrypted_replay
                    && entry.request_protocol == Some(RequestProtocolDialect::Responses)
                    && !models::reasoning_content_replay_enabled(&entry.key)
            })
            .expect("registry must contain a Responses encrypted replay model")
            .key
            .clone();
        let mut app = app();
        app.current_model = model.clone();
        app.session_id = format!("plain-replay-budget-{}", uuid::Uuid::new_v4());
        app.cli.max_tokens_override = Some(512);
        let mut first = message("assistant", "same answer");
        first.reasoning_content = Some(encode_encrypted_reasoning_replay_state(
            &model,
            None,
            &[
                json!({"type":"reasoning", "id":"rs_projection_first", "encrypted_content":"A".repeat(4_000)}),
            ],
        ));
        let mut second = message("assistant", "same answer");
        second.tool_calls = Some(vec![]);
        second.reasoning_content = Some(encode_encrypted_reasoning_replay_state(
            &model,
            None,
            &[
                json!({"type":"reasoning", "id":"rs_projection_second", "encrypted_content":"B".repeat(4_000)}),
            ],
        ));
        let mut live_message = message("assistant", "tool narration");
        live_message.tool_calls = Some(vec![ToolCall {
            id: "call-projection-live".to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: "read_file".to_string(),
                arguments: "{}".to_string(),
            },
        }]);
        let mut tool_result = message("tool", "result");
        tool_result.tool_call_id = Some("call-projection-live".to_string());
        app.turn_reasoning_items.insert(
            "call-projection-live".to_string(),
            Arc::new(vec![
                json!({"type":"reasoning", "id":"rs_projection_live", "encrypted_content":"LIVE"}),
            ]),
        );
        let messages = vec![
            message("user", "first question"),
            first,
            message("user", "second question"),
            second,
            live_message,
            tool_result,
            message("user", "following question"),
        ];
        let original = messages.clone();
        for (disable, expected_items) in [("0", 3), ("1", 1), ("disabled", 1), ("", 3)] {
            // SAFETY: ENV_LOCK serializes process environment changes.
            unsafe { std::env::set_var("AIOS_DISABLE_ENCRYPTED_REPLAY", disable) };
            let mut projection = prepare_request_projection(&app, &model, &messages, false)
                .now_or_never()
                .expect("projection preparation must not call an auxiliary LLM");
            assert!(
                projection
                    .messages
                    .iter()
                    .all(|message| message.reasoning_content.is_none())
            );
            assert_eq!(projection.reasoning_items.len(), expected_items);
            assert_ne!(
                projection.spliced_replay_keys.message_owners()[&1],
                projection.spliced_replay_keys.message_owners()[&3]
            );
            let (body, _, measured) = projection.measure(&app, &model, false, None);
            let wire = super::super::protocol::build_responses_request_body(&body);
            let reasoning = wire["input"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .collect::<Vec<_>>();
            assert_eq!(reasoning.len(), expected_items);
            assert_eq!(reasoning.last().unwrap()["id"], "rs_projection_live");
            assert_eq!(wire["include"], json!(["reasoning.encrypted_content"]));
            let preview = preview_request_budget(&app, &model, &messages, false, false)
                .now_or_never()
                .expect("preview must not call an auxiliary LLM");
            assert_eq!(preview.prompt_tokens, measured.prompt_tokens);
            assert_eq!(body.estimated_prompt_tokens, measured.prompt_tokens);
            assert_eq!(messages, original);
        }
    }

    #[test]
    fn current_budget_shared_projection_counts_tools_once_and_preserves_inputs() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut app = app();
        let model = model();
        app.cli.max_tokens_override = Some(512);
        let messages = vec![message("user", "hello"), message("tool", "orphan result")];
        let original = serde_json::to_value(&messages).unwrap();
        for tools_enabled in [true, false] {
            let mut projection = prepare_request_projection(&app, &model, &messages, tools_enabled)
                .now_or_never()
                .expect("preparation must not invoke an auxiliary LLM");
            let message_tokens = super::super::builder::estimate_request_prompt_tokens(
                &projection.messages,
                None,
                Some(&projection.reasoning_items),
            );
            let tool_tokens = projection.tools.as_ref().map_or(0, |tools| {
                super::super::builder::estimate_request_prompt_tokens(&[], Some(tools), None)
            });
            assert_eq!(tool_tokens > 0, tools_enabled);
            let (body, _, measured) = projection.measure(&app, &model, true, None);
            assert_eq!(measured.prompt_tokens, message_tokens + tool_tokens);
            assert_eq!(body.estimated_prompt_tokens, measured.prompt_tokens);
            assert_eq!(body.max_tokens, Some(512));
            assert_eq!(measured.limits.output_reserve_tokens, 512);
            assert_eq!(
                measured.limits.physical_context_tokens,
                models::context_window_tokens(&model)
            );
            let preview = preview_request_budget(&app, &model, &messages, true, tools_enabled)
                .now_or_never()
                .expect("preview must finish without network I/O");
            assert_eq!(preview, measured);
        }
        assert_eq!(serde_json::to_value(&messages).unwrap(), original);
        assert_eq!(app.agent_context.as_ref().unwrap().tools.len(), 1);
    }

    /// Registry model with the smallest window, so an over-budget fixture
    /// stays small whatever the other registry entries declare.
    fn smallest_window_model() -> String {
        crate::ai::model_names::all()
            .iter()
            .filter(|entry| {
                models::tools_enabled(&entry.key)
                    && !models::reasoning_encrypted_replay_enabled(&entry.key)
            })
            .min_by_key(|entry| models::context_window_tokens(&entry.key))
            .expect("registry must contain a tool model without opaque replay")
            .key
            .clone()
    }

    /// History billed above `soft_target_tokens`: CJK text costs about one
    /// token per character.
    fn over_budget_history(soft_target_tokens: usize) -> Vec<Message> {
        let mut messages = vec![message("system", "runtime policy")];
        for round in 0..(soft_target_tokens * 3 / 2).div_ceil(1_000) {
            messages.push(message(
                "assistant",
                &format!("{round}:{}", "长期计划".repeat(250)),
            ));
        }
        messages.push(message("user", "continue"));
        messages
    }

    /// Pins what the send path adds to the shared projection. Without decision
    /// receipts both paths normalize to the same messages, reasoning items and
    /// budget for under- and over-budget histories alike; the send path only
    /// builds the tool schema value.
    #[test]
    fn preview_and_send_share_the_receipt_free_projection() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let app = app();
        let model = smallest_window_model();
        let under_budget = vec![
            message("system", "runtime policy"),
            message("user", "inspect the decision"),
        ];
        let soft_target_tokens = preview_request_budget(&app, &model, &under_budget, true, true)
            .now_or_never()
            .expect("preview must finish without network I/O")
            .limits
            .soft_target_tokens;
        let over_budget = over_budget_history(soft_target_tokens);
        for tools_enabled in [true, false] {
            for messages in [&under_budget, &over_budget] {
                let preview = preview_request_budget(&app, &model, messages, true, tools_enabled)
                    .now_or_never()
                    .expect("preview must finish without network I/O");
                let core = prepare_projection_core(&app, &model, messages, tools_enabled, None)
                    .now_or_never()
                    .expect("preparation must not invoke an auxiliary LLM");
                let mut send = prepare_request_projection(&app, &model, messages, tools_enabled)
                    .now_or_never()
                    .expect("preparation must not invoke an auxiliary LLM");
                assert!(!send.includes_receipt_locators);
                assert_eq!(send.messages, core.messages);
                assert_eq!(send.reasoning_items, core.reasoning_items);
                assert_eq!(
                    send.spliced_replay_keys.message_owners(),
                    core.spliced_replay_keys.message_owners()
                );
                assert_eq!(send.endpoint, core.endpoint);
                assert_eq!(send.enable_thinking, core.enable_thinking);
                let (body, _, measured) = send.measure(&app, &model, true, None);
                assert_eq!(body.messages, core.messages.as_slice());
                assert_eq!(body.tools.is_some(), tools_enabled);
                assert_eq!(body.tool_choice, tools_enabled.then(|| json!("auto")));
                assert_eq!(measured, preview);
            }
        }
        assert!(
            !preview_request_budget(&app, &model, &under_budget, true, true)
                .now_or_never()
                .unwrap()
                .exceeds_soft_target()
        );
        assert!(
            preview_request_budget(&app, &model, &over_budget, true, true)
                .now_or_never()
                .unwrap()
                .exceeds_soft_target()
        );
    }

    /// Decision receipts are the one send-only input: the wire projection
    /// carries their locators, the preview deliberately does not, so a preview
    /// result cannot stand in for the send projection once receipts exist.
    #[tokio::test]
    async fn decision_receipts_make_the_send_projection_diverge_from_the_preview() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::McpClient;
        use std::sync::{Arc, Mutex};

        let root =
            std::env::temp_dir().join(format!("receipt-divergence-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let mut app = app();
        app.session_id = "receipt-divergence".into();
        app.session_history_file = root.join("session.sqlite");
        app.config.history_file = root.join("history.sqlite");
        let model = model();
        let messages = [
            message("system", "runtime policy"),
            message("user", "inspect the decision"),
        ];
        let context = DriverContext::from_app_snapshot(
            &app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        DRIVER_CTX
            .scope(context, async {
                let receipt_id = record_budget_test_receipt(&root);
                let preview = preview_request_budget(&app, &model, &messages, true, true).await;
                let core = prepare_projection_core(&app, &model, &messages, true, None).await;
                let mut send = prepare_request_projection(&app, &model, &messages, true).await;

                assert!(send.includes_receipt_locators);
                let mentions_receipt = |message: &Message| {
                    message
                        .content
                        .as_str()
                        .is_some_and(|text| text.contains(&receipt_id))
                };
                assert!(send.messages.iter().any(mentions_receipt));
                assert!(!core.messages.iter().any(mentions_receipt));
                assert_ne!(send.messages, core.messages);
                let (_, _, measured) = send.measure(&app, &model, true, None);
                assert!(measured.prompt_tokens > preview.prompt_tokens);
            })
            .await;
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Builds the send projection twice for the same input: once through the
    /// prepared handoff and once the way a send without a handoff prepares it.
    async fn prepared_and_fresh_send_projections(
        app: &App,
        model: &str,
        messages: &[Message],
        tools_enabled: bool,
        prepared: &PreparedProjection,
    ) -> (RequestProjection, RequestProjection) {
        let handoff = request_projection_from_core(
            send_projection_core(app, model, messages, tools_enabled, Some(prepared)).await,
            app,
            model,
            tools_enabled,
        );
        let fresh = prepare_request_projection(app, model, messages, tools_enabled).await;
        (handoff, fresh)
    }

    fn assert_same_wire_projection(handoff: &RequestProjection, fresh: &RequestProjection) {
        assert_eq!(handoff.messages, fresh.messages);
        assert_eq!(handoff.tools, fresh.tools);
        assert_eq!(handoff.tool_choice, fresh.tool_choice);
        assert_eq!(handoff.reasoning_items, fresh.reasoning_items);
        assert_eq!(
            handoff.spliced_replay_keys.message_owners(),
            fresh.spliced_replay_keys.message_owners()
        );
        assert_eq!(handoff.endpoint, fresh.endpoint);
        assert_eq!(handoff.enable_thinking, fresh.enable_thinking);
        assert_eq!(handoff.reasoning_effort, fresh.reasoning_effort);
        assert_eq!(
            handoff.includes_receipt_locators,
            fresh.includes_receipt_locators
        );
    }

    /// A prepared projection reaches the send unchanged: for under- and
    /// over-budget histories, with tools on or off, the send built from the
    /// handoff matches the one prepared afresh field for field.
    #[test]
    fn prepared_projection_handoff_matches_the_fresh_send_projection() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let app = app();
        let model = smallest_window_model();
        let under_budget = vec![
            message("system", "runtime policy"),
            message("user", "inspect the decision"),
        ];
        let soft_target_tokens = preview_request_budget(&app, &model, &under_budget, true, true)
            .now_or_never()
            .expect("preview must finish without network I/O")
            .limits
            .soft_target_tokens;
        let over_budget = over_budget_history(soft_target_tokens);
        for tools_enabled in [true, false] {
            for messages in [&under_budget, &over_budget] {
                let (_, prepared) = preview_request_budget_with_projection(
                    &app,
                    &model,
                    messages,
                    true,
                    tools_enabled,
                )
                .now_or_never()
                .expect("preview must finish without network I/O");
                assert!(prepared.reusable_for(&model, messages, tools_enabled));
                let (handoff, fresh) = prepared_and_fresh_send_projections(
                    &app,
                    &model,
                    messages,
                    tools_enabled,
                    &prepared,
                )
                .now_or_never()
                .expect("preparation must not invoke an auxiliary LLM");
                assert!(!handoff.includes_receipt_locators);
                assert_same_wire_projection(&handoff, &fresh);
            }
        }
    }

    /// Any change to the raw input invalidates the prepared projection: the
    /// send then prepares the changed input afresh, exactly like a send
    /// without a handoff.
    #[test]
    fn prepared_projection_is_invalidated_by_changed_input() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let app = app();
        let model = smallest_window_model();
        let messages = vec![
            message("system", "runtime policy"),
            message("user", "inspect the decision"),
        ];
        let (_, prepared) =
            preview_request_budget_with_projection(&app, &model, &messages, true, true)
                .now_or_never()
                .expect("preview must finish without network I/O");
        assert!(prepared.reusable_for(&model, &messages, true));

        let mut edited = messages.clone();
        edited[1].content = Value::String("inspect another decision".to_owned());
        let mut pushed = messages.clone();
        pushed.push(message("assistant", "partial answer"));
        let other_model = crate::ai::model_names::all()
            .iter()
            .map(|entry| entry.key.clone())
            .find(|key| key != &model)
            .expect("registry must contain a second model");
        let cases = [
            (model.as_str(), edited.as_slice(), true),
            (model.as_str(), pushed.as_slice(), true),
            (model.as_str(), messages.as_slice(), false),
            (other_model.as_str(), messages.as_slice(), true),
        ];
        for (case_model, case_messages, tools_enabled) in cases {
            assert!(!prepared.reusable_for(case_model, case_messages, tools_enabled));
            let (handoff, fresh) = prepared_and_fresh_send_projections(
                &app,
                case_model,
                case_messages,
                tools_enabled,
                &prepared,
            )
            .now_or_never()
            .expect("preparation must not invoke an auxiliary LLM");
            assert_same_wire_projection(&handoff, &fresh);
        }
    }

    /// Decision receipts decorate the wire, so the send never consumes a
    /// prepared receipt-free projection: it prepares afresh and matches the
    /// send projection built without a handoff.
    #[tokio::test]
    async fn decision_receipts_prevent_prepared_projection_reuse() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::McpClient;
        use std::sync::{Arc, Mutex};

        let root = std::env::temp_dir().join(format!("receipt-handoff-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let mut app = app();
        app.session_id = "receipt-handoff".into();
        app.session_history_file = root.join("session.sqlite");
        app.config.history_file = root.join("history.sqlite");
        let model = model();
        let messages = [
            message("system", "runtime policy"),
            message("user", "inspect the decision"),
        ];
        let context = DriverContext::from_app_snapshot(
            &app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        DRIVER_CTX
            .scope(context, async {
                let receipt_id = record_budget_test_receipt(&root);
                let (_, prepared) =
                    preview_request_budget_with_projection(&app, &model, &messages, true, true)
                        .await;
                // The raw input still matches; only the receipts rule it out.
                assert!(prepared.reusable_for(&model, &messages, true));
                let (handoff, fresh) =
                    prepared_and_fresh_send_projections(&app, &model, &messages, true, &prepared)
                        .await;
                let mentions_receipt = |message: &Message| {
                    message
                        .content
                        .as_str()
                        .is_some_and(|text| text.contains(&receipt_id))
                };
                assert!(handoff.includes_receipt_locators);
                assert!(handoff.messages.iter().any(mentions_receipt));
                assert!(!prepared.core.messages.iter().any(mentions_receipt));
                assert_ne!(handoff.messages, prepared.core.messages);
                assert_same_wire_projection(&handoff, &fresh);
            })
            .await;
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn requests_carry_no_runtime_context_note() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut app = app();
        let model = model();
        let mut messages = vec![message("user", "prefix")];
        let mut previous = prepare_request_projection(&app, &model, &messages, true)
            .now_or_never()
            .unwrap();
        let (_, feedback, baseline) = previous.measure(&app, &model, true, None);
        app.last_known_prompt_tokens = Some(feedback);
        let actual = baseline.limits.input_allowance_tokens * 7 / 10;
        assert!(app.last_known_prompt_tokens.as_mut().unwrap().record_usage(
            &app.session_id,
            Some(&model),
            Some(actual as u64)
        ));
        messages.push(message("assistant", "small calibrated growth"));

        let mut current = prepare_request_projection(&app, &model, &messages, true)
            .now_or_never()
            .unwrap();
        let (body, mut current_feedback, measured) =
            current.measure(&app, &model, true, app.last_known_prompt_tokens.as_ref());

        assert_eq!(
            measured.source,
            PromptCountSource::CompatibleActualPlusEstimatedGrowth
        );
        // Every real user message carries the current-user-input envelope; it is
        // projection-only and not a runtime context note.
        let enveloped_prefix = Value::String(format!(
            "{}\nprefix\n{}",
            crate::ai::history::CURRENT_USER_INPUT_OPEN,
            crate::ai::history::CURRENT_USER_INPUT_CLOSE
        ));
        assert_eq!(body.messages[0].content, enveloped_prefix);
        assert_eq!(body.messages.len(), messages.len());
        assert_eq!(body.messages.last().unwrap().role, "assistant");
        let preview = preview_request_budget(&app, &model, &messages, true, true)
            .now_or_never()
            .unwrap();
        assert_eq!(preview, measured);

        assert!(current_feedback.record_usage(
            &app.session_id,
            Some(&model),
            Some(measured.prompt_tokens as u64)
        ));
        app.last_known_prompt_tokens = Some(current_feedback);
        messages.push(message("user", "next append-only request"));
        let mut next = prepare_request_projection(&app, &model, &messages, true)
            .now_or_never()
            .unwrap();
        let (next_body, _, next_budget) =
            next.measure(&app, &model, true, app.last_known_prompt_tokens.as_ref());
        assert_eq!(
            next_budget.source,
            PromptCountSource::CompatibleActualPlusEstimatedGrowth
        );
        assert_eq!(next_body.messages[0].content, enveloped_prefix);
        assert_eq!(next_body.messages.len(), messages.len());
        let next_preview = preview_request_budget(&app, &model, &messages, true, true)
            .now_or_never()
            .unwrap();
        assert_eq!(next_preview, next_budget);
    }

    #[test]
    fn current_budget_preview_borrows_usage_charges_growth_and_ignores_cache_discount() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut app = app();
        let model = model();
        let mut messages = vec![message("user", "prefix")];
        let mut previous = prepare_request_projection(&app, &model, &messages, true)
            .now_or_never()
            .unwrap();
        let (_, feedback, baseline) = previous.measure(&app, &model, true, None);
        app.last_known_prompt_tokens = Some(feedback);
        app.last_known_cached_prompt_tokens = Some(u64::MAX);
        let pending = preview_request_budget(&app, &model, &messages, true, true)
            .now_or_never()
            .unwrap();
        assert_eq!(pending.source, PromptCountSource::NormalizedEstimate);
        let actual = baseline.prompt_tokens * 2;
        assert!(app.last_known_prompt_tokens.as_mut().unwrap().record_usage(
            &app.session_id,
            Some(&model),
            Some(actual as u64)
        ));
        messages.push(message("assistant", &"new code payload ".repeat(1_000)));
        let mut current = prepare_request_projection(&app, &model, &messages, true)
            .now_or_never()
            .unwrap();
        let (body, _, measured) =
            current.measure(&app, &model, true, app.last_known_prompt_tokens.as_ref());
        let growth = body.estimated_prompt_tokens - baseline.prompt_tokens;
        assert!(growth > 0);
        assert_eq!(measured.prompt_tokens, actual + growth * 2);
        assert_eq!(
            measured.source,
            PromptCountSource::CompatibleActualPlusEstimatedGrowth
        );
        for _ in 0..2 {
            let preview = preview_request_budget(&app, &model, &messages, true, true)
                .now_or_never()
                .unwrap();
            assert_eq!(preview, measured);
            assert!(app.last_known_prompt_tokens.is_some());
            assert_eq!(app.last_known_cached_prompt_tokens, Some(u64::MAX));
        }
        let replacement = vec![message("user", "compressed replacement")];
        let replaced = preview_request_budget(&app, &model, &replacement, true, true)
            .now_or_never()
            .unwrap();
        assert_eq!(replaced.source, PromptCountSource::NormalizedEstimate);
        let no_tools = preview_request_budget(&app, &model, &messages, true, false)
            .now_or_never()
            .unwrap();
        assert_eq!(no_tools.source, PromptCountSource::NormalizedEstimate);
    }

    #[test]
    fn current_budget_preview_thinking_resolution_stays_local_for_registry_models() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let app = super::super::tests::test_app();
        for entry in crate::ai::model_names::all() {
            for text in ["", "hello", "Diagnose this failure:\nmodule::call -> error"] {
                let messages = vec![message("user", text)];
                assert!(
                    preview_request_budget(&app, &entry.key, &messages, true, true)
                        .now_or_never()
                        .is_some(),
                    "preview must not await an auxiliary LLM for {}",
                    entry.key
                );
            }
        }
    }
}

pub(crate) fn print_info(app: &App, model: &str) {
    // The header must show what the wire actually carries. The user's explicit
    // `/effort off` and the runtime force-off override both mean "thinking
    // off" — except on Unsupported dialects, where the wire keeps the tier
    // (no off mechanism exists) and the resolved effort is shown instead.
    let off_unsupported = matches!(
        model_thinking_off_capability(model),
        ThinkingOffCapability::Unsupported
    );
    let effort_label = if app.cli.reasoning_effort_override == Some(None) {
        // The user's explicit `/effort off`: intent stored, but on Unsupported
        // dialects the wire cannot express it — label honestly instead of
        // implying thinking was turned off.
        if off_unsupported {
            "off (unsupported)"
        } else {
            "off"
        }
    } else if app.cli.thinking_disabled_override && !off_unsupported {
        // The runtime force-off override (reasoning-only recovery) turns thinking off (via
        // the wire switch or `reasoning_effort:"none"`); label it explicitly
        // to avoid confusion with "auto / model default".
        "off"
    } else {
        match resolve_reasoning_effort(app, model) {
            Some(_) if !model_effort_graded(model) => {
                // Model without a registry-declared reasoning_effort_wire and a
                // binary-switch dialect (DeepSeek / DashScope): the resolved
                // tier (override or registry default) has no wire effect and is
                // omitted — don't imply a gradation exists.
                "n/a (binary switch)"
            }
            Some(e) => e.as_str(),
            None => "auto",
        }
    };

    let store = SessionStore::new(&app.config.history_file);
    let summary = store
        .read_session_title(&app.session_id)
        .ok()
        .flatten()
        .map(|title| crate::ai::history::normalize_generated_session_title(&title))
        .filter(|title| !title.is_empty())
        .or_else(|| {
            store
                .first_user_prompt(&app.session_id)
                .ok()
                .flatten()
                .map(|p| generate_session_summary(&p))
                .map(|summary| crate::ai::history::normalize_generated_session_title(&summary))
                .filter(|summary| !summary.is_empty())
        });
    let session_part = summary
        .filter(|s| !s.is_empty())
        .map(|s| {
            format!(
                "{} · {}{}{RESET}",
                theme::current().accent_muted,
                theme::current().accent_warn,
                s
            )
        })
        .unwrap_or_default();

    // The side-note composer may own the bottom row; write through the locked,
    // footer-aware path so a header printed onto that row cannot leave a partially
    // overwritten composer line behind. Model and session stay merged into one line.
    let header = format!(
        "{}[{}{}{} (effort: {}{effort_label}{}){session_part}{}]{RESET}",
        theme::current().accent_muted,
        theme::current().accent_success,
        models::model_display_label(model),
        theme::current().accent_muted,
        theme::current().accent_primary,
        theme::current().accent_muted,
        theme::current().accent_muted,
    );
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let _ = crate::ai::stream::side_note_input::write_output_line(&mut out, &header);
}

/// Send an auxiliary LLM request and deserialize its HTTP response body as JSON.
///
/// `skip_reasoning_effort`: when `true`, force-omit the `reasoning_effort` field;
/// the field is ignored even when the model configures it by default. Suited to lightweight workloads such as knowledge-base Q&A.
pub async fn do_request_json(
    app: &App,
    model: &str,
    messages: &[serde_json::Value],
    stream: bool,
    skip_reasoning_effort: bool,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    clear_stale_request_interrupt_before_request(app);

    let endpoint = endpoint_for_request_model(app, model);
    let request_model = models::request_model_name(model);
    let resolved_reasoning_effort = (!skip_reasoning_effort)
        .then(|| resolve_reasoning_effort(app, model).map(|effort| effort.as_str()))
        .flatten();
    // Auxiliary requests disable thinking unconditionally, but the final wire fields still follow the model/endpoint protocol dialect for the
    // HTTP body (chat-completions: messages; responses: input).
    let request_body = super::protocol::build_http_body_for_json_messages(
        model,
        &endpoint,
        messages,
        stream,
        resolved_reasoning_effort,
        stream,
    );

    // Auxiliary requests must also reuse the main request's provider key rotation. Paths like `a -n` come through here;
    // taking only the first result would skip `opencode.api_key_*` when the generic `api_key` fails.
    let primary_key = api_key_for_request_model(app, model);
    let adapter = adapter_for(models::model_adapter(model), &endpoint);
    let keys_to_try = adapter.collect_api_keys(&primary_key);
    let total_keys = keys_to_try.len();
    let mut key_idx = 0usize;
    let mut attempt = 1usize;

    loop {
        let api_key = &keys_to_try[key_idx];
        let t0 = Instant::now();
        token_budget::wait_for_request_budget(
            app,
            model,
            &endpoint,
            &request_model,
            api_key,
            // Auxiliary JSON requests have a different prompt and cannot reuse
            // the foreground request's usage or cache hit observation.
            token_budget::estimate_serialized_request_tokens(&request_body),
            1,
        )
        .await
        .map_err(|err| -> Box<dyn std::error::Error> { Box::new(err) })?;
        // Bound the response-header wait independently of body parsing below.
        let send_future = async {
            let resp = apply_request_auth(
                app.client.post(&endpoint),
                &endpoint,
                api_key,
                &app.session_id,
            )
            .header("Content-Type", "application/json")
            .body(request_body.clone())
            .send()
            .await?;
            Ok::<_, reqwest::Error>(resp)
        };
        enum AuxSendWait<T> {
            Ready(T),
            TimedOut,
            Cancelled,
        }
        let response = match tokio::select! {
            result = send_future => AuxSendWait::Ready(result),
            _ = wait_for_app_request_interrupt(app) => AuxSendWait::Cancelled,
            _ = tokio::time::sleep(Duration::from_secs(60)) => AuxSendWait::TimedOut,
        } {
            AuxSendWait::Ready(result) => result,
            AuxSendWait::Cancelled => {
                return Err(Box::new(RequestError::cancelled(
                    "request canceled by user while waiting for auxiliary response headers",
                )));
            }
            AuxSendWait::TimedOut => {
                if attempt < REQUEST_MAX_ATTEMPTS {
                    super::emit_request_diagnostic(format_args!(
                        "[Warning] {}do_request_json timeout (60s), retrying (attempt {}/{})",
                        retry_scope_tag(),
                        attempt,
                        REQUEST_MAX_ATTEMPTS
                    ));
                    attempt += 1;
                    continue;
                }
                return Err("do_request_json: all attempts timed out".into());
            }
        };

        match response {
            Ok(response) => {
                if response.status().is_success() {
                    let json = match response_json_with_cancel(
                        app,
                        response,
                        "request canceled by user while reading auxiliary response body",
                    )
                    .await
                    {
                        Ok(json) => json,
                        Err(err) => return Err(Box::new(err)),
                    };
                    // AIOS: bridge non-stream usage to kernel `/dev/llm`. A
                    // non-stream response virtually always carries usage; when it
                    // is absent or unparsable the call is missing from token
                    // stats, so surface the gap instead of silently dropping it.
                    let usage = json
                        .get("usage")
                        .and_then(|usage_val| {
                            serde_json::from_value::<StreamUsage>(usage_val.clone()).ok()
                        })
                        .map(StreamUsage::normalized);
                    match usage {
                        Some(usage) => {
                            let latency_ms = t0.elapsed().as_millis().min(u64::MAX as u128) as u64;
                            let _ = charge_llm_usage_to_kernel(app, model, &usage, latency_ms);
                        }
                        None => {
                            let _ = super::emit_request_diagnostic(format_args!(
                                "[Warning] {}非流式响应未返回可解析的 usage (model={})：本次调用未计入 token 统计，/usage 将缺失此调用",
                                retry_scope_tag(),
                                model
                            ));
                        }
                    }
                    return Ok(json);
                }
                let status = response.status();
                let status_code = status.as_u16();
                // Read the Retry-After header before consuming the body
                let retry_after_delay = if status_code == 429 {
                    parse_retry_after(response.headers())
                } else {
                    None
                };
                let body = match response_text_with_cancel(
                    app,
                    response,
                    "request canceled by user while reading auxiliary error response body",
                )
                .await
                {
                    Ok(body) => body,
                    Err(err) => return Err(Box::new(err)),
                };
                let err = RequestError::status(status, body);
                if should_rotate_key(&err) && key_idx + 1 < total_keys {
                    let next_key_idx = key_idx + 1;
                    super::emit_request_diagnostic(format_args!(
                        "[{}] key #{} failed, trying next key #{} ({} remaining)",
                        adapter.label(),
                        key_idx,
                        next_key_idx,
                        total_keys - next_key_idx
                    ));
                    key_idx = next_key_idx;
                    continue;
                }
                if should_retry_status(status) && attempt < REQUEST_MAX_ATTEMPTS {
                    let delay = retry_after_delay.unwrap_or_else(|| retry_delay(attempt));
                    if sleep_with_cancel(app, delay).await {
                        return Err(Box::new(RequestError::cancelled(
                            "request canceled by user during retry wait",
                        )));
                    }
                    attempt += 1;
                    if status_code == 429 {
                        key_idx = 0;
                    }
                    continue;
                }
                return Err(err.into());
            }
            Err(err) => {
                if is_retryable_reqwest_error(&err) && attempt < REQUEST_MAX_ATTEMPTS {
                    let delay = retry_delay(attempt);
                    if sleep_with_cancel(app, delay).await {
                        return Err(Box::new(RequestError::cancelled(
                            "request canceled by user during retry wait",
                        )));
                    }
                    attempt += 1;
                    continue;
                }
                return Err(err.into());
            }
        }
    }
}

/// Accumulate one SSE payload's text and latest usage from chat-completions or
/// Responses events.
pub(super) fn apply_aux_stream_payload(
    payload: &str,
    event_type: Option<&str>,
    content: &mut String,
    pending_usage: &mut Option<(String, StreamUsage)>,
) {
    let payload = payload.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return;
    }
    if let Ok(value) = serde_json::from_str::<Value>(payload) {
        let event_type = event_type
            .or_else(|| value.get("type").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(event_type) = event_type
            && apply_responses_stream_event(event_type, &value, content, pending_usage)
        {
            return;
        }
    }
    if let Ok(chunk) = serde_json::from_str::<StreamChunk>(payload) {
        // Capture usage: OpenAI-compatible streaming puts the final usage in a trailing chunk with empty choices,
        // so it must be taken before the choice is read, or it would be missed.
        if let Some(usage) = chunk.usage {
            *pending_usage = Some((chunk.model.clone(), usage.normalized()));
        }
        if let Some(choice) = chunk.choices.into_iter().next() {
            content.push_str(&choice.delta.content);
        }
    }
}

fn apply_responses_stream_event(
    event_type: &str,
    value: &Value,
    content: &mut String,
    pending_usage: &mut Option<(String, StreamUsage)>,
) -> bool {
    let event_type = event_type.to_ascii_lowercase();
    if event_type == "response.completed" {
        let response = value.get("response").unwrap_or(value);
        if let Some(usage_val) = response.get("usage")
            && let Ok(usage) = serde_json::from_value::<StreamUsage>(usage_val.clone())
        {
            let model = response
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            *pending_usage = Some((model, usage.normalized()));
        }
        if content.is_empty()
            && let Some(text) = super::protocol::extract_response_text(response)
                .or_else(|| super::protocol::extract_response_text(value))
        {
            content.push_str(&text);
        }
        return true;
    }

    if event_type.contains("output_text") || event_type.contains("content") {
        if event_type.ends_with(".delta") {
            if let Some(delta) = value
                .get("delta")
                .or_else(|| value.get("text"))
                .or_else(|| value.get("content"))
                .and_then(Value::as_str)
            {
                content.push_str(delta);
            }
            return true;
        }
        if event_type.ends_with(".done") {
            if content.is_empty()
                && let Some(text) = value
                    .get("text")
                    .or_else(|| value.get("content"))
                    .and_then(Value::as_str)
            {
                content.push_str(text);
            }
            return true;
        }
    }

    if event_type.contains("refusal") {
        if event_type.ends_with(".delta") {
            if let Some(delta) = value
                .get("delta")
                .or_else(|| value.get("refusal"))
                .and_then(Value::as_str)
            {
                content.push_str(delta);
            }
            return true;
        }
        if event_type.ends_with(".done") {
            if content.is_empty()
                && let Some(text) = value
                    .get("refusal")
                    .or_else(|| value.get("text"))
                    .and_then(Value::as_str)
            {
                content.push_str(text);
            }
            return true;
        }
    }

    false
}

/// Send an auxiliary streaming request and return accumulated text without live
/// rendering. Header waits use the request retry policy; an idle timeout bounds
/// waits between chunks.
pub async fn do_request_text_streaming(
    app: &App,
    model: &str,
    messages: &[serde_json::Value],
) -> Result<String, Box<dyn std::error::Error>> {
    clear_stale_request_interrupt_before_request(app);

    let endpoint = endpoint_for_request_model(app, model);
    let request_model = models::request_model_name(model);
    let request_body = super::protocol::build_http_body_for_json_messages(
        model, &endpoint, messages, true, None, true,
    );

    let primary_key = api_key_for_request_model(app, model);
    let adapter = adapter_for(models::model_adapter(model), &endpoint);
    let keys_to_try = adapter.collect_api_keys(&primary_key);
    let total_keys = keys_to_try.len();
    let mut key_idx = 0usize;
    let mut attempt = 1usize;

    loop {
        let api_key = &keys_to_try[key_idx];
        let retry_policy = request_retry_policy_for_current_context();
        let estimated_prompt_tokens =
            token_budget::estimate_serialized_request_tokens(&request_body);
        let client = app.client.clone();
        let build_request = || {
            apply_request_auth(client.post(&endpoint), &endpoint, api_key, &app.session_id)
                .header("Content-Type", "application/json")
                .body(request_body.clone())
        };
        // Header waits use the request retry policy and may dispatch a hedged
        // backup. The chunk idle timeout below is independent of this timeout.
        let mut response = match tokio::time::timeout(
            Duration::from_secs(retry_policy.header_timeout_secs),
            send_with_budgeted_hedged_backup(
                app,
                model,
                &endpoint,
                &request_model,
                api_key,
                estimated_prompt_tokens,
                build_request,
                retry_policy.hedged_backup_after_secs(),
                retry_policy.hedged_max_sends(),
            ),
        )
        .await
        {
            Ok(Ok(resp)) => {
                if resp.status().is_success() {
                    resp
                } else {
                    let status = resp.status();
                    let body = match response_text_with_cancel(
                        app,
                        resp,
                        "request canceled by user while reading streaming error response body",
                    )
                    .await
                    {
                        Ok(body) => body,
                        Err(err) => return Err(Box::new(err)),
                    };
                    let err = RequestError::status(status, body);
                    if should_rotate_key(&err) && key_idx + 1 < total_keys {
                        let next_key_idx = key_idx + 1;
                        super::emit_request_diagnostic(format_args!(
                            "[{}] key #{} failed, trying next key #{} ({} remaining)",
                            adapter.label(),
                            key_idx,
                            next_key_idx,
                            total_keys - next_key_idx
                        ));
                        key_idx = next_key_idx;
                        continue;
                    }
                    if should_retry_status(status) && attempt < retry_policy.max_attempts {
                        let delay = retry_delay(attempt);
                        if sleep_with_cancel(app, delay).await {
                            return Err(Box::new(RequestError::cancelled(
                                "request canceled by user during retry wait",
                            )));
                        }
                        attempt += 1;
                        if status.as_u16() == 429 {
                            key_idx = 0;
                        }
                        continue;
                    }
                    return Err(err.into());
                }
            }
            Ok(Err(err)) => {
                let retryable = matches!(&err.kind, RequestErrorKind::Network);
                if retryable && attempt < retry_policy.max_attempts {
                    let delay = retry_delay(attempt);
                    if sleep_with_cancel(app, delay).await {
                        return Err(Box::new(RequestError::cancelled(
                            "request canceled by user during retry wait",
                        )));
                    }
                    attempt += 1;
                    continue;
                }
                return Err(Box::new(err));
            }
            Err(_) => {
                return Err(Box::new(RequestError::response_header_timeout(
                    retry_policy.header_timeout_secs,
                )));
            }
        };

        let mut content = String::new();
        let mut buffer: Vec<u8> = Vec::new();
        let mut sse_event_data = String::new();
        let mut sse_event_type: Option<String> = None;
        let mut idle_timed_out = false;
        // Usage carried by the final chunk (OpenAI-compatible streaming: usually returned in a trailing chunk with empty choices).
        let mut pending_usage: Option<(String, StreamUsage)> = None;
        let t0 = std::time::Instant::now();
        loop {
            enum AuxChunkWait<T> {
                Ready(T),
                TimedOut,
                Cancelled,
            }
            let chunk = match tokio::select! {
                result = response.chunk() => AuxChunkWait::Ready(result),
                _ = wait_for_app_request_interrupt(app) => AuxChunkWait::Cancelled,
                _ = tokio::time::sleep(Duration::from_secs(STREAM_RESPONSE_HEADER_TIMEOUT_SECS)) => {
                    AuxChunkWait::TimedOut
                }
            } {
                AuxChunkWait::Ready(Ok(Some(bytes))) => bytes,
                AuxChunkWait::Ready(Ok(None)) => break, // stream ended normally
                AuxChunkWait::Ready(Err(_)) => break, // read error: keep what was aggregated so far
                AuxChunkWait::TimedOut => {
                    idle_timed_out = true;
                    break;
                }
                AuxChunkWait::Cancelled => {
                    return Err(Box::new(RequestError::cancelled(
                        "request canceled by user while reading auxiliary streaming response body",
                    )));
                }
            };
            buffer.extend_from_slice(&chunk);
            // Aggregate `data:` lines by SSE event boundaries, compatible with standard multi-line payloads.
            while let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buffer.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    apply_aux_stream_payload(
                        &sse_event_data,
                        sse_event_type.as_deref(),
                        &mut content,
                        &mut pending_usage,
                    );
                    sse_event_data.clear();
                    sse_event_type = None;
                    continue;
                }
                if trimmed.starts_with(':') {
                    continue;
                }
                if let Some(event_type) = trimmed.strip_prefix("event:") {
                    sse_event_type = Some(event_type.trim_start().to_string());
                    continue;
                }
                let Some(payload) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let payload = payload.strip_prefix(' ').unwrap_or(payload);
                if !sse_event_data.is_empty() {
                    sse_event_data.push('\n');
                }
                sse_event_data.push_str(payload);
            }
        }
        if !buffer.is_empty() {
            let line = String::from_utf8_lossy(&buffer);
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if let Some(event_type) = trimmed.strip_prefix("event:") {
                sse_event_type = Some(event_type.trim_start().to_string());
            } else if let Some(payload) = trimmed.strip_prefix("data:") {
                let payload = payload.strip_prefix(' ').unwrap_or(payload);
                if !sse_event_data.is_empty() {
                    sse_event_data.push('\n');
                }
                sse_event_data.push_str(payload);
            }
        }
        apply_aux_stream_payload(
            &sse_event_data,
            sse_event_type.as_deref(),
            &mut content,
            &mut pending_usage,
        );

        // AIOS: charge this streaming auxiliary request's usage to the kernel `/dev/llm`, same as the main path.
        if let Some((echoed_model, usage)) = pending_usage {
            let model_for_pricing = if echoed_model.is_empty() {
                model
            } else {
                echoed_model.as_str()
            };
            let latency_ms = t0.elapsed().as_millis().min(u64::MAX as u128) as u64;
            let _ = charge_llm_usage_to_kernel(app, model_for_pricing, &usage, latency_ms);
        } else if !(idle_timed_out && content.is_empty()) {
            // No usage was parsed from this stream. An idle timeout with no
            // content is excluded because accounting data may not have arrived.
            super::emit_request_diagnostic(format_args!(
                "[Warning] {}流式辅助请求未返回 usage (model={})：本次调用未计入 token 统计，/usage 将缺失此调用",
                retry_scope_tag(),
                model
            ));
        }

        if idle_timed_out && content.is_empty() && attempt < REQUEST_MAX_ATTEMPTS {
            super::emit_request_diagnostic(format_args!(
                "[Warning] {}do_request_text_streaming chunk 空闲超时 ({}s) 且无内容, retrying (attempt {}/{})",
                retry_scope_tag(),
                STREAM_RESPONSE_HEADER_TIMEOUT_SECS,
                attempt,
                REQUEST_MAX_ATTEMPTS
            ));
            attempt += 1;
            continue;
        }
        return Ok(content);
    }
}

#[cfg(test)]
mod body_snippet_tests {
    use super::retry_body_snippet;

    #[test]
    fn snippet_collapses_whitespace_and_truncates_with_ellipsis() {
        let long = format!("upstream error\n{}\n end", "x".repeat(500));
        let out = retry_body_snippet(&long, 200);
        assert!(!out.contains('\n'));
        assert_eq!(out.chars().count(), 201); // 200 kept chars + ellipsis
        assert!(out.ends_with('…'));

        // Short bodies pass through intact.
        assert_eq!(
            retry_body_snippet("bad request: dangling tool_calls", 200),
            "bad request: dangling tool_calls"
        );

        // Whitespace-only bodies collapse to empty so the caller omits the note.
        assert_eq!(retry_body_snippet("  \n\t ", 200), "");
    }
}

/// Ladder decision for failed status responses. The regression this guards
/// against: a relay-wrapped deterministic 400 (400 + "upstream" + overflow
/// phrasing) that `is_retryable_status_with_body` alone would ladder through
/// all 12 attempts before reactive compaction ever saw it.
#[cfg(test)]
mod retry_ladder_tests {
    use super::should_retry_status_in_ladder;
    use reqwest::StatusCode;

    #[test]
    fn deterministic_rejection_skips_the_ladder_but_plain_upstream_400_retries() {
        // Incident shape: retryable by marker, deterministic by classifier.
        assert!(!should_retry_status_in_ladder(
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"upstream error: context_length_exceeded"}}"#,
            true,
            1,
            12
        ));
        // A plain upstream 400 stays on the retry ladder.
        assert!(should_retry_status_in_ladder(
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"upstream request failed"}}"#,
            false,
            1,
            12
        ));
        // Plain 400 without "upstream" is not laddered at all.
        assert!(!should_retry_status_in_ladder(
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"bad request"}}"#,
            false,
            1,
            12
        ));
        // Exhausted attempt budget stops the ladder.
        assert!(!should_retry_status_in_ladder(
            StatusCode::BAD_GATEWAY,
            "bad gateway",
            false,
            12,
            12
        ));
        // 5xx keeps its transient behavior.
        assert!(should_retry_status_in_ladder(
            StatusCode::BAD_GATEWAY,
            "bad gateway",
            false,
            1,
            12
        ));
    }
}

#[cfg(test)]
mod session_prompt_cache_key_tests {
    use super::main_request_prompt_cache_key;

    #[test]
    fn encrypted_replay_models_route_every_request_by_session() {
        // Every modelhub GPT model enables encrypted reasoning replay, whose
        // persisted item ids are scoped to one backing resource. The session id
        // must reach the wire as the routing key even though these models do not
        // opt into prompt-cache keying for its own sake.
        let modelhub = "https://dataagent-dev-llm.bytedance.net/v1/responses";
        for key in [
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-6.1-sol",
            "gpt-5.6-luna",
            "gpt-6-astra",
        ] {
            assert_eq!(
                main_request_prompt_cache_key(key, "session-1", modelhub),
                Some("session-1".to_string()),
                "{key} must route every request by session"
            );
        }
        assert_eq!(
            main_request_prompt_cache_key(
                "gpt-5.6-sol",
                "",
                "https://dataagent-dev-llm.bytedance.net/v1/responses"
            ),
            None
        );
        // OpenCode already carries the session in `x-opencode-session`; do not
        // send it a second routing field its gateway may reject.
        assert_eq!(
            main_request_prompt_cache_key(
                "claude-sonnet-5-5",
                "session-1",
                "https://opencode.ai/inference/go/v1/responses"
            ),
            None
        );
        // A model without encrypted replay and without the prompt-cache opt-in
        // keeps the prior behavior: no routing key on the request.
        assert_eq!(
            main_request_prompt_cache_key(
                "deepseek-v4.1-flash-opencode",
                "session-1",
                "https://opencode.ai/inference/go/v1/responses"
            ),
            None
        );
    }
}
