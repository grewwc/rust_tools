//! HTTP transport layer: request sending, retries, timeouts, authentication.
//!
//! Coordinates normalized request projections, prompt budgets, HTTP sends,
//! retries, and provider authentication.

use std::sync::LazyLock;
use std::time::{Duration, Instant};

use bytes::Bytes;
use reqwest::{Client, ClientBuilder, Response};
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
    is_quota_exhausted_error, is_retryable_reqwest_error, is_retryable_status_with_body,
    is_retryable_transport_error, parse_retry_after, request_retry_policy_for_current_context,
    retry_delay, retry_delay_429, should_retry_status, should_rotate_key, sleep_with_cancel,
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
    normalize_reasoning_content_replay_for_request, prompt_cache_enabled_for_model,
    reasoning_replay_owners_for_messages, reconstruct_encrypted_reasoning_items_for_model_recorded,
    resolve_reasoning_effort, resolve_reasoning_wire_controls,
};
use super::thinking::resolve_thinking;
use super::token_budget;
use super::types::{RequestBody, StreamUsage};
use crate::ai::request_protocol::{
    FINISH_REASON_GRACE_MS, RequestProtocolDialect, require_chat_text_stop,
};

pub(in crate::ai) fn model_http_client_builder() -> ClientBuilder {
    Client::builder().connect_timeout(Duration::from_secs(10))
}

static REPLAY_HTTP_CLIENT: LazyLock<Result<Client, reqwest::Error>> = LazyLock::new(|| {
    model_http_client_builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
});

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

/// A 429 is a completed rate-limit or quota response about the request itself:
/// stop launching additional hedged backups, but keep the response as a
/// candidate so already in-flight siblings can still win.
fn should_stop_hedged_launches(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::TOO_MANY_REQUESTS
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

/// Local endpoints always send once: a backup would hit the same local process
/// and device, competing with the primary prefill instead of reaching an
/// independent replica.
fn hedged_max_sends_for_endpoint(max_sends: usize, endpoint: &str) -> usize {
    if models::endpoint_is_local(endpoint) {
        1
    } else {
        max_sends.max(1)
    }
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

    let max_sends = hedged_max_sends_for_endpoint(max_sends, endpoint);
    let hedge = Duration::from_secs(backup_after_secs);
    let mut in_flight = FuturesUnordered::new();

    // Track the most recent retryable HTTP response / network failure: a single failure must not short-circuit other in-flight requests;
    // return only when a non-retryable response arrives or all requests have finished.
    let mut last_retryable_response: Option<Response> = None;
    let mut last_err: Option<RequestError> = None;
    let mut stop_launching = false;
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
                        if should_stop_hedged_launches(resp.status()) {
                            stop_launching = true;
                        }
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
        if stop_launching {
            break;
        }
    }

    // All hedged requests are dispatched; keep waiting on in-flight ones. Retryable HTTP statuses (5xx etc.)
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
    // The replay route was checked before serialization. A redirect that
    // preserves the POST body could forward it beyond that checked URL.
    let carries_replay = request_body.messages.iter().any(|message| {
        message.role == "assistant"
            && message
                .reasoning_content
                .as_deref()
                .is_some_and(|text| !text.is_empty())
    }) || request_body
        .reasoning_items
        .is_some_and(|items| !items.is_empty());
    let client = if carries_replay {
        REPLAY_HTTP_CLIENT.as_ref().map_err(|error| RequestError {
            kind: RequestErrorKind::Network,
            message: format!("failed to initialize reasoning replay transport: {error}"),
            retry_after: None,
        })?
    } else {
        &app.client
    }
    .clone();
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
    // `build_request_body` resolves thinking/search wire controls against the
    // registry endpoint (`endpoint_for_model(model, "")`), while calibration
    // identity uses the request endpoint: mirror each call site exactly.
    let wire_endpoint = models::endpoint_for_model(model, "");
    let (thinking, wire_effort, reasoning) = resolve_reasoning_wire_controls(
        model,
        &wire_endpoint,
        core.enable_thinking,
        core.reasoning_effort,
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
    request_model: String,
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
    request_model: String,
}

fn request_reasoning_effort(
    app: &App,
    model: &str,
    endpoint: &str,
    has_tools: bool,
) -> Option<&'static str> {
    // Some gateways reject requests that combine tools and reasoning_effort.
    let effort = if has_tools && models::reasoning_effort_conflicts_with_tools(model) {
        None
    } else {
        resolve_reasoning_effort(app, model).map(|effort| effort.as_str())
    };
    apply_thinking_force_off_effort(
        app.cli.thinking_disabled_override,
        models::model_adapter(model),
        model,
        endpoint,
        effort,
    )
}

fn thinking_enabled_for_replay(
    enable_thinking: bool,
    wire_effort: Option<&str>,
    wire_reasoning: Option<&Value>,
) -> bool {
    enable_thinking
        && wire_effort != Some("none")
        && wire_reasoning
            .and_then(|reasoning| reasoning.get("effort"))
            .and_then(Value::as_str)
            != Some("none")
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
) -> (Vec<Message>, bool, bool) {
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
    let has_request_tools = !request_tool_names.is_empty();
    strip_unavailable_tool_hints_from_messages(&mut normalized_messages, &request_tool_names);
    (normalized_messages, includes_receipt_locators, has_request_tools)
}

async fn prepare_projection_core_with_thinking(
    app: &App,
    model: &str,
    messages: &[Message],
    tools_enabled: bool,
    receipt_locators: Option<String>,
    thinking_resolver: impl std::ops::AsyncFnOnce(&[Message]) -> bool,
) -> ProjectionCore {
    let (mut normalized_messages, includes_receipt_locators, has_request_tools) =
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
    let request_model = models::request_model_name(model);
    let reasoning_effort = request_reasoning_effort(app, model, &endpoint, has_request_tools);
    let wire_endpoint = models::endpoint_for_model(model, "");
    let (_, wire_effort, wire_reasoning) =
        resolve_reasoning_wire_controls(model, &wire_endpoint, enable_thinking, reasoning_effort);
    // Encrypted reasoning side-channel rebuild: must run before plaintext normalization,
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
    normalize_reasoning_content_replay_for_request(
        model,
        &request_model,
        &endpoint,
        has_request_tools
            && thinking_enabled_for_replay(enable_thinking, wire_effort, wire_reasoning.as_ref()),
        &mut normalized_messages,
    );
    ProjectionCore {
        messages: normalized_messages,
        enable_thinking,
        reasoning_effort,
        reasoning_items: turn_reasoning_items,
        spliced_replay_keys,
        includes_receipt_locators,
        endpoint,
        request_model,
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

/// Send-path projection from a prepared core: adds the tool schema value.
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
    RequestProjection {
        messages: core.messages,
        tools: tools_value,
        tool_choice,
        enable_thinking: core.enable_thinking,
        reasoning_effort: core.reasoning_effort,
        reasoning_items: core.reasoning_items,
        spliced_replay_keys: core.spliced_replay_keys,
        // Turn-scoped tool failure flags ride on the wire body only; previews
        // never read them, so only the send path pays for the copy.
        tool_errors: app.turn_tool_errors.clone(),
        includes_receipt_locators: core.includes_receipt_locators,
        endpoint: core.endpoint,
        request_model: core.request_model,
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
        // Use the upstream name checked during replay projection. The registry
        // may have reloaded while this prepared request was waiting to send.
        let mut model_inputs = RequestModelInputs::resolve(model);
        model_inputs.request_model.clone_from(&self.request_model);
        let mut body = build_request_body_from_parts_with_replay_owners(
            &model_inputs,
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
    endpoint: &str,
    messages: &[Message],
    enable_thinking: bool,
    wire: &RequestBody<'_>,
) -> (Vec<Message>, PromptCounts) {
    let has_request_tools = wire.tools.is_some();
    let (mut clean, _, _) = project_request_messages(app, model, messages, has_request_tools, None);
    // Use the same items and tools the accepted wire request carried, including
    // after replay repair. Rebuild only the position map for the bare messages;
    // no thinking resolution or model call is needed for this local projection.
    let owners = reasoning_replay_owners_for_messages(&clean);
    normalize_reasoning_content_replay_for_request(
        model,
        &wire.model,
        endpoint,
        has_request_tools
            && thinking_enabled_for_replay(
                enable_thinking,
                wire.reasoning_effort,
                wire.reasoning.as_ref(),
            ),
        &mut clean,
    );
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
        && prepared.core.request_model == models::request_model_name(model)
        && prepared.core.endpoint == endpoint_for_request_model(app, model)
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
    let enable_thinking = projection.enable_thinking;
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
        let reasoning_policy =
            models::reasoning_replay_policy_for_request(model, &request_body.model, &endpoint);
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
            Ok(mut response) => {
                if includes_receipt_locators {
                    let (clean, counts) = receipt_free_compaction_inputs(
                        app,
                        model,
                        &endpoint,
                        messages,
                        enable_thinking,
                        &request_body,
                    );
                    if let Some(feedback) = app.last_known_prompt_tokens.as_mut() {
                        feedback.prepare_clean_compaction_feedback(previous_prompt, &clean, counts);
                    }
                }
                let reasoning_route =
                    models::plaintext_reasoning_route(&request_body.model, response.url().as_str());
                commit_dropped_replay_tiers(
                    &app.session_id,
                    model,
                    &endpoint,
                    &app.session_history_file,
                    &projection.spliced_replay_keys,
                );
                if let Some(route) = reasoning_route {
                    response
                        .extensions_mut()
                        .insert(models::PlaintextReasoningSource {
                            route,
                            policy: reasoning_policy,
                        });
                }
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
/// only when every key failed with a retryable 429 rate limit does the whole
/// round retry with backoff (up to max_attempts_429 rounds). Durable quota
/// exhaustion (for example `AccountQuotaExceeded` / usage quota) fails fast
/// after one pass over the keys. Other rotatable errors (401/403) return
/// directly if they still fail after key rotation; retrying is pointless.
/// Returns the outcome with the index of the key that produced it, so a
/// payload repair can resume from that key.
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
                        if is_quota_exhausted_error(&err) {
                            // Durable quota exhaustion cannot recover inside the
                            // backoff window; stopping the round avoids cycling all
                            // keys with sleeps before returning the same error.
                            all_rate_limited = false;
                        } else {
                            round_retry_after = err.retry_after.or(round_retry_after);
                        }
                    } else {
                        all_rate_limited = false;
                    }
                    last_key_err = Some(err);
                }
                Err(err) => return (Err(err), key_idx),
            }
        }

        // All keys failed. Retry the whole round with backoff only if every
        // failure was a retryable 429 rate limit and retries remain.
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

    fn official_deepseek_model() -> &'static str {
        crate::ai::model_names::all()
            .into_iter()
            .find(|entry| {
                entry.adapter == crate::ai::provider::ApiProvider::Compatible
                    && entry
                        .endpoint
                        .as_deref()
                        .is_some_and(|endpoint| endpoint.contains("api.deepseek.com"))
                    && entry.enable_thinking
                    && entry.tools_default_enabled
            })
            .expect("registry must contain an official DeepSeek thinking model with tools")
            .key
            .as_str()
    }

    #[test]
    fn deepseek_replay_omits_request_diagnostics_after_rebuild() {
        use crate::ai::history::{
            append_history_messages_for_model, build_context_history, build_message_arr,
            request_error_detail, request_error_message,
        };

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let model = official_deepseek_model();
        let app = app();
        let root =
            std::env::temp_dir().join(format!("deepseek-diagnostic-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let history_file = root.join("history.sqlite");
        let placeholder = "[Request failed; please retry]";
        let diagnostic = "provider error details for display";
        append_history_messages_for_model(
            &history_file,
            &[
                message("user", "First question"),
                request_error_message(placeholder, diagnostic),
                message("user", "Try again"),
            ],
            model,
        )
        .unwrap();
        let canonical = build_message_arr(usize::MAX, &history_file).unwrap();
        assert_eq!(request_error_detail(&canonical[1]), Some(diagnostic));
        let messages =
            build_context_history(0, &history_file, 32_000, 8, 2_000, None, None).unwrap();
        let core = prepare_projection_core_with_thinking(
            &app,
            model,
            &messages,
            true,
            None,
            async |_: &[Message]| true,
        )
        .now_or_never()
        .unwrap();
        let mut projection = request_projection_from_core(core, &app, model, true);
        let endpoint = projection.endpoint.clone();
        let (mut body, _, _) = projection.measure(&app, model, false, None);
        let wire = super::super::protocol::build_http_body_for_request(model, &endpoint, &mut body);
        std::fs::remove_dir_all(root).unwrap();
        let wire: Value = serde_json::from_slice(&wire).unwrap();
        assert_eq!(wire["messages"][1]["content"], placeholder);
        assert_eq!(wire["messages"][1]["reasoning_content"], "");
    }

    #[test]
    fn deepseek_replay_requires_original_upstream_route_after_rebuild() {
        use crate::ai::history::{
            append_history_messages_for_model, append_history_with_reasoning_source_for_test,
            build_context_history,
        };
        use crate::ai::request::reasoning::normalize_reasoning_content_replay_from_parts;

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let model = official_deepseek_model();
        let request_model = models::request_model_name(model);
        let endpoint = models::endpoint_for_model(model, "");
        let root = std::env::temp_dir().join(format!("deepseek-route-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let history_file = root.join("history.sqlite");
        let mut answer = message("assistant", "First answer");
        let reasoning = "Exact reasoning from the original upstream";
        answer.reasoning_content = Some(reasoning.into());
        append_history_with_reasoning_source_for_test(
            &history_file,
            &[message("user", "First question"), answer],
            model,
        )
        .unwrap();
        let mut legacy_answer = message("assistant", "Answer saved without route provenance");
        legacy_answer.reasoning_content = Some("Unattributed historical reasoning".into());
        append_history_messages_for_model(
            &history_file,
            &[message("user", "Legacy question"), legacy_answer],
            model,
        )
        .unwrap();
        let messages =
            build_context_history(0, &history_file, 32_000, 8, 2_000, None, None).unwrap();
        std::fs::remove_dir_all(root).unwrap();

        let other_endpoint = "https://api.deepseek.com/alternate/chat/completions";
        let query_routed_endpoint = format!("{endpoint}?deployment=replacement");
        let other_request_model = format!("{request_model}-replacement");
        for (upstream, endpoint, expected) in [
            (request_model.as_str(), endpoint.as_str(), reasoning),
            (other_request_model.as_str(), endpoint.as_str(), ""),
            (request_model.as_str(), other_endpoint, ""),
            (request_model.as_str(), query_routed_endpoint.as_str(), ""),
        ] {
            let mut projected = messages.clone();
            normalize_reasoning_content_replay_from_parts(
                model,
                true,
                crate::ai::provider::ApiProvider::Compatible,
                upstream,
                endpoint,
                true,
                &mut projected,
            );
            assert_eq!(
                projected[1].reasoning_content.as_deref(),
                Some(expected),
                "route {upstream} at {endpoint}"
            );
            assert_eq!(projected[3].reasoning_content.as_deref(), Some(""));
        }
    }

    fn reasoning_tool_round(content: &str, call_id: &str, reasoning: &str) -> [Message; 2] {
        use crate::ai::types::{FunctionCall, ToolCall};

        let mut assistant = message("assistant", content);
        assistant.tool_calls = Some(vec![ToolCall {
            id: call_id.into(),
            tool_type: "function".into(),
            function: FunctionCall {
                name: "budget_fixture".into(),
                arguments: "{}".into(),
            },
        }]);
        assistant.reasoning_content = Some(reasoning.into());
        let mut result = message("tool", "Tool result");
        result.tool_call_id = Some(call_id.into());
        [assistant, result]
    }

    fn reasoning_history_app() -> App {
        let root = std::env::temp_dir().join(format!("sqlite-reasoning-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let mut app = app();
        app.cli.thinking_disabled_override = false;
        app.session_history_file = root.join("history.sqlite");
        app
    }

    fn seed_legacy_reasoning_history(app: &App, version: i32, rows: &[(&Message, &str)]) {
        let conn = rusqlite::Connection::open(&app.session_history_file).unwrap();
        conn.execute_batch(
            "CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL, content TEXT NOT NULL,
                tool_calls TEXT, tool_call_id TEXT, reasoning_content TEXT,
                source_model TEXT, created_at INTEGER NOT NULL DEFAULT (unixepoch())
             );",
        )
        .unwrap();
        conn.pragma_update(None, "user_version", version).unwrap();
        if version >= 6 {
            conn.execute_batch(
                "ALTER TABLE messages ADD COLUMN reasoning_source_route TEXT;
                 CREATE TABLE meta (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL,
                    created_at INTEGER NOT NULL DEFAULT (unixepoch())
                 );
                 CREATE TABLE context_messages (
                    position INTEGER PRIMARY KEY, role TEXT NOT NULL, content TEXT NOT NULL,
                    tool_calls TEXT, tool_call_id TEXT, reasoning_content TEXT
                 );
                 CREATE TABLE context_snapshot (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    source_message_id INTEGER NOT NULL, source_generation INTEGER NOT NULL,
                    projection_fingerprint TEXT NOT NULL, snapshot_revision INTEGER NOT NULL DEFAULT 1,
                    compression_state TEXT
                 );",
            )
            .unwrap();
        }
        if version >= 7 {
            conn.execute_batch(
                "ALTER TABLE messages ADD COLUMN legacy_tool_reasoning_replay INTEGER NOT NULL DEFAULT 0;",
            ).unwrap();
        }
        for (row, model) in rows {
            let calls = row
                .tool_calls
                .as_ref()
                .map(|calls| serde_json::to_string(calls).unwrap());
            conn.execute(
                "INSERT INTO messages
                 (role, content, tool_calls, tool_call_id, reasoning_content, source_model)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![
                    row.role,
                    row.content.to_string(),
                    calls,
                    row.tool_call_id,
                    row.reasoning_content,
                    model,
                ],
            )
            .unwrap();
        }
    }

    fn rebuild_reasoning_history(app: &App) -> Vec<Message> {
        let mut messages = crate::ai::history::build_context_history(
            0,
            &app.session_history_file,
            32_000,
            8,
            2_000,
            None,
            None,
        )
        .unwrap();
        messages.push(message("user", "Continue"));
        messages
    }

    fn reasoning_wire(app: &App, model: &str, messages: &[Message]) -> Value {
        let core = prepare_projection_core_with_thinking(
            app,
            model,
            messages,
            true,
            None,
            async |_: &[Message]| true,
        )
        .now_or_never()
        .unwrap();
        let mut projection = request_projection_from_core(core, app, model, true);
        let endpoint = projection.endpoint.clone();
        let (mut body, _, _) = projection.measure(app, model, false, None);
        let wire = super::super::protocol::build_http_body_for_request(model, &endpoint, &mut body);
        serde_json::from_slice(&wire).unwrap()
    }

    fn reasoning_wire_message<'a>(wire: &'a Value, content: &str) -> &'a Value {
        wire["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["content"] == content)
            .unwrap()
    }

    fn volcano_glm_replay_model() -> &'static crate::ai::model_names::ModelDef {
        crate::ai::model_names::all()
            .into_iter()
            .find(|entry| {
                entry.name.starts_with("glm")
                    && entry.platform.as_deref() == Some("volcano")
                    && entry.enable_thinking
                    && entry.tools_default_enabled
                    && entry.reasoning_content_replay
                    && entry.reasoning_effort.is_some()
                    && matches!(
                        model_thinking_off_capability(&entry.key),
                        ThinkingOffCapability::EffortNone
                    )
            })
            .expect("registry must contain an effort-controlled Volcano GLM replay model")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn reasoning_audit_redirect_does_not_forward_historical_plaintext() {
        use crate::ai::history::compress::encode_route_bound_reasoning;
        use crate::ai::model_names::with_test_user_models;
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        for status in [307, 308] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let origin = format!("http://{}", listener.local_addr().unwrap());
            let endpoint = format!("{origin}/relay");
            let server = tokio::spawn(async move {
                let mut destination = "/upstream-a";
                loop {
                    let (socket, _) = listener.accept().await.unwrap();
                    let mut socket = BufReader::new(socket);
                    let mut line = String::new();
                    socket.read_line(&mut line).await.unwrap();
                    let path = line.split_whitespace().nth(1).unwrap().to_owned();
                    let mut body_len = 0;
                    loop {
                        line.clear();
                        socket.read_line(&mut line).await.unwrap();
                        if line == "\r\n" {
                            break;
                        }
                        assert!(!line.is_empty(), "incomplete HTTP headers");
                        if let Some((name, value)) = line.split_once(':')
                            && name.eq_ignore_ascii_case("content-length")
                        {
                            body_len = value.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0; body_len];
                    socket.read_exact(&mut body).await.unwrap();
                    let headers = if path == "/relay" {
                        let headers = format!(
                            "HTTP/1.1 {status} Redirect\r\nLocation: {destination}\r\n\
                             Content-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        destination = "/upstream-b";
                        body.clear();
                        headers
                    } else {
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                    };
                    socket.write_all(headers.as_bytes()).await.unwrap();
                    socket.write_all(&body).await.unwrap();
                }
            });

            let model = "audit-redirect-model";
            let definition = serde_json::from_value(json!({
                "key": model,
                "name": model,
                "endpoint": endpoint,
                "api_key": "fixture",
                "enable_thinking": true,
                "default_reasoning_effort": "medium",
                "reasoning_content_replay": true,
            }))
            .unwrap();
            // The registry fixture is scoped to the test thread and these sends.
            let (source, forwarded, direct, previous_route) = tokio::task::block_in_place(|| {
                with_test_user_models(vec![definition], || {
                    tokio::runtime::Handle::current().block_on(async {
                        let mut app = app();
                        app.client = reqwest::Client::builder().no_proxy().build().unwrap();
                        let question = message("user", "Use the tool");
                        let first =
                            do_request_messages(&mut app, model, &[question.clone()], false, None)
                                .await
                                .unwrap();
                        assert_eq!(first.url().path(), "/upstream-a");
                        let source = first
                            .extensions()
                            .get::<models::PlaintextReasoningSource>()
                            .unwrap()
                            .route
                            .clone();
                        let private = "Private upstream A reasoning";
                        let [mut call, result] =
                            reasoning_tool_round("Tool round", "call_relay", private);
                        call.reasoning_content =
                            Some(encode_route_bound_reasoning(model, &source, true, private));
                        let mut messages = [question, call, result];
                        let forwarded =
                            do_request_messages(&mut app, model, &messages, false, None)
                                .await
                                .unwrap();
                        assert_eq!(forwarded.url().path(), "/upstream-b");
                        let forwarded = forwarded.text().await.unwrap();

                        // An older row may still carry the relay digest. Its
                        // continuation must stop at the first redirect.
                        messages[1].reasoning_content = Some(encode_route_bound_reasoning(
                            model,
                            &models::plaintext_reasoning_route(model, &endpoint).unwrap(),
                            true,
                            private,
                        ));
                        let previous_route =
                            do_request_messages(&mut app, model, &messages, false, None).await;

                        let direct_endpoint = format!("{origin}/upstream-a");
                        let direct =
                            models::plaintext_reasoning_route(model, &direct_endpoint).unwrap();
                        (source, forwarded, direct, previous_route)
                    })
                })
            });
            server.abort();
            assert!(
                !forwarded.contains("Private upstream A reasoning"),
                "HTTP {status} forwarded historical reasoning"
            );
            assert_eq!(source, direct);
            assert!(
                matches!(previous_route, Err(RequestError { kind: RequestErrorKind::Status(code), .. }) if code.as_u16() == status)
            );
        }
    }

    #[test]
    fn reasoning_audit_legacy_glm_and_opencode_routes_are_not_inferred() {
        use crate::ai::history::build_message_arr;
        use crate::ai::model_names::{self, with_test_user_models};
        use crate::ai::provider::ApiProvider;
        use crate::ai::request_protocol::RequestProtocolDialect;

        with_test_user_models(Vec::new(), || {
            let opencode = model_names::all()
                .into_iter()
                .find(|entry| {
                    entry.adapter == ApiProvider::OpenCode
                        && entry.reasoning_content_replay
                        && entry.tools_default_enabled
                        && models::request_protocol_dialect(
                            &entry.key,
                            &models::endpoint_for_model(&entry.key, ""),
                        ) == RequestProtocolDialect::ChatCompletions
                })
                .expect("registry must contain a Chat Completions OpenCode replay model");
            for def in [volcano_glm_replay_model(), opencode] {
                let model = models::determine_model(&def.key);
                let bundled_endpoint = models::endpoint_for_model(&model, "");
                let mut override_def = def.clone();
                let override_endpoint = "https://override.example/v1/chat/completions";
                override_def.endpoint = Some(override_endpoint.into());
                for version in [5, 6, 7] {
                    let app = reasoning_history_app();
                    let question = message("user", "First question");
                    let private = "Tool reasoning from the former user endpoint";
                    let [assistant, result] =
                        reasoning_tool_round("Legacy round", "call_override", private);
                    with_test_user_models(vec![override_def.clone()], || {
                        let historical_model = models::determine_model(&def.key);
                        assert_eq!(historical_model, model);
                        assert_eq!(
                            models::endpoint_for_model(&historical_model, ""),
                            override_endpoint
                        );
                        seed_legacy_reasoning_history(
                            &app,
                            version,
                            &[
                                (&question, &historical_model),
                                (&assistant, &historical_model),
                                (&result, &historical_model),
                            ],
                        );
                        if version == 7 {
                            let conn =
                                rusqlite::Connection::open(&app.session_history_file).unwrap();
                            conn.execute(
                                "UPDATE messages SET legacy_tool_reasoning_replay = 1 WHERE role = 'assistant'",
                                [],
                            ).unwrap();
                        }
                    });
                    assert_eq!(models::endpoint_for_model(&model, ""), bundled_endpoint);
                    let wire = reasoning_wire(&app, &model, &rebuild_reasoning_history(&app));
                    let canonical =
                        build_message_arr(usize::MAX, &app.session_history_file).unwrap();
                    let legacy_flag = rusqlite::Connection::open(&app.session_history_file).unwrap()
                        .query_row("SELECT legacy_tool_reasoning_replay FROM messages WHERE role = 'assistant'", [], |row| row.get::<_, bool>(0))
                        .unwrap();
                    std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
                    let round = reasoning_wire_message(&wire, "Legacy round");
                    assert_eq!(round["tool_calls"][0]["id"], "call_override");
                    assert_eq!(canonical[1], assistant);
                    assert!(
                        round["reasoning_content"]
                            .as_str()
                            .is_none_or(str::is_empty),
                        "schema {version}, {model}: {round}"
                    );
                    assert!(!legacy_flag);
                }
            }
        });
    }

    #[test]
    fn reasoning_audit_effort_off_omits_volcano_glm_answer_replay() {
        use crate::ai::history::append_history_with_reasoning_source_for_test;
        use crate::ai::model_names::with_test_user_models;
        use crate::ai::provider::ReasoningEffort;

        with_test_user_models(Vec::new(), || {
            let definition = volcano_glm_replay_model();
            let model = &definition.key;
            let mut app = reasoning_history_app();
            let mut answer = message("assistant", "Prior final answer");
            answer.reasoning_content = Some("Prior answer chain".into());
            let [call, result] =
                reasoning_tool_round("Prior tool round", "call_effort", "Prior tool chain");
            append_history_with_reasoning_source_for_test(
                &app.session_history_file,
                &[
                    message("user", "Initial tool question"),
                    call,
                    result,
                    answer,
                ],
                model,
            )
            .unwrap();
            let messages = rebuild_reasoning_history(&app);
            app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
            let on = reasoning_wire(&app, model, &messages);
            app.cli.reasoning_effort_override = Some(None);
            assert_eq!(
                super::super::thinking::resolve_thinking_static(
                    app.cli.thinking_disabled_override,
                    app.cli.reasoning_effort_override,
                    model_thinking_off_capability(model),
                    false,
                    models::enable_thinking(model),
                    true,
                    models::default_reasoning_effort(model),
                ),
                Some(true),
            );
            let off = reasoning_wire(&app, model, &messages);
            let mut tools_conflict = definition.clone();
            tools_conflict.reasoning_effort_conflicts_with_tools = true;
            let implicit_thinking = with_test_user_models(vec![tools_conflict], || {
                reasoning_wire(&app, model, &messages)
            });
            std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
            assert_eq!(on["reasoning_effort"], "high");
            assert_eq!(off["reasoning_effort"], "none");
            assert!(off["tools"].is_array());
            assert_eq!(
                reasoning_wire_message(&on, "Prior final answer")["reasoning_content"],
                "Prior answer chain"
            );
            assert!(
                reasoning_wire_message(&off, "Prior final answer")
                    .get("reasoning_content")
                    .is_none()
            );
            assert_eq!(
                reasoning_wire_message(&off, "Prior tool round")["reasoning_content"],
                "Prior tool chain"
            );
            assert!(implicit_thinking.get("reasoning_effort").is_none());
            assert_eq!(
                reasoning_wire_message(&implicit_thinking, "Prior final answer")["reasoning_content"],
                "Prior answer chain"
            );
        });
    }

    #[test]
    fn reasoning_audit_snapshot_survives_temporary_replay_disable() {
        use crate::ai::history::{
            append_history_with_reasoning_source_for_test,
            build_context_history_with_snapshot_basis, build_message_arr,
            persist_context_snapshot_from_basis, read_context_history_sqlite,
        };
        use crate::ai::model_names::with_test_user_models;

        with_test_user_models(Vec::new(), || {
            let definition = volcano_glm_replay_model();
            let model = &definition.key;
            let app = reasoning_history_app();
            let [call, result] =
                reasoning_tool_round("Saved tool round", "call_saved", "Saved chain");
            let canonical = [message("user", "Save the round"), call, result];
            append_history_with_reasoning_source_for_test(
                &app.session_history_file,
                &canonical,
                model,
            )
            .unwrap();
            let mut disabled = definition.clone();
            disabled.reasoning_content_replay = false;
            let basis = with_test_user_models(vec![disabled], || {
                assert!(!models::reasoning_content_replay_enabled(model));
                let (context, basis) = build_context_history_with_snapshot_basis(
                    0,
                    &app.session_history_file,
                    32_000,
                    8,
                    2_000,
                    None,
                    None,
                )
                .unwrap();
                let wire = reasoning_wire(&app, model, &rebuild_reasoning_history(&app));
                assert!(
                    reasoning_wire_message(&wire, "Saved tool round")
                        .get("reasoning_content")
                        .is_none()
                );
                let basis = basis.unwrap();
                assert!(
                    persist_context_snapshot_from_basis(
                        &app.session_history_file,
                        &context.messages,
                        &basis,
                    )
                    .unwrap()
                );
                basis
            });
            assert!(models::reasoning_content_replay_enabled(model));
            assert!(
                read_context_history_sqlite(
                    &app.session_history_file,
                    &basis.projection_fingerprint
                )
                .unwrap()
                .snapshot_is_current
            );
            let wire = reasoning_wire(&app, model, &rebuild_reasoning_history(&app));
            assert_eq!(
                build_message_arr(usize::MAX, &app.session_history_file).unwrap(),
                canonical
            );
            std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
            assert_eq!(
                reasoning_wire_message(&wire, "Saved tool round")["reasoning_content"],
                "Saved chain"
            );
        });
    }

    #[test]
    fn reasoning_audit_off_route_tool_replay_does_not_compact_visible_history() {
        use crate::ai::history::{
            append_history_with_reasoning_source_for_test, build_context_history_with_outcome,
            messages_total_chars_pub,
        };
        use crate::ai::request_protocol::RequestProtocolDialect;

        crate::ai::model_names::with_test_user_models(Vec::new(), || {
            let source = &crate::ai::model_names::all()
                .into_iter()
                .find(|entry| {
                    entry.name.contains("haiku")
                        && entry.request_protocol == Some(RequestProtocolDialect::Messages)
                        && entry.tools_default_enabled
                })
                .expect("registry must contain a Haiku Messages model with tools")
                .key;
            let destination = &volcano_glm_replay_model().key;
            let app = reasoning_history_app();
            let reasoning = "r".repeat(8_000);
            let [call, result] = reasoning_tool_round("Haiku tool round", "call_haiku", &reasoning);
            let mut messages = Vec::new();
            for turn in 0..9 {
                messages.push(message("user", &format!("Question {turn}")));
                if turn == 0 {
                    messages.extend([call.clone(), result.clone()]);
                }
                // Keep each user message below the independent user spill floor.
                messages.push(message(
                    "assistant",
                    &format!("Answer {turn}: {}", "x".repeat(6_980)),
                ));
            }
            append_history_with_reasoning_source_for_test(
                &app.session_history_file,
                &messages,
                source,
            )
            .unwrap();
            messages[1].reasoning_content = None;
            let visible_chars = messages_total_chars_pub(&messages);
            assert!((62_000..64_000).contains(&visible_chars), "{visible_chars}");
            let assets = app.session_history_file.parent().unwrap().join("assets");
            let context = build_context_history_with_outcome(
                0,
                &app.session_history_file,
                64_000,
                16,
                2_000,
                Some(assets),
                None,
            )
            .unwrap();
            let mut projected = context.messages.clone();
            projected.push(message("user", "Continue"));
            let wire = reasoning_wire(&app, destination, &projected);
            let source_wire = reasoning_wire(&app, source, &projected);
            std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
            assert_eq!(context.before_chars, visible_chars);
            assert!(context.budget_met());
            projected.pop();
            projected[1].reasoning_content = None;
            assert!(projected == messages, "visible dialogue and tool messages changed");
            assert!(!wire.to_string().contains(&reasoning));
            assert!(source_wire.to_string().contains(&reasoning));
        });
    }

    #[test]
    fn sqlite_reasoning_replay_does_not_infer_an_official_route() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let model = models::determine_model(official_deepseek_model());
        let endpoint = models::endpoint_for_model(&model, "");
        assert_eq!(endpoint, "https://api.deepseek.com/chat/completions");
        let question = message("user", "First question");
        // A schema-5 row from an endpoint override has the same model handle as
        // one from the official route. The upgrade must preserve the ambiguity.
        let private = "Reasoning from a custom endpoint";
        let [assistant, result] = reasoning_tool_round("Legacy tool round", "call_legacy", private);
        for version in [5, 6] {
            let app = reasoning_history_app();
            seed_legacy_reasoning_history(
                &app,
                version,
                &[(&question, &model), (&assistant, &model), (&result, &model)],
            );
            if version == 6 {
                let conn = rusqlite::Connection::open(&app.session_history_file).unwrap();
                conn.execute(
                    "UPDATE messages SET reasoning_source_route = 'legacy-official-deepseek'
                     WHERE role = 'assistant'",
                    [],
                )
                .unwrap();
                let route = models::plaintext_reasoning_route(
                    &models::request_model_name(&model),
                    &endpoint,
                )
                .unwrap();
                let inferred = crate::ai::history::compress::encode_route_bound_reasoning(
                    &model, &route, true, private,
                );
                conn.execute(
                    "INSERT INTO context_messages
                     SELECT id, role, content, tool_calls, tool_call_id,
                            CASE WHEN role = 'assistant' THEN ?1 END
                     FROM messages",
                    [inferred],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO context_snapshot
                        (singleton, source_message_id, source_generation, projection_fingerprint)
                     SELECT 1, MAX(id), 0, 'v51|max=32000|keep=8|summary=2000|assets='
                     FROM messages",
                    [],
                )
                .unwrap();
            }
            let messages = rebuild_reasoning_history(&app);
            let wire = reasoning_wire(&app, &model, &messages);
            let conn = rusqlite::Connection::open(&app.session_history_file).unwrap();
            let canonical: (String, Option<String>) = conn
                .query_row(
                    "SELECT reasoning_content, reasoning_source_route FROM messages
                     WHERE role = 'assistant'",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            drop(conn);
            std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
            let tool_round = reasoning_wire_message(&wire, "Legacy tool round");
            assert_eq!(tool_round["tool_calls"][0]["id"], "call_legacy");
            assert_eq!(tool_round["reasoning_content"], "", "schema {version}");
            assert_eq!(canonical, (private.into(), None));
        }
    }

    #[test]
    fn sqlite_reasoning_replay_matches_recorded_registry_key_to_selected_handle() {
        use crate::ai::history::append_history_with_reasoning_source_for_test;

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let source_key = official_deepseek_model();
        let model = models::determine_model(source_key);
        assert_ne!(model, source_key);
        let app = reasoning_history_app();
        let reasoning = "Inspect the \"exact\" result before continuing.\nKeep this line.";
        let [assistant, result] = reasoning_tool_round("Recorded tool round", "call_key", reasoning);
        append_history_with_reasoning_source_for_test(
            &app.session_history_file,
            &[message("user", "First question"), assistant, result],
            source_key,
        )
        .unwrap();
        let messages = rebuild_reasoning_history(&app);
        let wire = reasoning_wire(&app, &model, &messages);
        std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
        let tool_round = reasoning_wire_message(&wire, "Recorded tool round");
        assert_eq!(tool_round["tool_calls"][0]["id"], "call_key");
        assert_eq!(tool_round["reasoning_content"], reasoning);
    }

    #[test]
    fn sqlite_reasoning_replay_preserves_recorded_glm_and_opencode_tool_rounds() {
        use crate::ai::history::{
            append_history_messages_for_model, append_history_with_reasoning_source_for_test,
        };
        use crate::ai::provider::ApiProvider;
        use crate::ai::request_protocol::RequestProtocolDialect;

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let select_model = |need_opencode| {
            let entry = crate::ai::model_names::all()
                .into_iter()
                .find(|entry| {
                    entry.reasoning_content_replay
                        && entry.tools_default_enabled
                        && models::request_protocol_dialect(
                            &entry.key,
                            &models::endpoint_for_model(&entry.key, ""),
                        ) == RequestProtocolDialect::ChatCompletions
                        && if need_opencode {
                            entry.adapter == ApiProvider::OpenCode
                        } else {
                            entry.name.starts_with("glm")
                        }
                })
                .expect("registry must contain an exact tool replay model for each dialect");
            models::determine_model(&entry.key)
        };
        let glm = select_model(false);
        let opencode = select_model(true);
        let [glm_call, glm_result] =
            reasoning_tool_round("GLM tool round", "call_glm", "GLM chain");
        let [opencode_call, opencode_result] =
            reasoning_tool_round("OpenCode tool round", "call_opencode", "OpenCode chain");
        let [orphan, _] =
            reasoning_tool_round("Unmatched tool round", "call_orphan", "Orphan chain");

        for version in [5, 6] {
            let app = reasoning_history_app();
            seed_legacy_reasoning_history(
                &app,
                version,
                &[
                    (&message("user", "First question"), &glm),
                    (&glm_call, &glm),
                    (&glm_result, &glm),
                    (&orphan, &glm),
                    (&message("user", "Second question"), &opencode),
                    (&opencode_call, &opencode),
                    (&opencode_result, &opencode),
                ],
            );
            rebuild_reasoning_history(&app);
            let [current_call, current_result] =
                reasoning_tool_round("Current tool round", "call_current", "Unattributed chain");
            append_history_messages_for_model(
                &app.session_history_file,
                &[
                    message("user", "Third question"),
                    current_call,
                    current_result,
                ],
                &glm,
            )
            .unwrap();
            for (model, narration, id, reasoning) in [
                (
                    &glm,
                    "Recorded GLM round",
                    "call_recorded_glm",
                    "Recorded GLM chain",
                ),
                (
                    &opencode,
                    "Recorded OpenCode round",
                    "call_recorded_opencode",
                    "Recorded OpenCode chain",
                ),
            ] {
                let [call, result] = reasoning_tool_round(narration, id, reasoning);
                append_history_with_reasoning_source_for_test(
                    &app.session_history_file,
                    &[message("user", "Recorded question"), call, result],
                    model,
                )
                .unwrap();
            }
            let mut messages = rebuild_reasoning_history(&app);
            let glm_wire = reasoning_wire(&app, &glm, &messages);
            let opencode_wire = reasoning_wire(&app, &opencode, &messages);
            std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
            for (wire, own, other, expected) in [
                (
                    &glm_wire,
                    "Recorded GLM round",
                    "Recorded OpenCode round",
                    "Recorded GLM chain",
                ),
                (
                    &opencode_wire,
                    "Recorded OpenCode round",
                    "Recorded GLM round",
                    "Recorded OpenCode chain",
                ),
            ] {
                assert_eq!(
                    reasoning_wire_message(wire, own)["reasoning_content"],
                    expected,
                    "schema {version}, {own}",
                );
                assert!(
                    reasoning_wire_message(wire, other)["reasoning_content"]
                        .as_str()
                        .is_none_or(str::is_empty)
                );
            }
            for content in [
                "GLM tool round",
                "Unmatched tool round",
                "Current tool round",
            ] {
                assert!(
                    reasoning_wire_message(&glm_wire, content)["reasoning_content"]
                        .as_str()
                        .is_none_or(str::is_empty)
                );
            }
            let other_endpoint =
                format!("{}?deployment=other", models::endpoint_for_model(&glm, ""));
            normalize_reasoning_content_replay_for_request(
                &glm,
                &models::request_model_name(&glm),
                &other_endpoint,
                true,
                &mut messages,
            );
            let changed_route = messages
                .iter()
                .find(|message| message.content == "Recorded GLM round")
                .unwrap();
            assert!(
                changed_route
                    .reasoning_content
                    .as_deref()
                    .is_none_or(str::is_empty)
            );
        }
    }

    #[test]
    fn sqlite_reasoning_replay_preserves_recorded_messages_tool_thinking() {
        use crate::ai::history::append_history_with_reasoning_source_for_test;
        use crate::ai::request_protocol::RequestProtocolDialect;

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let entry = crate::ai::model_names::all()
            .into_iter()
            .find(|entry| {
                entry.request_protocol == Some(RequestProtocolDialect::Messages)
                    && !entry.reasoning_content_replay
                    && entry.tools_default_enabled
            })
            .expect("registry must contain a Messages model relying on dialect replay");
        let model = models::determine_model(&entry.key);
        let app = reasoning_history_app();
        let reasoning = "Use the tool result to continue the answer.";
        let [assistant, result] = reasoning_tool_round("Tool narration", "call_messages", reasoning);
        let mut answer = message("assistant", "Final answer");
        answer.reasoning_content = Some("Completed answer thinking".into());
        append_history_with_reasoning_source_for_test(
            &app.session_history_file,
            &[message("user", "First question"), assistant, result, answer],
            &model,
        )
        .unwrap();
        let messages = rebuild_reasoning_history(&app);
        let wire = reasoning_wire(&app, &model, &messages);
        std::fs::remove_dir_all(app.session_history_file.parent().unwrap()).unwrap();
        let blocks = wire["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message["role"] == "assistant")
            .flat_map(|message| message["content"].as_array().unwrap());
        let thinking: Vec<_> = blocks
            .clone()
            .filter(|block| block["type"] == "thinking")
            .collect();
        assert_eq!(
            thinking,
            vec![&json!({"type": "thinking", "thinking": reasoning})]
        );
        assert!(blocks.clone().any(|block| {
            block["id"] == "call_messages" && block["type"] == "tool_use"
        }));
        assert!(blocks.clone().any(|block| block["text"] == "Final answer"));
    }

    #[test]
    fn tool_enabled_deepseek_replays_reasoning_after_history_rebuild() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model = official_deepseek_model();
        let mut app = app();
        app.cli.thinking_disabled_override = false;
        let root = std::env::temp_dir().join(format!("deepseek-replay-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        const REASONING: &str = "The first answer uses \"exact text\".\n保留这一行。";
        let mut replayed = Vec::new();
        for orphaned_call in [false, true] {
            app.session_history_file = root.join(format!("{orphaned_call}.sqlite"));
            let mut answer = message("assistant", "First answer");
            answer.reasoning_content = Some(REASONING.to_owned());
            if orphaned_call {
                answer.tool_calls = Some(vec![crate::ai::types::ToolCall {
                    id: "call_without_result".into(),
                    tool_type: "function".into(),
                    function: crate::ai::types::FunctionCall {
                        name: "budget_fixture".into(),
                        arguments: "{}".into(),
                    },
                }]);
            }
            crate::ai::history::append_history_with_reasoning_source_for_test(
                &app.session_history_file,
                &[message("user", "First question"), answer],
                model,
            )
            .unwrap();
            let (rebuilt, basis) = crate::ai::history::build_context_history_with_snapshot_basis(
                0,
                &app.session_history_file,
                32_000,
                8,
                2_000,
                None,
                None,
            )
            .unwrap();
            assert!(
                crate::ai::history::persist_context_snapshot_from_basis(
                    &app.session_history_file,
                    &rebuilt.messages,
                    &basis.expect("SQLite rebuild must have a snapshot basis"),
                )
                .unwrap()
            );
            let mut messages = crate::ai::history::build_context_history(
                0,
                &app.session_history_file,
                32_000,
                8,
                2_000,
                None,
                None,
            )
            .unwrap();
            assert_eq!(messages, rebuilt.messages);
            messages.push(message("user", "Follow-up question"));
            for (enable_thinking, tools_enabled) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let core = prepare_projection_core_with_thinking(
                    &app,
                    model,
                    &messages,
                    tools_enabled,
                    None,
                    async |_: &[Message]| enable_thinking,
                )
                .now_or_never()
                .expect("the fixture resolves thinking locally");
                let mut projection = request_projection_from_core(core, &app, model, tools_enabled);
                let endpoint = projection.endpoint.clone();
                let (mut body, _, _) = projection.measure(&app, model, false, None);
                let wire: Value =
                    serde_json::from_slice(&super::super::protocol::build_http_body_for_request(
                        model, &endpoint, &mut body,
                    ))
                    .unwrap();
                let thinking = if enable_thinking {
                    "enabled"
                } else {
                    "disabled"
                };
                assert_eq!(wire["thinking"]["type"], thinking);
                if tools_enabled {
                    assert_eq!(wire["tools"][0]["function"]["name"], "budget_fixture");
                } else {
                    assert!(wire.get("tools").is_none());
                }
                let answer = &wire["messages"][1];
                assert_eq!(answer["content"], "First answer");
                assert!(answer.get("tool_calls").is_none());
                if enable_thinking && tools_enabled {
                    replayed.push(answer["reasoning_content"].clone());
                } else {
                    assert!(answer.get("reasoning_content").is_none());
                }
            }
        }
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(replayed, vec![json!(REASONING), json!(REASONING)]);
    }

    #[test]
    fn long_deepseek_answer_reasoning_preserves_visible_history() {
        use crate::ai::history::{
            append_history_with_reasoning_source_for_test, build_context_history_with_outcome,
            messages_total_chars_pub,
        };
        use crate::ai::request_protocol::RequestProtocolDialect;

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let deepseek = official_deepseek_model();
        let anthropic = &crate::ai::model_names::all()
            .iter()
            .find(|entry| {
                entry.request_protocol == Some(RequestProtocolDialect::Messages)
                    && entry.enable_thinking
                    && entry.tools_default_enabled
            })
            .expect("registry must contain a Messages thinking model with tools")
            .key;
        let mut app = app();
        app.cli.thinking_disabled_override = false;
        let root =
            std::env::temp_dir().join(format!("deepseek-answer-budget-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        app.session_history_file = root.join("history.sqlite");

        let mut visible = Vec::new();
        let question_details = "detail ".repeat(40);
        let answer_details = "explanation ".repeat(50);
        for turn in 0..5 {
            visible.push(message("user", &format!("Question {turn} {question_details}")));
            visible.push(message("assistant", &format!("Answer {turn} {answer_details}")));
        }
        let mut canonical = visible.clone();
        let reasoning = "Exact hidden answer reasoning.\n".repeat(1_000);
        canonical.last_mut().unwrap().reasoning_content = Some(reasoning.clone());
        append_history_with_reasoning_source_for_test(
            &app.session_history_file,
            &canonical,
            deepseek,
        )
        .unwrap();

        let max_chars = 6_000;
        let visible_chars = messages_total_chars_pub(&visible);
        assert!(visible_chars < max_chars && reasoning.chars().count() > max_chars);
        let rebuilt = build_context_history_with_outcome(
            0,
            &app.session_history_file,
            max_chars,
            8,
            0,
            Some(root.join("archives")),
            None,
        )
        .unwrap();
        assert_eq!(rebuilt.before_chars, visible_chars);
        assert_eq!(rebuilt.after_chars, visible_chars);
        assert!(rebuilt.budget_met());

        let message_text = |messages: &[Message]| {
            messages
                .iter()
                .map(|m| (m.role.clone(), m.content.clone()))
                .collect::<Vec<_>>()
        };
        let mut messages = rebuilt.messages;
        assert_eq!(message_text(&messages), message_text(&visible));

        let follow_up = message("user", "Follow-up question");
        visible.push(follow_up.clone());
        messages.push(follow_up);
        let answer_index = visible.len() - 2;
        for (model, tools_enabled, expected_reasoning) in [
            (deepseek, false, None),
            (anthropic.as_str(), true, None),
            (deepseek, true, Some(reasoning.as_str())),
        ] {
            let core = prepare_projection_core_with_thinking(
                &app,
                model,
                &messages,
                tools_enabled,
                None,
                async |_: &[Message]| true,
            )
            .now_or_never()
            .expect("the fixture resolves thinking locally");
            let baseline = normalize_messages_for_model(model, &visible);
            assert_eq!(message_text(&core.messages), message_text(&baseline));
            assert_eq!(
                core.messages[answer_index].reasoning_content.as_deref(),
                expected_reasoning
            );
            assert_eq!(
                super::super::builder::message_prompt_counts(&core.messages).chars(),
                messages_total_chars_pub(&baseline)
                    + expected_reasoning.unwrap_or_default().chars().count()
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn deferred_deepseek_answer_reasoning_preserves_previous_answer_under_compaction() {
        use crate::ai::history::{
            append_history_with_reasoning_source_for_test, build_context_history_with_outcome,
        };
        use crate::ai::types::{FunctionCall, ToolCall};

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model = official_deepseek_model();
        let mut app = app();
        app.cli.thinking_disabled_override = false;
        let root = std::env::temp_dir().join(format!("deepseek-compact-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        // The shorter tool narration can absorb the overage. Without dialogue
        // protection, truncation instead chooses the larger visible answer.
        let mut narration = message("assistant", &"Interim note. ".repeat(32));
        narration.tool_calls = Some(vec![ToolCall {
            id: "call_earlier".into(),
            tool_type: "function".into(),
            function: FunctionCall {
                name: "budget_fixture".into(),
                arguments: "{}".into(),
            },
        }]);
        let mut result = message("tool", "Tool result");
        result.tool_call_id = Some("call_earlier".into());
        let answer = "Final answer. ".repeat(43);
        let reasoning = "Exact hidden answer reasoning.\n".repeat(165);
        let mut previous = message("assistant", &answer);
        previous.reasoning_content = Some(reasoning.clone());
        let canonical = [
            message("system", &"p".repeat(63_000)),
            message("user", "Earlier question"),
            narration,
            result,
            message("user", "Previous question"),
            previous,
            message("user", "Follow-up question"),
        ];
        let mut outcomes = Vec::new();
        for orphaned_call in [false, true] {
            let mut rows = canonical.clone();
            if orphaned_call {
                rows[5].tool_calls.clone_from(&canonical[2].tool_calls);
            }
            app.session_history_file = root.join(format!("{orphaned_call}.sqlite"));
            append_history_with_reasoning_source_for_test(&app.session_history_file, &rows, model)
                .unwrap();

            let max_chars = 64_000;
            let rebuilt = build_context_history_with_outcome(
                0,
                &app.session_history_file,
                max_chars,
                8,
                0,
                None,
                None,
            )
            .unwrap();
            assert!(rebuilt.before_chars > max_chars);
            assert!(rebuilt.budget_met());
            assert_eq!(rebuilt.messages[2].tool_calls, canonical[2].tool_calls);
            assert_eq!(rebuilt.messages[3], canonical[3]);
            let core = prepare_projection_core_with_thinking(
                &app,
                model,
                &rebuilt.messages,
                true,
                None,
                async |_: &[Message]| true,
            )
            .now_or_never()
            .expect("the fixture resolves thinking locally");
            let previous = &core.messages[core.messages.len() - 2];
            assert_eq!(
                previous.reasoning_content.as_deref(),
                Some(reasoning.as_str())
            );
            assert_eq!(previous.content.as_str(), Some(answer.as_str()));
            outcomes.push((rebuilt.before_chars, rebuilt.after_chars, rebuilt.messages));
        }
        assert_eq!(outcomes[0], outcomes[1]);
        std::fs::remove_dir_all(root).unwrap();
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
                    let enable_thinking = decorated.enable_thinking;
                    let endpoint = decorated.endpoint.clone();
                    let (wire, mut wire_feedback, _) = decorated.measure(&app, &model, true, None);
                    let (clean, counts) = receipt_free_compaction_inputs(
                        &app,
                        &model,
                        &endpoint,
                        &messages,
                        enable_thinking,
                        &wire,
                    );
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
        let enable_thinking = decorated.enable_thinking;
        let endpoint = decorated.endpoint.clone();
        let (wire, mut feedback, _) = decorated.measure(app, model, true, None);
        let (clean, counts) =
            receipt_free_compaction_inputs(app, model, &endpoint, messages, enable_thinking, &wire);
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
                    match models::request_protocol_dialect(model, &endpoint) {
                        RequestProtocolDialect::ChatCompletions => {
                            super::protocol::completed_chat_text_choice(&json)?;
                        }
                        RequestProtocolDialect::Responses => validate_aux_responses_reply(&json)?,
                        RequestProtocolDialect::Messages => {}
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
                if should_retry_status(status)
                    && !is_quota_exhausted_error(&err)
                    && attempt < REQUEST_MAX_ATTEMPTS
                {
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

/// A 2xx transport status does not mean the model completed its response.
pub(super) fn validate_aux_responses_reply(response: &Value) -> Result<(), String> {
    if let Some(error) = response
        .get("error")
        .and_then(super::responses_stream::extract_error_message)
    {
        return Err(error);
    }
    if super::responses_stream::response_declares_incomplete(response) {
        let reason = response["incomplete_details"]["reason"]
            .as_str()
            .or_else(|| response["status"].as_str())
            .unwrap_or("unknown reason");
        return Err(format!("incomplete Responses reply: {reason}"));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct AuxStreamStatus {
    pub(super) usage: Option<(String, StreamUsage)>,
    chat_finish: Option<Result<(), String>>,
}

impl AuxStreamStatus {
    fn require_completion(
        &self,
        dialect: RequestProtocolDialect,
        terminal: bool,
    ) -> Result<(), String> {
        if dialect == RequestProtocolDialect::ChatCompletions
            && let Some(result) = &self.chat_finish
        {
            return result.clone();
        }
        if terminal || dialect == RequestProtocolDialect::Messages {
            Ok(())
        } else {
            Err(format!(
                "{dialect:?} stream ended without a completion marker"
            ))
        }
    }
}

/// A completed response or an explicit SSE done marker ends the stream; EOF alone does not.
pub(super) fn apply_aux_stream_payload(
    payload: &str,
    event_type: Option<&str>,
    content: &mut String,
    state: &mut AuxStreamStatus,
) -> Result<bool, String> {
    use super::{ParsedStreamPayload, ResponseTerminalStatus, responses_stream};
    let event = if let Ok(value) = serde_json::from_str::<Value>(payload) {
        // Error terminals can still be billable, including named incomplete reasons
        // which the shared parser represents as Error rather than ResponseTerminal.
        let response = value.get("response").unwrap_or(&value);
        if let Some(usage) = response
            .get("usage")
            .and_then(|v| serde_json::from_value::<StreamUsage>(v.clone()).ok())
        {
            let model = response["model"].as_str().unwrap_or_default();
            let (echoed, previous) = state.usage.get_or_insert_with(Default::default);
            if !model.is_empty() {
                model.clone_into(echoed);
            }
            previous.merge_snapshot(usage);
        }
        if let Some(err) = value
            .get("error")
            .and_then(responses_stream::extract_error_message)
        {
            return Err(err);
        }
        if let Some(reason) = value
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && !matches!(state.chat_finish, Some(Err(_)))
        {
            state.chat_finish = Some(require_chat_text_stop(reason));
        }
        let event = responses_stream::event_name(event_type, &value)
            .and_then(|name| responses_stream::parse_event(name, &value));
        if event.is_none()
            && let Some(choice) = value.pointer("/choices/0")
        {
            let (delta, _) = super::types::chat_content_channels(&choice["delta"]);
            if !delta.is_empty() {
                content.push_str(&delta);
            } else if let Some(message) = choice.get("message") {
                // Gateways use `message` for both cumulative snapshots and fragments.
                // Extend a known prefix, ignore stale prefixes, otherwise keep both.
                let (text, _) = super::types::chat_content_channels(message);
                if let Some(suffix) = text.strip_prefix(content.as_str()) {
                    content.push_str(suffix);
                } else if !content.starts_with(&text) {
                    content.push_str(&text);
                }
            }
        }
        event
    } else {
        responses_stream::non_json_control(event_type, payload)
    };
    match event {
        Some(ParsedStreamPayload::Done) => return Ok(true),
        Some(ParsedStreamPayload::Error(err)) => return Err(err),
        Some(ParsedStreamPayload::ResponseTerminal {
            status,
            server_text,
            ..
        }) => {
            if matches!(status, ResponseTerminalStatus::Incomplete) {
                return Err("incomplete Responses stream".into());
            }
            if !server_text.is_empty() {
                *content = server_text;
            }
            return Ok(true);
        }
        Some(ParsedStreamPayload::Chunk(chunk)) => {
            if let Some(choice) = chunk.choices.first() {
                content.push_str(&choice.delta.content);
            }
        }
        Some(ParsedStreamPayload::SnapshotChunk(chunk)) if content.is_empty() => {
            if let Some(choice) = chunk.choices.first() {
                content.push_str(&choice.delta.content);
            }
        }
        // Aux requests have no live preview. Ignore part.added replays: the
        // following deltas or a completed snapshot supply the visible text.
        _ => {}
    }
    Ok(false)
}

fn apply_aux_stream_tail(
    buffer: &[u8],
    mut data: String,
    mut event_type: Option<String>,
    content: &mut String,
    state: &mut AuxStreamStatus,
) -> Result<bool, String> {
    let line = String::from_utf8_lossy(buffer);
    let line = line.trim_end_matches(['\r', '\n']);
    if let Some(name) = line.strip_prefix("event:") {
        event_type = Some(name.trim_start().to_string());
    } else if let Some(payload) = line.strip_prefix("data:") {
        if !data.is_empty() {
            data.push('\n');
        }
        data.push_str(payload.strip_prefix(' ').unwrap_or(payload));
    }
    apply_aux_stream_payload(&data, event_type.as_deref(), content, state)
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
                    if should_retry_status(status)
                        && !is_quota_exhausted_error(&err)
                        && attempt < retry_policy.max_attempts
                    {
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
        let mut state = AuxStreamStatus::default();
        let mut finish_deadline = None;
        let mut clean_eof = false;
        let t0 = std::time::Instant::now();
        let dialect = models::request_protocol_dialect(model, &endpoint);
        let mut terminal = Ok(false);
        'stream: loop {
            enum AuxChunkWait<T> {
                Ready(T),
                TimedOut,
                Cancelled,
            }
            let now = tokio::time::Instant::now();
            let deadline = if dialect == RequestProtocolDialect::ChatCompletions
                && state.chat_finish.is_some()
            {
                *finish_deadline
                    .get_or_insert_with(|| now + Duration::from_millis(FINISH_REASON_GRACE_MS))
            } else {
                now + Duration::from_secs(STREAM_RESPONSE_HEADER_TIMEOUT_SECS)
            };
            let chunk = match tokio::select! {
                result = response.chunk() => AuxChunkWait::Ready(result),
                _ = wait_for_app_request_interrupt(app) => AuxChunkWait::Cancelled,
                _ = tokio::time::sleep_until(deadline) => {
                    AuxChunkWait::TimedOut
                }
            } {
                AuxChunkWait::Ready(Ok(Some(bytes))) => bytes,
                AuxChunkWait::Ready(Ok(None)) => {
                    clean_eof = true;
                    break;
                }
                AuxChunkWait::Ready(Err(_)) => break,
                AuxChunkWait::TimedOut => {
                    idle_timed_out = finish_deadline.is_none();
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
                    terminal = apply_aux_stream_payload(
                        &sse_event_data,
                        sse_event_type.as_deref(),
                        &mut content,
                        &mut state,
                    );
                    sse_event_data.clear();
                    sse_event_type = None;
                    if !matches!(terminal, Ok(false)) {
                        break 'stream;
                    }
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
        // After a confirmed Chat finish, the socket may stall or reset before
        // sending the trailing usage event's blank line. A tail on its own
        // must never authorize completion of an interrupted response.
        let flush_tail = matches!(terminal, Ok(false))
            && (clean_eof
                || (dialect == RequestProtocolDialect::ChatCompletions
                    && state.chat_finish.is_some()));
        if flush_tail {
            terminal = apply_aux_stream_tail(
                &buffer,
                sse_event_data,
                sse_event_type,
                &mut content,
                &mut state,
            );
        }

        // AIOS: charge this streaming auxiliary request's usage to the kernel `/dev/llm`, same as the main path.
        if let Some((echoed_model, usage)) = state.usage.take() {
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

        let completed = terminal?;
        if !completed
            && state.chat_finish.is_none()
            && idle_timed_out
            && content.is_empty()
            && attempt < REQUEST_MAX_ATTEMPTS
        {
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
        state.require_completion(dialect, completed)?;
        return Ok(content);
    }
}

#[cfg(test)]
mod chat_completion_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_aux_requires_confirmation_and_charges_trailing_usage() {
        let dialect = RequestProtocolDialect::ChatCompletions;
        for reason in [
            None,
            Some("stop"),
            Some("length"),
            Some("content_filter"),
            Some("tool_calls"),
        ] {
            let mut state = AuxStreamStatus::default();
            let mut content = String::new();
            apply_aux_stream_payload(
                r#"{"choices":[{"delta":{"refusal":"decl"}}]}"#,
                None,
                &mut content,
                &mut state,
            )
            .unwrap();
            if matches!(reason, Some("length" | "content_filter")) {
                apply_aux_stream_payload(
                    r#"{"choices":[{"finish_reason":"stop"}]}"#,
                    None,
                    &mut content,
                    &mut state,
                )
                .unwrap();
            }
            let payload = json!({"model":"billed", "choices":[{"message":{"content":null, "refusal":"declined"}, "finish_reason":reason}], "usage":{"prompt_tokens":80,"completion_tokens":10,"total_tokens":90}});
            assert!(
                !apply_aux_stream_payload(&payload.to_string(), None, &mut content, &mut state)
                    .unwrap()
            );
            assert_eq!(content, "declined");
            assert_eq!(
                state.require_completion(dialect, false).is_ok(),
                reason == Some("stop")
            );
            if reason.is_some() {
                apply_aux_stream_payload(
                    r#"{"choices":[{"finish_reason":"stop"}]}"#,
                    None,
                    &mut content,
                    &mut state,
                )
                .unwrap();
            }
            apply_aux_stream_payload(
                r#"{"choices":[],"usage":{"total_tokens":100}}"#,
                None,
                &mut content,
                &mut state,
            )
            .unwrap();
            let terminal =
                apply_aux_stream_payload("[DONE]", None, &mut content, &mut state).unwrap();
            assert!(terminal);
            assert_eq!(
                state.require_completion(dialect, terminal).is_ok(),
                reason.is_none() || reason == Some("stop")
            );
            let (model, usage) = state.usage.unwrap();
            assert_eq!(model, "billed");
            assert_eq!(
                (
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.total_tokens
                ),
                (80, 20, 100)
            );
        }
    }

    #[test]
    fn chat_aux_recovers_complete_usage_from_unterminated_tail() {
        let usage =
            r#"{"model":"billed","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":2}}"#;
        for (buffer, data) in [
            (format!("data: {usage}"), String::new()),
            (String::new(), usage.into()),
        ] {
            let mut state = AuxStreamStatus::default();
            let mut content = String::new();
            apply_aux_stream_tail(buffer.as_bytes(), data, None, &mut content, &mut state).unwrap();
            let (model, usage) = state.usage.unwrap();
            assert_eq!(model, "billed");
            assert_eq!((usage.prompt_tokens, usage.completion_tokens), (9, 2));
            assert!(content.is_empty());
        }
    }

    #[test]
    fn chat_aux_message_fragments_do_not_replace_accumulated_text() {
        let mut state = AuxStreamStatus::default();
        let mut content = String::new();
        for (key, text, expected) in [
            ("delta", "Hi", "Hi"),
            ("message", "Hi🙂", "Hi🙂"),
            ("message", "Hi", "Hi🙂"),
            ("message", " there", "Hi🙂 there"),
            ("message", "Hi🙂 there", "Hi🙂 there"),
            ("delta", "!", "Hi🙂 there!"),
            ("delta", "!", "Hi🙂 there!!"),
        ] {
            let payload = json!({"choices":[{(key):{"content":text}}]});
            apply_aux_stream_payload(&payload.to_string(), None, &mut content, &mut state).unwrap();
            assert_eq!(content, expected);
        }
    }

    #[tokio::test]
    async fn chat_aux_http_distinguishes_eof_from_a_finish_on_an_open_socket() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model = "aux-loopback-chat-fixture";
        let mut app = crate::ai::middleware::test_util::test_app();
        app.client = Client::builder().no_proxy().build().unwrap();
        let length = r#"data: {"choices":[{"finish_reason":"length"}]}"#;
        let filter = "data: {\"choices\":[{\"finish_reason\":\"content_filter\"}]}\n";
        for (finish, hold_open, short_body, tail, expected) in [
            ("", false, false, "", Err("completion marker")),
            ("stop", true, false, "", Ok("answer")),
            ("content_filter", true, false, "", Err("content_filter")),
            ("stop", true, false, length, Err("length")),
            ("stop", false, true, filter, Err("content_filter")),
            ("", false, true, "data: [DONE]", Err("completion marker")),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            app.config.endpoint = format!(
                "http://{}/v1/chat/completions",
                listener.local_addr().unwrap()
            );
            assert_eq!(endpoint_for_request_model(&app, model), app.config.endpoint);
            let (close, closed) = tokio::sync::oneshot::channel();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                socket.read(&mut [0; 4096]).await.unwrap();
                let frame = json!({"choices":[{"delta":{"content":"answer"},"finish_reason":finish}],"usage":{"prompt_tokens":4,"completion_tokens":2}});
                let body = format!("data: {frame}\n\n{tail}");
                // A short Content-Length body makes reqwest report a read error, not EOF.
                let length = if short_body {
                    format!("Content-Length: {}\r\n", body.len() + 1)
                } else {
                    String::new()
                };
                socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{length}Connection: close\r\n\r\n{body}").as_bytes()).await.unwrap();
                if hold_open {
                    let _ = closed.await;
                }
            });
            let result = tokio::time::timeout(
                Duration::from_secs(4),
                do_request_text_streaming(&app, model, &[json!({"role":"user","content":"hi"})]),
            )
            .await
            .expect("finish must not wait for the socket to close");
            let _ = close.send(());
            server.await.unwrap();
            match expected {
                Ok(text) => assert_eq!(result.unwrap(), text),
                Err(reason) => {
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains(reason), "expected {reason}, got {error}");
                }
            }
        }
    }

    #[test]
    fn chat_aux_json_accepts_complete_messages_and_only_returns_visible_parts() {
        let message = json!({"content":[{"type":"reasoning_text","text":"private"}, {"type":"text","text":"answer"}, {"type":"output_text","output_text":"!"}], "refusal":"declined"});
        for (reason, accepts_text) in [
            (None, true),
            (Some(Value::Null), true),
            (Some(json!("stop")), true),
            (Some(json!("length")), false),
            (Some(json!("content_filter")), false),
            (Some(json!("tool_calls")), false),
        ] {
            let mut choice = json!({"message":message});
            if let Some(reason) = reason {
                choice["finish_reason"] = reason;
            }
            for response in [
                json!({"choices":[choice]}),
                json!({"output":{"choices":[choice]}}),
            ] {
                assert_eq!(
                    super::super::protocol::completed_chat_text_choice(&response).is_ok(),
                    accepts_text
                );
                assert_eq!(
                    super::super::extract_response_text(&response).as_deref(),
                    accepts_text.then_some("answer!declined")
                );
            }
        }
        let visible = json!({"role":"assistant","content":"answer"});
        for reply in [
            json!({"choices":[]}),
            json!({"choices":[{"message":visible,"finish_reason":7}]}),
            json!({"choices":[{"message":visible,"finish_reason":""}]}),
            json!({"choices":[{"message":{"content":null},"finish_reason":null}]}),
            json!({"object":"chat.completion.chunk","choices":[{"message":visible,"finish_reason":null}]}),
            json!({"choices":[{"delta":visible}]}),
            json!({"object":"chat.completion.chunk","choices":[{"message":visible}]}),
            json!({"choices":[{"message":{"role":"user","content":"answer"}}]}),
            json!({"choices":[{"message":{"content":[{"type":"reasoning_text","text":"private"}]}}]}),
            json!({"choices":[{"message":{"content":"answer","tool_calls":[{}]}}]}),
            json!({"choices":[{"message":{"content":"answer","function_call":{}}}]}),
            json!({"status":"incomplete","choices":[{"message":visible}]}),
            json!({"incomplete_details":{"reason":"length"},"choices":[{"message":visible}]}),
            json!({"error":{"message":"failed"},"choices":[{"message":visible}]}),
        ] {
            for response in [reply.clone(), json!({"output":reply})] {
                assert!(
                    super::super::protocol::completed_chat_text_choice(&response).is_err(),
                    "{response}"
                );
                assert!(
                    super::super::extract_response_text(&response).is_none(),
                    "{response}"
                );
            }
        }
        let refusal = json!({"choices":[{"finish_reason":null,"message":{"content":null,"refusal":"declined"}}]});
        assert_eq!(
            super::super::extract_response_text(&refusal).as_deref(),
            Some("declined")
        );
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
    use super::{should_retry_status_in_ladder, should_stop_hedged_launches};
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

    #[test]
    fn quota_exhausted_429_skips_ladder_and_hedged_resend() {
        let quota_body = r#"{"error":{"code":"AccountQuotaExceeded","message":"You have exceeded the 5-hour usage quota."}}"#;
        assert!(!should_retry_status_in_ladder(
            StatusCode::TOO_MANY_REQUESTS,
            quota_body,
            false,
            1,
            32
        ));
        assert!(should_stop_hedged_launches(StatusCode::TOO_MANY_REQUESTS));
        assert!(!should_stop_hedged_launches(StatusCode::BAD_GATEWAY));
        // A transient 429 stays on the regular retry ladder.
        assert!(should_retry_status_in_ladder(
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"message":"Rate limit exceeded"}}"#,
            false,
            1,
            32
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

#[cfg(test)]
mod hedged_backup_tests {
    use super::hedged_max_sends_for_endpoint;

    #[test]
    fn local_endpoints_disable_hedged_backup() {
        let local = [
            "http://localhost:11434/v1/chat/completions",
            "http://127.0.0.1:11434/v1/chat/completions",
            "http://0.0.0.0:11434/v1/chat/completions",
            "http://[::1]:11434/v1/chat/completions",
        ];
        for endpoint in local {
            assert_eq!(hedged_max_sends_for_endpoint(3, endpoint), 1, "{endpoint}");
        }
        assert_eq!(
            hedged_max_sends_for_endpoint(3, "https://api.example.com/v1/chat/completions"),
            3
        );
        assert_eq!(
            hedged_max_sends_for_endpoint(0, "https://api.example.com/v1/chat/completions"),
            1
        );
    }
}
