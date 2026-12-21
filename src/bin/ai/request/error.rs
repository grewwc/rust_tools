//! Request error types, retry policy, and request configuration helpers.
//!
//! Contains:
//! - `RequestError` / `RequestErrorKind`: unified request error types
//! - `RequestRetryPolicy`: retry count / timeout / hedging policy
//! - Retry helpers: `sleep_with_cancel` / `retry_delay`
//! - Model error classification: `is_transient_error` / `should_temporarily_disable_model` / `should_try_model_fallback`
//! - Request configuration helpers: `endpoint_for_request_model` / `api_key_for_request_model` / `apply_request_auth`

use std::fmt;
use std::time::Duration;

use reqwest::StatusCode;

use crate::ai::config_schema::AiConfig;
use crate::ai::models;
use crate::ai::types::{App, AppConfig};
use crate::commonw::configw;

#[derive(Debug)]
pub(crate) enum RequestErrorKind {
    Cancelled,
    ResponseHeaderTimeout,
    Network,
    Status(StatusCode),
}

#[derive(Debug)]
pub(crate) struct RequestError {
    pub(crate) kind: RequestErrorKind,
    pub(crate) message: String,
    /// Server-suggested retry wait duration for 429 responses (already clamped
    /// in `parse_retry_after`). Read by upper-layer key rotation / backoff
    /// logic; `None` for other errors.
    pub(crate) retry_after: Option<Duration>,
}

impl RequestError {
    pub(crate) fn network(err: reqwest::Error) -> Self {
        Self {
            kind: RequestErrorKind::Network,
            message: err.to_string(),
            retry_after: None,
        }
    }

    pub(crate) fn cancelled(message: impl Into<String>) -> Self {
        Self {
            kind: RequestErrorKind::Cancelled,
            message: message.into(),
            retry_after: None,
        }
    }

    pub(crate) fn response_header_timeout(timeout_secs: u64) -> Self {
        Self {
            kind: RequestErrorKind::ResponseHeaderTimeout,
            message: format!(
                "request timed out waiting for response headers after {timeout_secs} seconds"
            ),
            retry_after: None,
        }
    }

    pub(crate) fn status(status: StatusCode, body: String) -> Self {
        Self {
            kind: RequestErrorKind::Status(status),
            message: if body.trim().is_empty() {
                format!("request failed: {}", status)
            } else {
                format!("request failed: {} {}", status, body)
            },
            retry_after: None,
        }
    }

    /// Whether this is a 429 (quota / rate-limit) error.
    pub(crate) fn is_rate_limited(&self) -> bool {
        matches!(self.kind, RequestErrorKind::Status(status) if status.as_u16() == 429)
    }
}

impl fmt::Display for RequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for RequestError {}

pub(crate) const REQUEST_MAX_ATTEMPTS: usize = 12;
/// Retry transient 429 rate limits up to 32 rounds. Durable quota exhaustion
/// (for example `AccountQuotaExceeded` / usage quota) fails fast instead.
pub(crate) const REQUEST_MAX_ATTEMPTS_429: usize = 32;
pub(crate) const REQUEST_RETRY_BASE_MS: u64 = 500;
pub(crate) const REQUEST_RETRY_MAX_MS: u64 = 16000;
/// Backoff starting value for a transient 429 rate limit. When every key
/// returns a retryable 429, wait 4 seconds before the first retry instead of
/// the generic 0.5s backoff — short rate-limit windows usually need a moment
/// to refresh, and starting too short just burns request attempts.
pub(crate) const REQUEST_RETRY_429_BASE_MS: u64 = 4_000;
/// Upper bound for a single 429 (quota exceeded) backoff wait. Servers may
/// return an enormous value in `Retry-After` (seconds until the next quota
/// window, possibly tens of thousands); sleeping as-is would stall the process
/// for a long time. Clamp to this bound and yield quickly via key rotation.
pub(crate) const REQUEST_RETRY_429_MAX_MS: u64 = 10_000;
/// Timeout for a streaming request to receive the response headers.
///
/// The main `app.client` only keeps `connect_timeout` (no overall
/// `.timeout()`, which would kill long streaming body reads). But
/// `connect_timeout` only covers the TCP/TLS handshake, not the case where the
/// connection is established and the server is slow to return response headers
/// — then `.send().await` blocks forever with 0 CPU usage, appearing as a hung
/// agent. So streaming `send()` gets its own header-wait timeout as a backstop.
pub(crate) const STREAM_RESPONSE_HEADER_TIMEOUT_SECS: u64 = 90;
/// Sub-agent auto model selection has a fallback backstop and should yield
/// quickly when the preferred model is slow to respond. Explicitly specified
/// models do not use the AUTO_MODEL_FALLBACK scope and keep normal retry policy.
pub(crate) const AUTO_SUBAGENT_RESPONSE_HEADER_TIMEOUT_SECS: u64 = 30;
pub(crate) const AUTO_SUBAGENT_REQUEST_MAX_ATTEMPTS: usize = 1;
pub(crate) const DEFAULT_AUTO_THINKING_THRESHOLD: f64 = 0.7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RequestRetryPolicy {
    pub(crate) max_attempts: usize,
    pub(crate) max_attempts_429: usize,
    pub(crate) header_timeout_secs: u64,
    /// Maximum number of sends, including the primary. After dispatching all
    /// backups, the transport waits for pending responses under the outer
    /// `header_timeout_secs` backstop.
    pub(crate) hedged_max_sends: usize,
}

impl RequestRetryPolicy {
    /// Hedged backup trigger threshold: if the primary request receives no
    /// response headers within this window, an identical backup request is
    /// issued concurrently; the two race and the loser is dropped.
    /// Set to header_timeout / 9, clamped to [3, 15] seconds.
    ///
    /// This way, occasional server-side long tails (connection established but
    /// response headers slow to arrive) do not wait the full 90s before
    /// retrying — a new request is issued automatically at ~10s, significantly
    /// reducing tail latency.
    pub(crate) fn hedged_backup_after_secs(&self) -> u64 {
        (self.header_timeout_secs / 9).clamp(3, 15)
    }

    /// Maximum number of concurrent sends, including the primary.
    pub(crate) fn hedged_max_sends(&self) -> usize {
        self.hedged_max_sends
    }
}

pub(crate) fn request_retry_policy(auto_model_fallback: bool) -> RequestRetryPolicy {
    if auto_model_fallback {
        RequestRetryPolicy {
            max_attempts: AUTO_SUBAGENT_REQUEST_MAX_ATTEMPTS,
            max_attempts_429: AUTO_SUBAGENT_REQUEST_MAX_ATTEMPTS,
            header_timeout_secs: AUTO_SUBAGENT_RESPONSE_HEADER_TIMEOUT_SECS,
            // The auto-selection model fallback is already a backup request.
            // Sending a hedged backup 3 seconds later would duplicate the same
            // sub-agent inference, causing repeated scheduling and extra cost.
            hedged_max_sends: 1,
        }
    } else {
        RequestRetryPolicy {
            max_attempts: REQUEST_MAX_ATTEMPTS,
            max_attempts_429: REQUEST_MAX_ATTEMPTS_429,
            header_timeout_secs: STREAM_RESPONSE_HEADER_TIMEOUT_SECS,
            hedged_max_sends: 3, // primary request: 1 primary + 2 backup
        }
    }
}

pub(crate) fn request_retry_policy_for_current_context() -> RequestRetryPolicy {
    request_retry_policy(crate::ai::driver::runtime_ctx::auto_model_fallback_spec().is_some())
}

pub(crate) fn config_bool_is_true(value: Option<String>) -> bool {
    value
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
}

pub(crate) fn config_forces_thinking() -> bool {
    let cfg = configw::get_all_config();
    config_bool_is_true(cfg.get_opt(AiConfig::MODEL_THINKING))
}

/// Resolve the endpoint through `models::endpoint_for_model`, using the model's
/// registry endpoint or adapter default. `app.config.endpoint` is a fixture
/// fallback for unregistered models, keeping request and wire-dialect routing aligned.
pub(crate) fn endpoint_for_request_model(app: &App, model: &str) -> String {
    models::endpoint_for_model(model, &app.config.endpoint)
}

pub(crate) fn api_key_for_request_model(app: &App, model: &str) -> String {
    models::api_key_for_model(model, &app.config.api_key)
}

pub(crate) fn apply_request_auth(
    builder: reqwest::RequestBuilder,
    endpoint: &str,
    api_key: &str,
    session_id: &str,
) -> reqwest::RequestBuilder {
    let builder = if api_key.trim().is_empty() && models::endpoint_supports_anonymous_auth(endpoint)
    {
        builder
    } else if is_messages_endpoint(endpoint) {
        // Anthropic Messages wire authenticates via `x-api-key` (plus the API
        // version header); the OpenCode Zen gateway rejects Bearer auth on
        // `/v1/messages` with 401.
        builder
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
    } else {
        builder.bearer_auth(api_key)
    };
    apply_opencode_session_header(builder, endpoint, session_id)
}

/// `true` when `endpoint` targets an Anthropic Messages API route
/// (`/v1/messages` suffix), matching the dialect inference in
/// `RequestProtocolDialect::infer_from_endpoint`.
fn is_messages_endpoint(endpoint: &str) -> bool {
    endpoint.trim_end_matches('/').ends_with("/v1/messages")
}

/// Attaches the `x-opencode-session` request header for OpenCode gateway traffic.
///
/// OpenCode requires clients to send a stable per-conversation session identifier in
/// this header so it can attribute traffic and optimize prompt caching. The header is
/// only added when the endpoint belongs to the OpenCode gateway (`opencode.ai` or one
/// of its subdomains, matched on the parsed host); other providers never see it. The
/// value is the current aios session id, stable across the whole conversation. Requests
/// with an empty session id pass through untouched.
pub(crate) fn apply_opencode_session_header(
    builder: reqwest::RequestBuilder,
    endpoint: &str,
    session_id: &str,
) -> reqwest::RequestBuilder {
    let session_id = session_id.trim();
    if session_id.is_empty() || !is_opencode_gateway_endpoint(endpoint) {
        return builder;
    }
    builder.header("x-opencode-session", session_id)
}

/// Returns `true` when `endpoint` points at the OpenCode gateway: its parsed URL host
/// is exactly `opencode.ai` or a subdomain of it (`*.opencode.ai`).
///
/// Matching on the parsed host (instead of substring search) keeps the header off
/// look-alike endpoints such as `https://proxy.example.com/opencode.ai/v1` or
/// `https://opencode.ai.evil.example/v1`, whose hosts are not controlled by the
/// OpenCode gateway. Endpoints that fail to parse as a URL with a host (empty string,
/// no scheme, no host) are treated as non-OpenCode rather than guessed from the text.
pub(super) fn is_opencode_gateway_endpoint(endpoint: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(endpoint.trim()) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    // `url` keeps a trailing dot when the host is an FQDN (e.g. `opencode.ai.`); strip
    // it so the apex still matches. Host names are case-insensitive.
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    host == "opencode.ai" || host.ends_with(".opencode.ai")
}

pub(crate) fn should_retry_status(status: StatusCode) -> bool {
    status.as_u16() == 429 || status.is_server_error()
}

/// Decides whether an HTTP status code + response body is worth retrying.
/// On top of `should_retry_status`, additionally covers 400 + body containing
/// "upstream" — relay/compat layers wrap upstream transient failures (upstream
/// RPC errors, internal exceptions) into 400s; these are actually transient
/// and recoverable by retry. Keeps the "upstream" detection consistent with
/// `is_retryable_stream_error`. Durable quota exhaustion arrives as 429 with
/// account/usage quota wording and cannot recover by resending, so it fails
/// fast instead of cycling the retry ladders.
pub(crate) fn is_retryable_status_with_body(status: StatusCode, body: &str) -> bool {
    if status == StatusCode::TOO_MANY_REQUESTS && is_quota_exhausted_message(body) {
        return false;
    }
    if should_retry_status(status) {
        return true;
    }
    status.as_u16() == 400 && body.to_ascii_lowercase().contains("upstream")
}

/// Whether a 429 response/error reports exhausted account or usage quota
/// (for example OpenCode's `AccountQuotaExceeded` five-hour usage quota)
/// rather than a short-lived rate-limit window. Only durable quota wording is
/// matched so transient per-minute quota/rate limits keep their retry path.
pub(crate) fn is_quota_exhausted_message(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("accountquotaexceeded")
        || lower.contains("insufficient_quota")
        || lower.contains("insufficient quota")
        || lower.contains("exceeded your current quota")
        || lower.contains("usage quota")
        || lower.contains("quota exhausted")
        || lower.contains("quota_exhausted")
        || lower.contains("billing")
}

/// Whether a 429 error is durable quota exhaustion that must not be retried.
pub(crate) fn is_quota_exhausted_error(err: &RequestError) -> bool {
    err.is_rate_limited() && is_quota_exhausted_message(&err.message)
}

pub(crate) fn is_retryable_reqwest_error(err: &reqwest::Error) -> bool {
    err.is_timeout() || err.is_connect() || err.is_request()
}

pub(crate) fn retry_delay(attempt: usize) -> Duration {
    let shift = attempt.saturating_sub(1).min(4) as u32;
    let backoff = REQUEST_RETRY_BASE_MS.saturating_mul(1u64 << shift);
    Duration::from_millis(backoff.min(REQUEST_RETRY_MAX_MS))
}

/// 429-specific backoff: base 4s, exponentially increasing up to
/// `REQUEST_RETRY_MAX_MS` (16s). Shares the upper bound with the generic
/// `retry_delay` but starts higher, fitting the quota-window refresh scenario.
pub(crate) fn retry_delay_429(attempt: usize) -> Duration {
    let shift = attempt.saturating_sub(1).min(4) as u32;
    let backoff = REQUEST_RETRY_429_BASE_MS.saturating_mul(1u64 << shift);
    Duration::from_millis(backoff.min(REQUEST_RETRY_MAX_MS))
}

/// Parses the HTTP `Retry-After` response header and returns the suggested
/// wait duration. Supports the seconds format (`120`); HTTP-date format is not
/// supported yet. The return value is clamped to `REQUEST_RETRY_429_MAX_MS` so
/// an oversized server value cannot put the process to sleep indefinitely.
pub(crate) fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let val = headers.get(reqwest::header::RETRY_AFTER)?;
    let s = val.to_str().ok()?;
    if let Ok(secs) = s.trim().parse::<u64>() {
        let capped = secs.saturating_mul(1000).min(REQUEST_RETRY_429_MAX_MS);
        return Some(Duration::from_millis(capped));
    }
    None
}

pub(crate) fn should_abort_retry_wait(app: &App) -> bool {
    app.shutdown.load(std::sync::atomic::Ordering::Relaxed)
        || app.cancel_stream.load(std::sync::atomic::Ordering::Relaxed)
        || crate::ai::driver::signal::request_interrupt_ready()
}

pub(crate) async fn sleep_with_cancel(app: &App, delay: Duration) -> bool {
    if should_abort_retry_wait(app) {
        return true;
    }

    tokio::select! {
        _ = tokio::time::sleep(delay) => should_abort_retry_wait(app),
        _ = crate::ai::driver::signal::wait_for_interrupt_sources(None, None, Some(app.cancel_stream.as_ref())) => true,
    }
}

pub(crate) fn clear_stale_request_interrupt_before_request(app: &App) {
    // A stale interrupt signal from the previous turn (without an explicit
    // cancel/shutdown in progress) would short-circuit this network retry as
    // canceled at attempt 1.
    if !app.shutdown.load(std::sync::atomic::Ordering::Relaxed)
        && !app.cancel_stream.load(std::sync::atomic::Ordering::Relaxed)
        && crate::ai::driver::signal::request_interrupt_ready()
    {
        crate::ai::driver::signal::clear_request_interrupt();
    }
}

pub(crate) fn control_model_for_aux_tasks(app: &App) -> String {
    control_model_for_aux_tasks_from(&app.config, &app.current_model)
}

/// [`control_model_for_aux_tasks`] for callers with no `App`: the configured
/// intent/control model wins, otherwise the model the turn ran with. The serve
/// daemon needs this for its post-turn title task, which runs after the turn
/// child (and with it the `App`) is gone.
pub(crate) fn control_model_for_aux_tasks_from(config: &AppConfig, current_model: &str) -> String {
    config
        .intent_model
        .as_deref()
        .filter(|v| !v.trim().is_empty())
        .map(models::determine_model)
        .unwrap_or_else(|| current_model.trim().to_string())
}

pub(crate) fn is_transient_error(err: &RequestError) -> bool {
    match err.kind {
        RequestErrorKind::Cancelled | RequestErrorKind::ResponseHeaderTimeout => false,
        RequestErrorKind::Network => true,
        RequestErrorKind::Status(status) => is_retryable_status_with_body(status, &err.message),
    }
}

/// Whether the transport may resend the identical request after this failure.
///
/// Network failures and response-header timeouts are transient transfer
/// failures: the server either refused the exchange or was too slow to start
/// the response. The per-key retry ladder backs off between attempts, so a
/// provider hiccup does not end the whole turn (and with it every subagent).
/// Cancellation must never be resent; HTTP statuses are handled by the status
/// retry ladder and key rotation instead.
pub(crate) fn is_retryable_transport_error(err: &RequestError) -> bool {
    matches!(
        err.kind,
        RequestErrorKind::Network | RequestErrorKind::ResponseHeaderTimeout
    )
}

pub(crate) fn should_temporarily_disable_model(err: &RequestError) -> bool {
    match err.kind {
        RequestErrorKind::Cancelled
        | RequestErrorKind::ResponseHeaderTimeout
        | RequestErrorKind::Network => false,
        RequestErrorKind::Status(status) => {
            matches!(status.as_u16(), 402 | 404 | 429) || status.is_server_error()
        }
    }
}

pub(crate) fn should_temporarily_disable_auto_selected_model(err: &RequestError) -> bool {
    if should_temporarily_disable_model(err) {
        return true;
    }
    match err.kind {
        RequestErrorKind::ResponseHeaderTimeout => true,
        RequestErrorKind::Network => {
            let message = err.message.to_ascii_lowercase();
            message.contains("timed out") || message.contains("timeout")
        }
        RequestErrorKind::Cancelled | RequestErrorKind::Status(_) => false,
    }
}

pub(crate) fn should_try_model_fallback(err: &RequestError) -> bool {
    match err.kind {
        RequestErrorKind::Cancelled => false,
        RequestErrorKind::ResponseHeaderTimeout | RequestErrorKind::Network => true,
        RequestErrorKind::Status(status) => {
            matches!(status.as_u16(), 401 | 402 | 403 | 404 | 429) || status.is_server_error()
        }
    }
}

/// Decides whether an error is a "context/input exceeds the model window" rejection.
///
/// Such errors are not transient (resending the same payload only gets
/// rejected again) and should not trigger key rotation or model switching —
/// the only meaningful remedy is **shrinking the context and retrying**. They
/// are therefore classified separately from [`is_transient_error`] /
/// [`should_try_model_fallback`] and reserved for the driver's reactive
/// compaction retry path.
///
/// Providers phrase "context too long" in all kinds of ways with inconsistent
/// status codes (OpenAI uses 400 `context_length_exceeded`, some compat layers
/// use 413 Payload Too Large, and some gateways return 400 + "maximum context
/// length" / "too many tokens" text). Match conservatively on both the status
/// code and body text: 413 counts as context overflow; 400 requires the body
/// to hit known phrasing. 429/5xx are excluded here (handled by the existing
/// transient/rotation/backoff paths).
pub(crate) fn is_context_overflow_error(err: &RequestError) -> bool {
    let RequestErrorKind::Status(status) = err.kind else {
        return false;
    };
    if status == StatusCode::PAYLOAD_TOO_LARGE {
        return true;
    }
    if status.as_u16() != 400 {
        return false;
    }
    context_overflow_body_markers(&err.message.to_ascii_lowercase())
}

/// Body-text markers (lowercased input) for "input exceeds the model window"
/// rejections; shared by [`is_context_overflow_error`] and
/// [`is_deterministic_status_error`] so the two classifiers cannot drift.
fn context_overflow_body_markers(lower_text: &str) -> bool {
    lower_text.contains("context_length_exceeded")
        || lower_text.contains("context length")
        || lower_text.contains("context window")
        || lower_text.contains("maximum context")
        || lower_text.contains("too many tokens")
        || lower_text.contains("reduce the length")
        || lower_text.contains("input is too long")
        || lower_text.contains("prompt is too long")
}

/// Whether a 400 response is a deterministic rejection: resending the
/// byte-identical payload can never succeed, so the transport retry ladder
/// must be skipped regardless of any "upstream" text the gateway wrapped
/// around the body (see `is_retryable_status_with_body` — "upstream" 400s are
/// otherwise treated as transient and laddered up to 12 attempts).
///
/// Recognized families:
/// - context-overflow rejections (same phrasing as
///   [`is_context_overflow_error`]); the only cure is shrinking the context,
///   which the driver's reactive compaction path can do as soon as the error
///   reaches it instead of after a full backoff ladder;
/// - provider validation rejections: `invalid_request_error` is the standard
///   OpenAI-compatible error type for malformed requests and is deterministic
///   for a fixed payload;
/// - cross-resource replay rejections ([`is_cross_resource_replay_rejection`]),
///   whose gateway body may carry neither marker above; only the transport's
///   replay repair, which changes the payload, can cure them.
///
/// Restricted to 400 so 429/5xx stay on the existing transient/backoff paths.
pub(crate) fn is_deterministic_status_error(status: StatusCode, body: &str) -> bool {
    if status.as_u16() != 400 {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    context_overflow_body_markers(&lower)
        || lower.contains("invalid_request_error")
        || cross_resource_replay_body_markers(&lower)
}

/// Whether a failure is the Azure "item created under a different resource"
/// rejection of a replayed Responses item.
///
/// The gateway answers HTTP 400 with the message "The requested item was
/// created under a different Azure OpenAI resource. Use the same resource that
/// created the item to access it.". Resending the identical payload can never
/// succeed, but dropping replayed items does, so the transport drops replay
/// tiers and retries.
///
/// Match the resource phrase alone. The `modelhub_err_code_-4003` code also
/// appears on "Duplicate item found" rejections and may be absent from relayed
/// responses, so it cannot identify this repair.
pub(crate) fn is_cross_resource_replay_rejection(err: &RequestError) -> bool {
    match err.kind {
        RequestErrorKind::Status(status) if status.as_u16() == 400 => {
            cross_resource_replay_body_markers(&err.message.to_ascii_lowercase())
        }
        _ => false,
    }
}

/// Body markers of [`is_cross_resource_replay_rejection`] over lowercased
/// text; shared with [`is_deterministic_status_error`] so the retry ladder and
/// the replay repair cannot drift.
fn cross_resource_replay_body_markers(lower_text: &str) -> bool {
    lower_text.contains("different azure openai resource")
}

/// Returns `true` if the error indicates an auth or quota issue with the API key
/// (401 Unauthorized, 403 Forbidden, 429 Too Many Requests),
/// which should trigger key rotation when alternative keys are available.
///
/// Extension: for other HTTP errors (e.g. 400), if the response body contains
/// account-level error signals (such as the `code:"441"` /
/// `type:"risk_control"` returned by OpenCode/Xiaomi), key rotation should
/// also be triggered to try the next available API key.
pub(crate) fn should_rotate_key(err: &RequestError) -> bool {
    match err.kind {
        RequestErrorKind::Status(status) => {
            if matches!(status.as_u16(), 401 | 403 | 429) {
                return true;
            }
            // Other HTTP statuses may carry account-level errors in the body.
            is_account_error_body(&err.message)
        }
        RequestErrorKind::Cancelled
        | RequestErrorKind::ResponseHeaderTimeout
        | RequestErrorKind::Network => false,
    }
}

/// Checks whether the error message body contains account-level error signals (e.g. code 441, type risk_control).
fn is_account_error_body(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("risk_control") || lower.contains("\"code\":\"441\"")
}

/// Returns true when a mid-stream provider error is a rate-limit/quota
/// rejection, i.e. the stream carried an in-band 429-equivalent error.
///
/// Durable quota exhaustion (for example `insufficient_quota` or
/// `AccountQuotaExceeded` / usage quota) is deliberately excluded: it also
/// arrives as a 429, but resending the request cannot fix it. Matching the bare
/// digits `429` is avoided because a context-overflow message can contain a
/// token count such as `129429`.
pub(crate) fn is_rate_limited_stream_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    if is_quota_exhausted_message(&lower) {
        return false;
    }
    lower.contains("too_many_requests")
        || lower.contains("too many requests")
        || lower.contains("rate_limit")
        || lower.contains("rate limit")
        || lower.contains("ratelimit")
        || lower.contains("quota exceeded")
        || lower.contains("throughput limit")
        || lower.contains("resource_exhausted")
        || lower.contains("resource exhausted")
        || lower.contains("throttl")
        || lower.contains("429 too many")
}

/// Decides whether an error occurring mid-stream is worth retrying.
///
/// Provider errors reported during body transfer may be transient. The driver
/// uses this classification to retry the whole request and stream within its
/// retry limits.
pub(crate) fn is_retryable_stream_error(err: &str) -> bool {
    if is_quota_exhausted_message(err) {
        return false;
    }
    let lower = err.to_ascii_lowercase();
    is_rate_limited_stream_error(err)
        || lower.contains("server_error")
        || lower.contains("cancelled")
        || lower.contains("canceled")
        || lower.contains("upstream")
        || lower.contains("rpc error")
        || lower.contains("internal")
        || lower.contains("overloaded")
        || lower.contains("timeout")
        || lower.contains("timed out")
        || lower.contains("temporarily unavailable")
        || lower.contains("try again")
        || lower.contains("connection reset")
        || lower.contains("broken pipe")
        || lower.contains("unexpected eof")
        || lower.contains("502")
        || lower.contains("503")
        || lower.contains("504")
        || lower.contains("risk_control")
        // Output-buffer pressure can abort an otherwise valid stream. Treat
        // buffer overflow/full and backpressure markers as transient transfer failures.
        || lower.contains("buffer overflow")
        || lower.contains("buffer full")
        || lower.contains("backpressure")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_overflow_matches_413_regardless_of_body() {
        let err = RequestError::status(StatusCode::PAYLOAD_TOO_LARGE, String::new());
        assert!(is_context_overflow_error(&err));
    }

    #[test]
    fn context_overflow_matches_400_with_known_phrasing() {
        for body in [
            "{\"error\":{\"code\":\"context_length_exceeded\"}}",
            "This model's maximum context length is 262144 tokens",
            "please reduce the length of the messages",
            "input is too long for requested model",
        ] {
            let err = RequestError::status(StatusCode::BAD_REQUEST, body.to_string());
            assert!(
                is_context_overflow_error(&err),
                "expected overflow classification for body: {body}"
            );
        }
    }

    #[test]
    fn context_overflow_ignores_field_specific_string_length_validation() {
        let body = r#"{"error":{"type":"invalid_request_error","param":"messages[0].name","message":"string too long"}}"#;
        let err = RequestError::status(StatusCode::BAD_REQUEST, body.to_string());
        assert!(!is_context_overflow_error(&err));
        assert!(is_deterministic_status_error(StatusCode::BAD_REQUEST, body));
    }

    #[test]
    fn context_overflow_ignores_unrelated_400_and_transient_errors() {
        let unrelated_400 = RequestError::status(
            StatusCode::BAD_REQUEST,
            "invalid tool arguments".to_string(),
        );
        assert!(!is_context_overflow_error(&unrelated_400));

        let rate_limited = RequestError::status(StatusCode::TOO_MANY_REQUESTS, String::new());
        assert!(!is_context_overflow_error(&rate_limited));

        let server_error =
            RequestError::status(StatusCode::INTERNAL_SERVER_ERROR, "upstream".to_string());
        assert!(!is_context_overflow_error(&server_error));

        let network = RequestError::cancelled("canceled");
        assert!(!is_context_overflow_error(&network));
    }

    #[test]
    fn opencode_session_header_only_for_opencode_gateway_hosts() {
        let client = reqwest::Client::new();
        let header = |endpoint: &str, session: &str| {
            apply_opencode_session_header(client.get(endpoint), endpoint, session)
                .build()
                .unwrap()
                .headers()
                .get("x-opencode-session")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string)
        };

        // OpenCode gateway: exact apex, subdomains, explicit port, mixed case.
        assert_eq!(
            header("https://opencode.ai/inference/go/v1/chat/completions", "s1"),
            Some("s1".to_string())
        );
        assert_eq!(
            header("https://api.opencode.ai/v1/chat/completions", "s2"),
            Some("s2".to_string())
        );
        assert_eq!(
            header(
                "https://opencode.ai:443/inference/go/v1/chat/completions",
                "s3"
            ),
            Some("s3".to_string())
        );
        assert_eq!(
            header("https://OPEncode.AI/inference/go/v1/chat/completions", "s4"),
            Some("s4".to_string())
        );

        // Look-alike hosts that merely contain "opencode.ai" as a substring are not
        // the OpenCode gateway and must never receive the header.
        assert_eq!(
            header("https://proxy.example.com/opencode.ai/v1", "s5"),
            None
        );
        assert_eq!(header("https://opencode.ai.evil.example/v1", "s6"), None);
        assert_eq!(header("https://notopencode.ai/v1", "s7"), None);

        // Empty session id never attaches the header, even on the real gateway.
        assert_eq!(header("https://opencode.ai/inference/go/v1", "  "), None);
    }

    #[test]
    fn opencode_gateway_endpoint_rejects_unparseable_or_hostless_inputs() {
        assert!(!is_opencode_gateway_endpoint(""));
        assert!(!is_opencode_gateway_endpoint("opencode.ai/zen/v1"));
        assert!(!is_opencode_gateway_endpoint("https:///zen/v1"));
        assert!(!is_opencode_gateway_endpoint(
            "https://opencode.ai.evil.example/v1"
        ));
        assert!(!is_opencode_gateway_endpoint("https://notopencode.ai/v1"));
        assert!(is_opencode_gateway_endpoint("https://opencode.ai./zen/v1"));
        assert!(is_opencode_gateway_endpoint("https://zen.opencode.ai/v1"));
    }

    #[test]
    fn deterministic_400_classification_skips_only_deterministic_bodies() {
        // Overflow phrasing: deterministic; reserved for reactive compaction.
        assert!(is_deterministic_status_error(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"This model's maximum context length is 262144 tokens"}}"#
        ));
        // Provider validation rejection: deterministic.
        assert!(is_deterministic_status_error(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"type":"invalid_request_error","message":"messages with role 'tool' must be a response to a preceding message with 'tool_calls'"}}"#
        ));
        // A relay can wrap an overflow rejection in
        // "upstream" wording, which `is_retryable_status_with_body` reads as
        // transient; the classifier must still call it deterministic so the
        // ladder is skipped and reactive compaction runs immediately.
        assert!(is_deterministic_status_error(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"upstream error: context_length_exceeded"}}"#
        ));
        // Relay-wrapped transient failure without deterministic markers stays
        // on the retry ladder.
        assert!(!is_deterministic_status_error(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"upstream request failed"}}"#
        ));
        // Only 400 is deterministic-classified; 5xx keeps transient handling.
        assert!(!is_deterministic_status_error(
            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
            "maximum context length exceeded"
        ));
    }

    #[test]
    fn is_cross_resource_replay_rejection_matches_the_resource_phrase() {
        // Azure rejects a replayed Responses item that was
        // created under another resource behind the same gateway.
        let cross_resource = r#"{"error":{"code":"modelhub_err_code_-4003","message":"The requested item was created under a different Azure OpenAI resource. Use the same resource that created the item to access it."}}"#;
        assert!(is_cross_resource_replay_rejection(&RequestError::status(
            StatusCode::BAD_REQUEST,
            cross_resource.to_string(),
        )));

        // Same phrase without the gateway code: a relay that wraps the inner
        // body as a string and answers with outer code `InvalidParameter` while
        // the inner `code` is null. Matching the message keeps this shape eligible
        // for replay repair.
        let relayed_null_code = r#"{"error":{"message":"{\n  \"error\": {\n    \"message\": \"The requested item was created under a different Azure OpenAI resource. Use the same resource that created the item to access it.\",\n    \"type\": \"invalid_request_error\",\n    \"param\": null,\n    \"code\": null\n  }\n}","type":"BadRequest","param":"","code":"InvalidParameter"}}"#;
        assert!(is_cross_resource_replay_rejection(&RequestError::status(
            StatusCode::BAD_REQUEST,
            relayed_null_code.to_string(),
        )));

        // The rejection stays deterministic so the replay repair runs on the
        // first answer instead of after `max_attempts` identical resends.
        assert!(is_deterministic_status_error(
            StatusCode::BAD_REQUEST,
            relayed_null_code
        ));

        // Different cause, no resource phrase: dropping replayed items cannot
        // cure it, and the phrase (not the code) is what excludes it.
        let duplicate =
            r#"{"error":{"code":"modelhub_err_code_-4003","message":"Duplicate item found"}}"#;
        assert!(!is_cross_resource_replay_rejection(&RequestError::status(
            StatusCode::BAD_REQUEST,
            duplicate.to_string(),
        )));

        // Only 400 qualifies; 5xx stays on the transient/backoff paths.
        assert!(!is_cross_resource_replay_rejection(&RequestError::status(
            StatusCode::INTERNAL_SERVER_ERROR,
            cross_resource.to_string(),
        )));

        // The rejection skips the per-key retry ladder even without an
        // `invalid_request_error` type and with relay "upstream" wording, so
        // the replay repair runs on the first answer instead of after
        // `max_attempts` identical resends.
        let relayed = r#"{"error":{"message":"upstream error: modelhub_err_code_-4003 The requested item was created under a different Azure OpenAI resource."}}"#;
        assert!(is_deterministic_status_error(
            StatusCode::BAD_REQUEST,
            cross_resource
        ));
        assert!(is_deterministic_status_error(
            StatusCode::BAD_REQUEST,
            relayed
        ));
        assert!(is_cross_resource_replay_rejection(&RequestError::status(
            StatusCode::BAD_REQUEST,
            relayed.to_string(),
        )));
        assert!(!is_deterministic_status_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            cross_resource
        ));
    }

    #[test]
    fn backend_buffer_overflow_stream_error_is_retryable() {
        // Buffer pressure can interrupt a live stream after valid output has begun;
        // retry classification must still allow a fresh request.
        assert!(is_retryable_stream_error(
            "provider stream error: ClientError: Backend buffer overflow."
        ));
        // Same class, other relay wordings.
        assert!(is_retryable_stream_error(
            "provider stream error: output buffer full"
        ));
        assert!(is_retryable_stream_error(
            "provider stream error: backend backpressure on stream"
        ));
        // Deterministic request rejections must stay non-retryable.
        assert!(!is_retryable_stream_error(
            "provider stream error: invalid_request_error: unsupported parameter"
        ));
    }

    #[test]
    fn rate_limited_stream_error_is_retryable_but_billing_quota_is_not() {
        let ptu = "provider stream error: too_many_requests: Requests have exceeded the throughput limit on your Provisioned-Managed deployment.";
        assert!(is_rate_limited_stream_error(ptu));
        assert!(is_retryable_stream_error(ptu));
        assert!(is_rate_limited_stream_error(
            "provider stream error: rate_limit_reached"
        ));
        assert!(is_rate_limited_stream_error(
            "provider stream error: 429: Too Many Requests"
        ));
        assert!(is_rate_limited_stream_error(
            "provider stream error: Too Many Requests"
        ));
        assert!(is_rate_limited_stream_error(
            "provider stream error: 429: Quota exceeded for quota metric 'Generate Content API requests per minute'"
        ));
        assert!(is_rate_limited_stream_error(
            "provider stream error: resource_exhausted"
        ));
        assert!(is_rate_limited_stream_error(
            "provider stream error: request throttled"
        ));
        // Billing exhaustion is a 429 too, but resending cannot fix it.
        assert!(!is_rate_limited_stream_error(
            "provider stream error: insufficient_quota: You exceeded your current quota, please check your plan and billing details"
        ));
        // A context-overflow token count can contain the digits 429; it must not
        // be mistaken for an HTTP 429.
        assert!(!is_rate_limited_stream_error(
            "provider stream error: context_length_exceeded: maximum context length is 128000 tokens, but 129429 were provided"
        ));
    }

    #[test]
    fn quota_exhausted_429_fails_fast_but_transient_rate_limit_retries() {
        let body = r#"{"error":{"code":"AccountQuotaExceeded","message":"You have exceeded the 5-hour usage quota. It will reset at 2026-12-18 20:13:17 +0800 CST. Request id: 021797581504874a71fb5caa63bcd7df8c9e328d4d305c2a0064b","param":"","type":"TooManyRequests"}}"#;
        let exhausted = RequestError::status(StatusCode::TOO_MANY_REQUESTS, body.to_string());
        assert!(is_quota_exhausted_message(body));
        assert!(is_quota_exhausted_error(&exhausted));
        assert!(!is_retryable_status_with_body(
            StatusCode::TOO_MANY_REQUESTS,
            body
        ));
        let wrapped = format!("request failed: 429 Too Many Requests {body}");
        assert!(!is_rate_limited_stream_error(&wrapped));
        assert!(!is_retryable_stream_error(&wrapped));

        let transient_body = r#"{"error":{"message":"Rate limit exceeded; please retry"}}"#;
        let transient =
            RequestError::status(StatusCode::TOO_MANY_REQUESTS, transient_body.to_string());
        assert!(!is_quota_exhausted_error(&transient));
        assert!(is_retryable_status_with_body(
            StatusCode::TOO_MANY_REQUESTS,
            transient_body
        ));
        assert!(is_rate_limited_stream_error(transient_body));
    }
}
