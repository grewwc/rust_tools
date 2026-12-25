#[cfg(test)]
use reqwest::StatusCode;

mod aux;
mod builder;
mod critical_review;
mod current_budget;
mod error;
mod image_digest;
mod logging;
mod normalize;
mod outcome_log;
mod prompt_feedback;
pub(crate) use normalize::{
    DERIVED_CONTEXT_HANDOFF, DERIVED_CONTEXT_RETURN, HISTORY_SUMMARY_CONTEXT_HEADER,
    MODEL_SELF_NOTE_CONTEXT_HEADER,
};
mod protocol;
mod reasoning;
pub(in crate::ai) mod responses_stream;
mod routing;
mod thinking;
mod token_budget;
mod transport;
mod types;
mod wire_parse;

pub(in crate::ai) use transport::model_http_client_builder;

pub(crate) use aux::{
    AuxRequestContext, LlmUsageAccount, charge_llm_usage_to_kernel,
    generate_session_title_via_model, generate_session_title_with_context,
    receipt_settlement_pending, retry_pending_usage_once,
};
#[cfg(test)]
use aux::{SESSION_TITLE_BODY_TIMEOUT_SECS, SESSION_TITLE_REQUEST_TIMEOUT_SECS};
pub(in crate::ai) use critical_review::{
    CriticalReviewError, CriticalReviewResponse, execute_critical_premises_review,
};
pub(crate) use current_budget::{ContextLimits, CurrentRequestBudget};
#[allow(unused_imports)]
pub(crate) use error::{
    AUTO_SUBAGENT_REQUEST_MAX_ATTEMPTS, AUTO_SUBAGENT_RESPONSE_HEADER_TIMEOUT_SECS,
    REQUEST_MAX_ATTEMPTS, REQUEST_MAX_ATTEMPTS_429, REQUEST_RETRY_429_MAX_MS, RequestError,
    RequestErrorKind, RequestRetryPolicy, STREAM_RESPONSE_HEADER_TIMEOUT_SECS,
    api_key_for_request_model, apply_request_auth, clear_stale_request_interrupt_before_request,
    config_bool_is_true, config_forces_thinking, control_model_for_aux_tasks,
    control_model_for_aux_tasks_from, endpoint_for_request_model, is_context_overflow_error,
    is_quota_exhausted_error, is_quota_exhausted_message, is_rate_limited_stream_error,
    is_retryable_reqwest_error, is_retryable_status_with_body, is_retryable_stream_error,
    is_retryable_transport_error, is_transient_error, parse_retry_after, request_retry_policy,
    request_retry_policy_for_current_context, retry_delay, retry_delay_429,
    should_abort_retry_wait, should_retry_status, should_rotate_key,
    should_temporarily_disable_auto_selected_model, should_temporarily_disable_model,
    should_try_model_fallback, sleep_with_cancel,
};
pub(crate) use image_digest::{
    DIGEST_BEGIN, DIGEST_END, PendingImageDigest, backfill_batch, content_has_image,
    current_user_image_message_index, describe_image_for_digest, is_digest_only_response,
    last_image_user_message_fingerprint, parse_digest, push_digest_instruction_message,
    remove_digest_instruction_message, replace_old_images_with_persisted_digests,
    strip_digest_blocks, swap_images_with_digest,
};
pub(in crate::ai) use logging::TransientStatusLine;
pub(in crate::ai) use logging::emit_request_diagnostic;
#[cfg(test)]
pub(in crate::ai) use logging::request_diagnostics_enabled;
pub(in crate::ai) use outcome_log::append_request_failure;
pub(in crate::ai) use prompt_feedback::hash_message;
pub(crate) use prompt_feedback::{PrefixReuse, PromptTokenFeedback};
#[cfg(test)]
pub(in crate::ai) fn messages_wire_for_test(
    messages: &[crate::ai::history::Message],
    tool_errors: &rustc_hash::FxHashMap<String, bool>,
) -> Vec<u8> {
    crate::ai::request_protocol::RequestProtocolDialect::Messages.build_http_body(&RequestBody {
        model: "messages-test".into(),
        messages,
        stream: true,
        thinking: serde_json::Map::new(),
        enable_search: None,
        tools: None,
        tool_choice: None,
        reasoning_effort: None,
        reasoning: None,
        stream_options: None,
        max_tokens: None,
        reasoning_items: None,
        reasoning_replay_owners: None,
        reasoning_encrypted_replay: false,
        estimated_prompt_tokens: 0,
        estimated_prompt_tokens_upper: 0,
        message_counts: Default::default(),
        prompt_cache_key: None,
        explicit_cache_breakpoints: false,
        tool_errors: Some(tool_errors),
    })
}

#[allow(unused_imports)]
pub(crate) use builder::{
    append_skill_references, build_content, build_reference_content,
    materialize_image_references, materialize_references,
};
pub(crate) use protocol::extract_response_text;
#[cfg(test)]
use protocol::responses_reasoning_replay_stats;
pub(crate) use reasoning::model_effort_graded;
pub(crate) use reasoning::model_thinking_off_capability;
pub(crate) use reasoning::reasoning_effort_display_label;
pub(crate) use reasoning::reasoning_effort_display_label_for_subagent;
pub(crate) use reasoning::resolve_reasoning_effort;
#[allow(unused_imports)]
pub(crate) use routing::{extract_router_content, strip_json_fence};
pub(crate) use thinking::strip_system_reminders;
#[cfg(test)]
pub(crate) use thinking::{
    latest_user_message_text, local_thinking_decision, parse_thinking_gate_output,
};
#[allow(unused_imports)]
pub(crate) use types::{
    RequestBody, StreamChoice, StreamChunk, StreamDelta, StreamFunctionCall, StreamToolCall,
    StreamUsage, merge_reasoning_fragments,
};
pub(in crate::ai) use wire_parse::{
    ParsedStreamPayload, ResponseTerminalStatus, try_parse_anthropic_event_value,
    try_parse_stream_chunk_from_value, try_parse_stream_chunk_loose,
};

pub(crate) use transport::{
    PreparedProjection, preview_request_budget, preview_request_budget_with_projection,
};
pub use transport::{do_request_json, do_request_text_streaming};
pub(super) use transport::{do_request_messages, do_request_messages_without_tools, print_info};

// These private imports let the `tests` submodule access helpers via `use super::*`.
#[cfg(test)]
#[allow(unused_imports)]
use std::time::{Duration, Instant};

#[cfg(test)]
#[allow(unused_imports)]
use reqwest::Response;

#[cfg(test)]
#[allow(unused_imports)]
use rust_tools::commonw;

#[cfg(test)]
#[allow(unused_imports)]
use serde_json::json;

#[cfg(test)]
#[allow(unused_imports)]
use super::provider::adapter_for;

#[cfg(test)]
#[allow(unused_imports)]
use super::{
    history::{Message, SessionStore, generate_session_summary},
    models,
    types::App,
};

#[cfg(test)]
#[allow(unused_imports)]
#[cfg(test)]
#[allow(unused_imports)]
use normalize::{
    agent_tools_for_request, normalize_message_content_for_text_only_model,
    normalize_messages_for_model, normalize_messages_for_request, request_tool_names_for_model,
    strip_unavailable_tool_hints_from_messages,
};

#[cfg(test)]
pub(in crate::ai) fn normalize_messages_for_request_for_test(
    messages: &[crate::ai::history::Message],
) -> Vec<crate::ai::history::Message> {
    normalize::normalize_messages_for_request(messages)
}

#[cfg(test)]
#[allow(unused_imports)]
use thinking::resolve_thinking;

#[cfg(test)]
pub(in crate::ai) use reasoning::normalize_reasoning_content_replay_for_model;
#[cfg(test)]
#[allow(unused_imports)]
use reasoning::{
    apply_prompt_cache_breakpoints, prompt_cache_enabled_for_model, resolve_reasoning_wire_controls,
};

#[cfg(test)]
#[allow(unused_imports)]
use builder::build_request_body;

#[cfg(test)]
#[allow(unused_imports)]
use crate::ai::request_protocol::RequestProtocolDialect;

#[cfg(test)]
#[allow(unused_imports)]
use protocol::build_responses_request_body;

#[cfg(test)]
mod tests;
