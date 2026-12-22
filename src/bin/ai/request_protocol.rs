//! Request protocol dialect.
//!
//! This is an axis orthogonal to the provider adapter: under the same adapter, different
//! models/endpoints may also use different HTTP wires (e.g. chat-completions vs responses).

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RequestProtocolDialect {
    #[default]
    ChatCompletions,
    Responses,
    /// Anthropic Messages API wire (`/v1/messages`): `x-api-key` auth, a
    /// `messages` array with content blocks, and `message_*` / `content_block_*`
    /// SSE events.
    Messages,
}

impl RequestProtocolDialect {
    pub(crate) fn infer_from_endpoint(endpoint: &str) -> Self {
        let endpoint = endpoint.trim_end_matches('/');
        if endpoint.ends_with("/v1/responses") {
            Self::Responses
        } else if endpoint.ends_with("/v1/messages") {
            Self::Messages
        } else {
            Self::ChatCompletions
        }
    }
}

/// Allow trailing usage after `finish_reason` without waiting for an open socket to close.
pub(in crate::ai) const FINISH_REASON_GRACE_MS: u64 = 750;

pub(in crate::ai) fn require_chat_text_stop(reason: &str) -> Result<(), String> {
    if reason.trim().eq_ignore_ascii_case("stop") {
        Ok(())
    } else {
        Err(format!(
            "Chat Completions text response ended with finish_reason={reason}"
        ))
    }
}

pub(in crate::ai) mod replay;
use serde_json::Value;

/// Untyped parts in message content may carry direct text, but nested objects
/// and arrays can be private reasoning and are never flattened.
pub(in crate::ai) fn untyped_response_part_text(part: &Value) -> &str {
    ["delta", "text", "content", "output_text", "refusal"]
        .into_iter()
        .find_map(|key| part[key].as_str().filter(|s| !s.is_empty()))
        .unwrap_or_default()
}

pub(in crate::ai) fn append_responses_output_item_text(out: &mut String, item: &Value) {
    match item.get("type").and_then(Value::as_str) {
        Some("message")
            if item
                .get("role")
                .and_then(Value::as_str)
                .is_none_or(|r| r == "assistant") =>
        {
            if let Some(parts) = item.get("content").and_then(Value::as_array) {
                for part in parts {
                    if part["type"].as_str().unwrap_or_default().trim().is_empty() {
                        out.push_str(untyped_response_part_text(part));
                    } else {
                        append_responses_output_item_text(out, part);
                    }
                }
            } else if let Some(text) = item.get("content").and_then(Value::as_str) {
                out.push_str(text);
            }
        }
        Some("output_text" | "text") => {
            out.push_str(item.get("text").and_then(Value::as_str).unwrap_or_default())
        }
        Some("refusal") => out.push_str(
            item.get("refusal")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        ),
        _ => {}
    }
}
