//! Skill routing helpers shared by auxiliary model requests.
//!
//! - `extract_router_content`: parse the auxiliary model's JSON response
//! - `strip_json_fence`: strip ```json fences

use serde_json::Value;

pub(crate) fn strip_json_fence(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest.trim_start();
        let rest = rest.strip_prefix("json").unwrap_or(rest);
        let rest = rest.trim_start_matches('\n').trim_start_matches('\r');
        if let Some(end) = rest.rfind("```") {
            return rest[..end].trim();
        }
    }
    trimmed
}

pub(crate) fn extract_router_content(v: &Value) -> Option<String> {
    super::protocol::extract_response_text(v)
}
