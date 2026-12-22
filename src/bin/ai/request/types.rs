//! Streaming response types and helpers shared by request handling and rendering.
//!
//! Includes OpenAI-compatible response shapes, serde helpers and reasoning merging.

use serde::de::Deserializer;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::reasoning::ReasoningReplayOwners;
use crate::ai::history::Message;
use crate::ai::history::compress::BillableCounts;
use crate::ai::types::ReasoningItemMap;
use rustc_hash::FxHashMap;

#[derive(Debug, Serialize)]
pub(crate) struct RequestBody<'a> {
    pub(crate) model: String,
    pub(crate) messages: &'a [Message],
    pub(crate) stream: bool,
    /// Thinking controls resolved by `reasoning::resolve_reasoning_wire_controls_from_parts`
    /// using the provider adapter. Flatten the resulting map so provider-specific
    /// keys appear at the top level of the request.
    #[serde(flatten)]
    pub(crate) thinking: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) enable_search: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tools: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_choice: Option<Value>,
    /// Top-level effort selected by the resolved wire controls. Nested effort,
    /// when required, is carried in `reasoning` instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning: Option<Value>,
    /// Streaming requests explicitly ask for usage stats: `{ "include_usage": true }`.
    /// Some providers (DashScope compatible-mode is known) do not return `usage` by default when streaming,
    /// so it must be declared explicitly; otherwise token usage cannot be counted and `/usage` undercounts. None when not streaming.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) stream_options: Option<Value>,
    /// Effective output cap, clamped to the remaining window and adjustable for
    /// retries or bounded auxiliary requests. The dialect chooses its wire key.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) max_tokens: Option<u32>,
    /// Responses reasoning items keyed by stable replay owner, spliced before
    /// the corresponding assistant text or function calls. Never serialized
    /// as a field on the chat-completions wire.
    #[serde(skip)]
    pub(crate) reasoning_items: Option<&'a ReasoningItemMap>,
    /// Request-local positions bound to owners before normalization clears
    /// persisted markers. Shared by wire serialization and prompt estimates.
    #[serde(skip)]
    pub(super) reasoning_replay_owners: Option<&'a ReasoningReplayOwners>,
    /// Turn-scoped per-tool-call failure flags (`tool_call_id` -> failed) for
    /// dialects that can surface them (Anthropic `tool_result.is_error`).
    #[serde(skip)]
    pub(crate) tool_errors: Option<&'a FxHashMap<String, bool>>,
    /// Model capability bit (from `reasoning_encrypted_replay` in the models/ registry): when enabled,
    /// Responses requests carry `include: ["reasoning.encrypted_content"]` to request encrypted reasoning items.
    /// Resolved in the builder stage with the original model key, so the protocol layer does not look it up with a (possibly encrypted)
    /// request model name and fail. `#[serde(skip)]`: not a chat-completions field.
    #[serde(skip)]
    pub(crate) reasoning_encrypted_replay: bool,
    /// Character-based prompt-token estimate for this request, computed once in
    /// `build_request_body` and reused (e.g. by the TPM budget) so the same
    /// history is not re-walked. `#[serde(skip)]`: never part of any wire encoding.
    #[serde(skip)]
    pub(crate) estimated_prompt_tokens: usize,
    /// Pessimistic twin of `estimated_prompt_tokens`, measured in the same
    /// traversal. `PromptTokenFeedback::capture` reads it off the body instead
    /// of walking the prompt again. `#[serde(skip)]`: never on the wire.
    #[serde(skip)]
    pub(crate) estimated_prompt_tokens_upper: usize,
    /// Script mix of the messages behind `estimated_prompt_tokens`, so budgets
    /// can convert token deficits back into message chars at the observed
    /// ratio instead of a flat constant. `#[serde(skip)]`: never on the wire.
    #[serde(skip)]
    pub(crate) message_counts: BillableCounts,
    /// Session-scoped cache routing key for models whose registry entry sets
    /// `prompt_cache_key`. Only the Responses dialect emits it, and only the
    /// main request boundary sets it. `#[serde(skip)]`: not a chat-completions field.
    #[serde(skip)]
    pub(crate) prompt_cache_key: Option<String>,
    /// Explicit (Anthropic-style) cache breakpoints for models whose registry
    /// entry sets `explicit_prompt_cache`. Applied to the wire body only, so the
    /// request messages that feed prompt fingerprints never carry a moving
    /// marker. `#[serde(skip)]`: never serialized as a field.
    #[serde(skip)]
    pub(crate) explicit_cache_breakpoints: bool,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamChunk {
    #[serde(default, deserialize_with = "vec_or_default")]
    pub(crate) choices: Vec<StreamChoice>,
    /// Provider usage snapshot; chunk placement and `stream_options` requirements
    /// vary by provider.
    #[serde(default)]
    pub(crate) usage: Option<StreamUsage>,
    /// Some providers echo the model name on every chunk.
    #[serde(default, deserialize_with = "string_or_default")]
    pub(crate) model: String,
}

/// OpenAI-compatible `usage` object. We intentionally keep it permissive
/// (all optional / default=0) so that varied providers do not break parsing.
///
/// Field-name compatibility: providers diverge on naming. Besides the canonical
/// OpenAI `prompt_tokens` / `completion_tokens`, we accept `input_tokens` with
/// Anthropic cache slices added, plus `output_tokens` and other spellings via
/// serde aliases, so that non-OpenAI-shaped responses are not counted as 0.
/// After deserialization, always call [`StreamUsage::normalized`] to fill in
/// components that the provider omitted but can be derived from `total_tokens`.
#[derive(Debug, Default, Clone, Deserialize)]
#[serde(from = "StreamUsageWire")]
pub(crate) struct StreamUsage {
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) total_tokens: u64,
    /// OpenAI newer format: prompt_tokens_details.cached_tokens
    pub(crate) prompt_tokens_details: Option<StreamPromptTokensDetails>,
    /// OpenAI reasoning models / qwen thinking mode report the reasoning slice
    /// here. It is a subset of `completion_tokens`, not an additional amount;
    /// normalization therefore uses it only as a floor instead of adding it.
    pub(crate) completion_tokens_details: Option<StreamCompletionTokensDetails>,
    pub(crate) cached_tokens: u64,
}

#[derive(Deserialize)]
struct StreamUsageWire {
    #[serde(default, alias = "prompt_token_count")]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default, alias = "output_tokens", alias = "completion_token_count")]
    completion_tokens: u64,
    #[serde(default, alias = "total_token_count")]
    total_tokens: u64,
    #[serde(default, alias = "input_tokens_details")]
    prompt_tokens_details: Option<StreamPromptTokensDetails>,
    #[serde(default, alias = "output_tokens_details")]
    completion_tokens_details: Option<StreamCompletionTokensDetails>,
    #[serde(
        default,
        alias = "cached_prompt_tokens",
        alias = "prompt_cache_hit_tokens"
    )]
    cached_tokens: u64,
    /// Anthropic input_tokens excludes both cache reads and cache creation.
    #[serde(default)]
    cache_read_input_tokens: u64,
    #[serde(default)]
    cache_creation_input_tokens: u64,
}

impl From<StreamUsageWire> for StreamUsage {
    fn from(wire: StreamUsageWire) -> Self {
        // Canonical prompt_tokens already includes cache tokens. Only the
        // Anthropic input_tokens spelling needs the cache slices added.
        let prompt_tokens = wire
            .prompt_tokens
            .or_else(|| {
                wire.input_tokens.map(|input| {
                    input
                        .saturating_add(wire.cache_read_input_tokens)
                        .saturating_add(wire.cache_creation_input_tokens)
                })
            })
            .unwrap_or(0);
        Self {
            prompt_tokens,
            completion_tokens: wire.completion_tokens,
            total_tokens: wire.total_tokens,
            prompt_tokens_details: wire.prompt_tokens_details,
            completion_tokens_details: wire.completion_tokens_details,
            cached_tokens: wire.cached_tokens.max(wire.cache_read_input_tokens),
        }
    }
}

impl StreamUsage {
    fn normalize_cache_counts(&mut self) {
        let cached = std::mem::take(&mut self.cached_tokens);
        if cached > 0 {
            let details = self
                .prompt_tokens_details
                .get_or_insert_with(Default::default);
            details.cached_tokens = details.cached_tokens.max(cached);
        }
    }

    /// Merge cumulative snapshots within one request, then derive missing counts.
    /// A total-only update uses the known prompt count instead of inventing a new
    /// prompt that would be added to the previous completion count.
    pub(crate) fn merge_snapshot(&mut self, mut snapshot: Self) {
        snapshot.normalize_cache_counts();
        if snapshot.total_tokens > 0 {
            if snapshot.prompt_tokens == 0 && snapshot.completion_tokens == 0 {
                snapshot.prompt_tokens = self.prompt_tokens;
                if snapshot.prompt_tokens > 0 {
                    snapshot.completion_tokens =
                        snapshot.total_tokens.saturating_sub(snapshot.prompt_tokens);
                }
            } else if snapshot.prompt_tokens > 0 && snapshot.completion_tokens == 0 {
                snapshot.completion_tokens =
                    snapshot.total_tokens.saturating_sub(snapshot.prompt_tokens);
            } else if snapshot.prompt_tokens == 0 && snapshot.completion_tokens > 0 {
                snapshot.prompt_tokens = snapshot
                    .total_tokens
                    .saturating_sub(snapshot.completion_tokens);
            }
        }
        if snapshot.prompt_tokens > 0 {
            self.prompt_tokens = snapshot.prompt_tokens;
        }
        if snapshot.completion_tokens > 0 {
            self.completion_tokens = snapshot.completion_tokens;
        }
        if let Some(details) = snapshot.prompt_tokens_details {
            self.prompt_tokens_details = Some(details);
        }
        if let Some(details) = snapshot.completion_tokens_details {
            self.completion_tokens_details = Some(details);
        }
        self.total_tokens = self.total_tokens.max(snapshot.total_tokens);
        *self = std::mem::take(self).normalized();
    }

    /// Backfill omitted token components from whatever the provider did report,
    /// so downstream accounting does not under-count.
    ///
    /// Rules:
    /// - If exactly one of prompt/completion is missing but `total_tokens`
    ///   covers the other, derive the missing component as the remainder.
    /// - Treat a separate `reasoning_tokens` slice as a floor for completion;
    ///   reasoning is already included by providers that report completion.
    /// - Leave a total-only report unallocated until a component is known.
    /// - Keep `total_tokens` consistent (>= prompt + completion) for display.
    pub(crate) fn normalized(mut self) -> Self {
        self.normalize_cache_counts();
        // Derive a missing component from the total when the total is larger
        // than the single component we do have. This must happen before applying
        // the reasoning floor: reasoning is only a subset of completion, so using
        // it first would hide a larger completion value derivable from total.
        if self.total_tokens > 0 {
            if self.completion_tokens == 0 && self.prompt_tokens > 0 {
                self.completion_tokens = self.total_tokens.saturating_sub(self.prompt_tokens);
            } else if self.prompt_tokens == 0 && self.completion_tokens > 0 {
                self.prompt_tokens = self.total_tokens.saturating_sub(self.completion_tokens);
            }
        }

        let reasoning = self
            .completion_tokens_details
            .as_ref()
            .map(|d| d.reasoning_tokens)
            .unwrap_or(0);
        self.completion_tokens = self.completion_tokens.max(reasoning);

        // If the provider supplied only total + reasoning details, the floor
        // above gives us enough information to recover the prompt remainder.
        if self.prompt_tokens == 0
            && self.completion_tokens > 0
            && self.total_tokens > self.completion_tokens
        {
            self.prompt_tokens = self.total_tokens - self.completion_tokens;
        }

        // Keep total at least the sum of the parts for honest display.
        let sum = self.prompt_tokens.saturating_add(self.completion_tokens);
        if self.total_tokens < sum {
            self.total_tokens = sum;
        }
        self
    }
}

#[derive(Debug, Default, Clone, Deserialize)]
pub(crate) struct StreamPromptTokensDetails {
    #[serde(default)]
    pub(crate) cached_tokens: u64,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub(crate) struct StreamCompletionTokensDetails {
    #[serde(default, alias = "thinking_tokens")]
    pub(crate) reasoning_tokens: u64,
}

impl StreamChunk {
    pub(crate) fn merge_reasoning(&mut self) {
        for choice in &mut self.choices {
            if choice.delta.reasoning_content.is_empty()
                && !choice.message.reasoning_content.is_empty()
            {
                choice.delta.reasoning_content = choice.message.reasoning_content.clone();
            }
            if choice.delta.content.is_empty() && !choice.message.content.is_empty() {
                choice.delta.content = std::mem::take(&mut choice.message.content);
            }
            if choice.delta.tool_calls.is_empty() && !choice.message.tool_calls.is_empty() {
                choice.delta.tool_calls = std::mem::take(&mut choice.message.tool_calls);
            }
            if choice.delta.reasoning_content.is_empty() && !choice.reasoning_content.is_empty() {
                choice.delta.reasoning_content = choice.reasoning_content.clone();
            }
            if choice.delta.reasoning_details.is_empty() && !choice.reasoning_details.is_empty() {
                choice.delta.reasoning_details = choice.reasoning_details.clone();
            }
            choice.delta.reasoning_content = merge_reasoning_fragments(
                &choice.delta.reasoning_details,
                &choice.delta.reasoning_content,
            );
            choice.delta.reasoning_details.clear();
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamChoice {
    #[serde(default)]
    pub(crate) delta: StreamDelta,
    /// A few OpenAI-compatible gateways put snapshot chunks in `message` instead of `delta`.
    /// Fold them uniformly into delta so later stream layers do not need to know about this wire difference.
    #[serde(default)]
    pub(crate) message: StreamDelta,
    #[serde(
        default,
        alias = "reasoning",
        alias = "reasoning_text",
        deserialize_with = "reasoning_content_string_or_default"
    )]
    pub(crate) reasoning_content: String,
    #[serde(default, deserialize_with = "reasoning_details_string_or_default")]
    pub(crate) reasoning_details: String,
    #[serde(default)]
    pub(crate) finish_reason: Option<String>,
}

#[derive(Debug, Default)]
pub(crate) struct StreamDelta {
    pub(crate) content: String,
    pub(crate) reasoning_content: String,
    pub(crate) reasoning_details: String,
    pub(crate) tool_calls: Vec<StreamToolCall>,
}

impl<'de> Deserialize<'de> for StreamDelta {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Option::<Value>::deserialize(deserializer)?;
        Ok(value
            .as_ref()
            .map(stream_delta_from_value)
            .unwrap_or_default())
    }
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamToolCall {
    /// Cumulative key provided by the server. `None` means the gateway omitted
    /// `index` entirely (or sent explicit null): it must NOT fall back to the
    /// serde default 0, or parallel tool calls would all collide onto the same
    /// cumulative builder and overwrite each other; the stream layer resolves
    /// composite keys by call id.
    #[serde(default)]
    pub(crate) index: Option<usize>,
    #[serde(default, deserialize_with = "string_or_default")]
    pub(crate) id: String,
    #[serde(rename = "type", default, deserialize_with = "string_or_default")]
    pub(crate) tool_type: String,
    #[serde(default)]
    pub(crate) function: StreamFunctionCall,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StreamFunctionCall {
    #[serde(default, deserialize_with = "string_or_default")]
    pub(crate) name: String,
    #[serde(default, deserialize_with = "string_or_default")]
    pub(crate) arguments: String,
}

fn vec_or_default<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    Option::<Vec<T>>::deserialize(deserializer).map(|opt| opt.unwrap_or_default())
}

fn string_or_default<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    Ok(value
        .as_ref()
        .map(json_value_to_string_lossy)
        .unwrap_or_default())
}

fn reasoning_details_string_or_default<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    Ok(value
        .as_ref()
        .map(extract_reasoning_details_text)
        .unwrap_or_default())
}

fn reasoning_content_string_or_default<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    Ok(value
        .as_ref()
        .map(extract_reasoning_details_text)
        .unwrap_or_default())
}

pub(super) fn extract_displayable_text(value: &Value) -> String {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .map(extract_displayable_text)
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(""),
        Value::Object(map) => extract_text_from_object(map, &["text", "content", "delta"]),
    }
}

fn stream_delta_from_value(value: &Value) -> StreamDelta {
    let (content, reasoning_from_content) = chat_content_channels(value);
    let Some(map) = value.as_object() else {
        return StreamDelta {
            content,
            reasoning_content: reasoning_from_content,
            ..Default::default()
        };
    };

    let reasoning_content = [
        "reasoning_content",
        "reasoning",
        "reasoning_text",
        "summary_text",
        "summary",
    ]
    .iter()
    .filter_map(|key| map.get(*key))
    .map(extract_reasoning_details_text)
    .find(|text| !text.is_empty())
    .unwrap_or_default();
    let reasoning_content = merge_reasoning_fragments(&reasoning_content, &reasoning_from_content);

    let reasoning_details = map
        .get("reasoning_details")
        .map(extract_reasoning_details_text)
        .unwrap_or_default();
    let tool_calls = map
        .get("tool_calls")
        .and_then(|value| serde_json::from_value::<Vec<StreamToolCall>>(value.clone()).ok())
        .unwrap_or_default();

    StreamDelta {
        content,
        reasoning_content,
        reasoning_details,
        tool_calls,
    }
}

pub(super) fn chat_content_channels(message: &Value) -> (String, String) {
    if !message.is_object() {
        return extract_structured_stream_content_channels(message);
    }
    let (mut content, reasoning) = message
        .get("content")
        .map(extract_structured_stream_content_channels)
        .unwrap_or_default();
    if let Some(refusal) = message.get("refusal").and_then(Value::as_str) {
        content.push_str(refusal);
    }
    (content, reasoning)
}

fn extract_structured_stream_content_channels(value: &Value) -> (String, String) {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => (String::new(), String::new()),
        Value::String(s) => (s.clone(), String::new()),
        Value::Array(items) => {
            let mut content = String::new();
            let mut reasoning = String::new();
            for item in items {
                let (item_content, item_reasoning) =
                    extract_structured_stream_content_channels(item);
                content.push_str(&item_content);
                reasoning.push_str(&item_reasoning);
            }
            (content, reasoning)
        }
        Value::Object(map) => {
            let item_type = map
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if matches!(
                item_type.as_str(),
                "summary_text" | "reasoning" | "reasoning_text" | "reasoning_content"
            ) {
                return (String::new(), extract_reasoning_details_text(value));
            }
            for key in ["text", "output_text", "content", "delta", "refusal"] {
                if let Some(inner) = map.get(key) {
                    let (content, _) = extract_structured_stream_content_channels(inner);
                    if !content.is_empty() {
                        return (content, String::new());
                    }
                }
            }
            (String::new(), String::new())
        }
    }
}

fn extract_reasoning_details_text(value: &Value) -> String {
    match value {
        Value::Array(items) => items
            .iter()
            .map(extract_reasoning_details_text)
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(""),
        Value::Object(map) => extract_text_from_object(
            map,
            &[
                "text",
                "content",
                "delta",
                "summary_text",
                "reasoning_text",
                "reasoning",
                "summary",
            ],
        ),
        Value::String(s) => s.clone(),
        _ => String::new(),
    }
}

fn extract_text_from_object(
    map: &serde_json::Map<String, Value>,
    preferred_keys: &[&str],
) -> String {
    for key in preferred_keys {
        if let Some(inner) = map.get(*key) {
            let extracted = match *key {
                "reasoning" | "summary" => extract_reasoning_details_text(inner),
                _ => extract_displayable_text(inner),
            };
            if !extracted.is_empty() {
                return extracted;
            }
        }
    }
    String::new()
}

pub(crate) fn merge_reasoning_fragments(details: &str, content: &str) -> String {
    if content.is_empty() {
        return details.to_string();
    }
    if details.is_empty() {
        return content.to_string();
    }
    if content.contains(details) {
        return content.to_string();
    }
    if details.contains(content) {
        return details.to_string();
    }

    let overlap = longest_suffix_prefix_overlap(details, content);
    if overlap > 0 {
        return format!("{}{}", details, &content[overlap..]);
    }

    let content_stripped = content.trim_start();
    let stripped_overlap = longest_suffix_prefix_overlap(details, content_stripped);
    if stripped_overlap > 0 {
        return format!("{}{}", details, &content_stripped[stripped_overlap..]);
    }

    if looks_like_continuation(details, content_stripped) {
        return format!("{details}{content}");
    }

    content.to_string()
}

fn looks_like_continuation(prefix: &str, continuation: &str) -> bool {
    let first = match continuation.chars().next() {
        Some(c) => c,
        None => return false,
    };

    if is_continuation_punctuation(first) {
        return true;
    }

    if first == '\'' {
        let rest = &continuation[first.len_utf8()..];
        if rest.starts_with('s')
            || rest.starts_with('t')
            || rest.starts_with("re ")
            || rest.starts_with("ve ")
            || rest.starts_with("ll ")
            || rest.starts_with("d ")
            || rest.starts_with("m ")
        {
            return true;
        }
    }

    if continuation.starts_with("n't") {
        let prefix_stripped = prefix.trim_end();
        if prefix_stripped.ends_with("is")
            || prefix_stripped.ends_with("was")
            || prefix_stripped.ends_with("were")
            || prefix_stripped.ends_with("would")
            || prefix_stripped.ends_with("could")
            || prefix_stripped.ends_with("should")
            || prefix_stripped.ends_with("do")
            || prefix_stripped.ends_with("does")
            || prefix_stripped.ends_with("did")
            || prefix_stripped.ends_with("has")
            || prefix_stripped.ends_with("have")
            || prefix_stripped.ends_with("had")
            || prefix_stripped.ends_with("ca")
        {
            return true;
        }
    }

    false
}

fn is_continuation_punctuation(ch: char) -> bool {
    matches!(
        ch,
        ',' | '.'
            | ';'
            | ':'
            | '!'
            | '?'
            | ')'
            | ']'
            | '}'
            | '，'
            | '。'
            | '；'
            | '：'
            | '！'
            | '？'
            | '）'
            | '】'
            | '》'
            | '…'
    )
}

fn longest_suffix_prefix_overlap(left: &str, right: &str) -> usize {
    let mut candidates = right.char_indices().map(|(idx, _)| idx).collect::<Vec<_>>();
    candidates.push(right.len());
    candidates.reverse();

    for overlap in candidates {
        if overlap == 0 || overlap > left.len() {
            continue;
        }
        if left.ends_with(&right[..overlap]) {
            return overlap;
        }
    }
    0
}

fn json_value_to_string_lossy(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::Array(items) => items
            .iter()
            .map(json_value_to_string_lossy)
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(""),
        Value::Object(map) => {
            for key in [
                "text",
                "content",
                "value",
                "reasoning_content",
                "reasoning",
                "arguments",
            ] {
                if let Some(inner) = map.get(key) {
                    let extracted = json_value_to_string_lossy(inner);
                    if !extracted.is_empty() {
                        return extracted;
                    }
                }
            }
            serde_json::to_string(value).unwrap_or_default()
        }
    }
}
