//! Responses events shared by the interactive and auxiliary transports.
use super::{
    ParsedStreamPayload, ResponseTerminalStatus, StreamChoice, StreamChunk, StreamDelta,
    StreamFunctionCall, StreamToolCall,
};
use serde_json::Value;

fn is_done_name(name: &str) -> bool {
    let name = name.trim();
    name.eq_ignore_ascii_case("done") || name.eq_ignore_ascii_case("[done]")
}

fn failure_name(name: &str) -> bool {
    ["error", "response.failed", "response.incomplete"]
        .iter()
        .any(|s| name.eq_ignore_ascii_case(s))
}

pub(in crate::ai) fn non_json_control(
    header: Option<&str>,
    payload: &str,
) -> Option<ParsedStreamPayload> {
    let header = header.map(str::trim);
    if let Some(name) = header.filter(|s| failure_name(s)) {
        return parse_event(name, &Value::Null);
    }
    (is_done_name(payload) || header.is_some_and(is_done_name)).then_some(ParsedStreamPayload::Done)
}

// Some gateways label every event `message`. Use the embedded Responses type,
// but never let a conflicting label turn a declared failure into success.
pub(in crate::ai) fn event_name<'a>(header: Option<&'a str>, value: &'a Value) -> Option<&'a str> {
    let header = header.map(str::trim).filter(|s| !s.is_empty());
    let body = value.get("type").and_then(Value::as_str).filter(|s| {
        s.get(..9)
            .is_some_and(|p| p.eq_ignore_ascii_case("response."))
            || s.eq_ignore_ascii_case("error")
    });
    header
        .filter(|s| failure_name(s))
        .or(body.filter(|s| failure_name(s) || s.eq_ignore_ascii_case("response.completed")))
        .or(header.filter(|s| is_done_name(s)))
        .or(body)
        .or(header)
}

pub(in crate::ai) fn parse_event(event_type: &str, value: &Value) -> Option<ParsedStreamPayload> {
    let event_type = event_type.trim();
    if event_type.is_empty() {
        return None;
    }
    if is_done_name(event_type) {
        return Some(ParsedStreamPayload::Done);
    }
    if let Some(err_msg) = value.get("error").and_then(extract_error_message) {
        return Some(ParsedStreamPayload::Error(err_msg));
    }
    if event_type.eq_ignore_ascii_case("response.completed") {
        // Some gateways report the terminal state inside this event instead of emitting a
        // dedicated `response.incomplete` / `response.failed` (status other than `completed`, an
        // `incomplete_details` block, or an error object). Such a response was stopped early, so it
        // must be surfaced as such: reading it as a normal completion is what leaves a cut-off
        // turn looking finished.
        let response = value.get("response").unwrap_or(value);
        if let Some(err_msg) = response.get("error").and_then(extract_error_message) {
            return Some(ParsedStreamPayload::Error(err_msg));
        }
        if response_declares_incomplete(response) {
            return Some(incomplete_response_payload(response));
        }
        // The Responses API puts the final usage in response.usage instead of the top-level usage
        // of compatible streams. Wrap it in an ordinary chunk to reuse the existing usage
        // accounting, and record the declared terminal state: the stream layer uses it to stop at
        // the response's own end marker rather than waiting for the socket to close, so a
        // connection that stays open afterwards cannot discard the tool calls already delivered.
        // The marker must not depend on the usage block: a gateway that omits usage still declared
        // the response finished, and the stream layer needs that declaration to end here.
        let usage = response
            .get("usage")
            .and_then(|usage| serde_json::from_value(usage.clone()).ok());
        // The same event carries the server-assembled output array: keep its text so
        // the finalize path can reconcile it against the delta-assembled body.
        let server_text = super::protocol::responses_visible_text(response).unwrap_or_default();
        let calls = response
            .get("output")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
            .filter(|(_, item)| matches!(item["type"].as_str(), Some("function_call" | "function")))
            .filter_map(|(index, item)| extract_function_call_item(item, index))
            .collect::<Vec<_>>();
        let choices = if calls.is_empty() {
            vec![]
        } else {
            stream_chunk_with_delta(StreamDelta {
                tool_calls: calls,
                ..Default::default()
            })
            .choices
        };
        return Some(ParsedStreamPayload::ResponseTerminal {
            status: ResponseTerminalStatus::Completed,
            chunk: StreamChunk {
                choices,
                usage,
                model: response
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            },
            server_text,
        });
    }
    // OpenAI Responses API error/incomplete events -- must be handled explicitly, otherwise they fall through
    // to parse_provider_chunk and are silently dropped as empty chunks.
    if event_type.eq_ignore_ascii_case("response.failed") {
        let msg = value
            .get("response")
            .and_then(|r| r.get("error"))
            .and_then(extract_error_message)
            .unwrap_or_else(|| "response failed (no error detail)".to_string());
        return Some(ParsedStreamPayload::Error(msg));
    }
    if event_type.eq_ignore_ascii_case("response.incomplete") {
        return Some(incomplete_response_payload(
            value.get("response").unwrap_or(value),
        ));
    }
    // Some providers carry the error object in an SSE event: error
    if event_type.eq_ignore_ascii_case("error") {
        let msg = extract_error_message(value)
            .unwrap_or_else(|| "stream error event (no detail)".to_string());
        return Some(ParsedStreamPayload::Error(msg));
    }

    if let Some(parsed) = parse_function_call_arguments_event(event_type, value) {
        return Some(parsed);
    }
    if let Some(parsed) = parse_output_item_event(event_type, value) {
        return Some(parsed);
    }
    if let Some(parsed) = parse_content_part_event(event_type, value) {
        return Some(parsed);
    }
    if let Some(parsed) = parse_refusal_event(event_type, value) {
        return Some(parsed);
    }
    if ascii_contains(event_type, "reasoning")
        && (ascii_ends_with(event_type, ".delta") || ascii_ends_with(event_type, ".done"))
    {
        let text = extract_event_text(
            value,
            &[
                "delta",
                "text",
                "summary_text",
                "content",
                "summary",
                "reasoning",
            ],
        );
        if text.is_empty() {
            return Some(ParsedStreamPayload::Ignore);
        }
        return Some(textual_event_chunk(event_type, "", &text));
    }
    if (ascii_contains(event_type, "output_text") || ascii_contains(event_type, "content"))
        && (ascii_ends_with(event_type, ".delta") || ascii_ends_with(event_type, ".done"))
    {
        let text = extract_event_text(value, &["delta", "text", "content"]);
        if text.is_empty() {
            return Some(ParsedStreamPayload::Ignore);
        }
        return Some(textual_event_chunk(event_type, &text, ""));
    }

    if ascii_ends_with(event_type, ".done")
        || ascii_ends_with(event_type, ".added")
        || ascii_ends_with(event_type, ".part.done")
    {
        return Some(ParsedStreamPayload::Ignore);
    }

    None
}

/// Case-insensitive `contains` for an ASCII needle on a borrowed string. Avoids the
/// per-event `to_ascii_lowercase()` allocation on the SSE hot path; `eq_ignore_ascii_case`
/// leaves non-ASCII bytes unchanged, exactly matching `to_ascii_lowercase` semantics.
fn ascii_contains(haystack: &str, needle: &str) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

/// Case-insensitive `ends_with` for an ASCII needle on a borrowed string.
fn ascii_ends_with(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    h.len() >= n.len() && h[h.len() - n.len()..].eq_ignore_ascii_case(n)
}

fn parse_function_call_arguments_event(
    event_type: &str,
    value: &serde_json::Value,
) -> Option<ParsedStreamPayload> {
    if !ascii_contains(event_type, "function_call_arguments")
        || !(ascii_ends_with(event_type, ".delta") || ascii_ends_with(event_type, ".done"))
    {
        return None;
    }

    let mut tool_call = extract_function_call_item(value, extract_output_index(value));
    let arguments = extract_event_text(value, &["delta", "arguments", "text", "content"]);
    if let Some(existing) = tool_call.as_mut() {
        if !arguments.is_empty() {
            existing.function.arguments = arguments;
        }
    } else if !arguments.is_empty() {
        tool_call = Some(StreamToolCall {
            index: Some(extract_output_index(value)),
            id: extract_call_identifier(value),
            tool_type: "function".to_string(),
            function: StreamFunctionCall {
                name: extract_function_name(value),
                arguments,
            },
        });
    }

    tool_call.map(|tool_call| tool_call_event_chunk(event_type, tool_call))
}

pub(in crate::ai) fn replayable_reasoning(item: &Value, is_done_event: bool) -> bool {
    let encrypted_len = item
        .get("encrypted_content")
        .and_then(serde_json::Value::as_str)
        .map(|s| s.len())
        .unwrap_or(0);
    const REASONING_ENCRYPTED_ADDED_MIN_LEN: usize = 256;
    let has_plaintext = item
        .get("content")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|parts| {
            parts.iter().any(|part| {
                part.get("type").and_then(serde_json::Value::as_str) == Some("reasoning_text")
                    && part
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|text| !text.is_empty())
            })
        });
    (encrypted_len > 0 && (is_done_event || encrypted_len >= REASONING_ENCRYPTED_ADDED_MIN_LEN))
        || (is_done_event && has_plaintext)
}

fn parse_output_item_event(
    event_type: &str,
    value: &serde_json::Value,
) -> Option<ParsedStreamPayload> {
    if !(event_type.eq_ignore_ascii_case("response.output_item.added")
        || event_type.eq_ignore_ascii_case("response.output_item.done"))
    {
        return None;
    }

    let item = value.get("item").unwrap_or(value);
    let item_type = item
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();

    if item_type == "reasoning" {
        // Completed reasoning content can be replayed in plaintext too.
        // Encrypted added items retain the existing placeholder heuristic;
        // plaintext must wait for the authoritative done item.
        let is_done_event = event_type.eq_ignore_ascii_case("response.output_item.done");
        let is_real = replayable_reasoning(item, is_done_event);
        // The event name is the primary open/close signal; a terminal item status closes the item
        // too, so a provider that reports the final state on an `.added` line still resolves.
        let terminal_status = item
            .get("status")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|status| {
                matches!(
                    status.trim().to_ascii_lowercase().as_str(),
                    "completed" | "incomplete" | "failed"
                )
            });
        let open = !is_done_event && !terminal_status;
        return Some(ParsedStreamPayload::ReasoningItem {
            item: is_real.then(|| item.clone()),
            open,
        });
    }

    if item_type != "function_call" && item_type != "function" {
        return Some(ParsedStreamPayload::Ignore);
    }

    let Some(tool_call) = extract_function_call_item(item, extract_output_index(value)) else {
        return Some(ParsedStreamPayload::Ignore);
    };
    Some(tool_call_event_chunk(event_type, tool_call))
}

fn parse_content_part_event(
    event_type: &str,
    value: &serde_json::Value,
) -> Option<ParsedStreamPayload> {
    if !(event_type.eq_ignore_ascii_case("response.content_part.added")
        || event_type.eq_ignore_ascii_case("response.content_part.done"))
    {
        return None;
    }

    let part = value.get("part").unwrap_or(value);
    let part_type = part["type"]
        .as_str()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let text = match part_type.as_str() {
        // A few relays omit the part type, or put its text directly on the event.
        // Accept direct text fields only: nested typed content may be reasoning.
        kind if kind.is_empty()
            || (value.get("part").is_none() && kind.eq_ignore_ascii_case(event_type)) =>
        {
            crate::ai::request_protocol::untyped_response_part_text(part).to_owned()
        }
        "output_text" | "text" | "summary_text" | "reasoning_text" => {
            extract_event_text(part, &["delta", "text", "content"])
        }
        "refusal" => extract_event_text(part, &["refusal", "text"]),
        _ => return Some(ParsedStreamPayload::Ignore),
    };
    if text.is_empty() {
        return Some(ParsedStreamPayload::Ignore);
    }
    if matches!(part_type.as_str(), "summary_text" | "reasoning_text") {
        // Treat reasoning added/done parts as reasoning snapshots so
        // deduplication appends only text that has not already been seen.
        return Some(ParsedStreamPayload::SnapshotChunk(single_delta_chunk(
            "", &text,
        )));
    }
    if ascii_ends_with(event_type, ".added") {
        // content_part.added of type output_text is likewise a protocol replay: it carries the part's current
        // full text, overlapping the output_text.delta increments. It is parsed as an increment but marked as
        // a replay (ReplayedChunk); the stream layer deduplicates content by unseen suffix, avoiding visible text
        // duplication across event paths (the user-visible "answer printed twice"). output_text's .done stays
        // a SnapshotChunk (snapshot dedup already covers it).
        return Some(ParsedStreamPayload::ReplayedChunk(single_delta_chunk(
            &text, "",
        )));
    }
    Some(textual_event_chunk(event_type, &text, ""))
}

fn parse_refusal_event(event_type: &str, value: &serde_json::Value) -> Option<ParsedStreamPayload> {
    if !ascii_contains(event_type, "refusal")
        || !(ascii_ends_with(event_type, ".delta") || ascii_ends_with(event_type, ".done"))
    {
        return None;
    }

    let text = extract_event_text(value, &["delta", "text", "content", "refusal"]);
    if text.is_empty() {
        return Some(ParsedStreamPayload::Ignore);
    }
    Some(textual_event_chunk(event_type, &text, ""))
}

fn textual_event_chunk(
    event_type: &str,
    content: &str,
    reasoning_content: &str,
) -> ParsedStreamPayload {
    let chunk = stream_chunk_with_delta(StreamDelta {
        content: content.to_string(),
        reasoning_content: reasoning_content.to_string(),
        reasoning_details: String::new(),
        tool_calls: Vec::new(),
    });
    if ascii_ends_with(event_type, ".done") {
        ParsedStreamPayload::SnapshotChunk(chunk)
    } else {
        ParsedStreamPayload::Chunk(chunk)
    }
}

fn single_delta_chunk(content: &str, reasoning_content: &str) -> StreamChunk {
    stream_chunk_with_delta(StreamDelta {
        content: content.to_string(),
        reasoning_content: reasoning_content.to_string(),
        reasoning_details: String::new(),
        tool_calls: Vec::new(),
    })
}

fn tool_call_event_chunk(event_type: &str, tool_call: StreamToolCall) -> ParsedStreamPayload {
    let chunk = stream_chunk_with_delta(StreamDelta {
        content: String::new(),
        reasoning_content: String::new(),
        reasoning_details: String::new(),
        tool_calls: vec![tool_call],
    });
    if ascii_ends_with(event_type, ".done") {
        ParsedStreamPayload::SnapshotChunk(chunk)
    } else {
        ParsedStreamPayload::Chunk(chunk)
    }
}

/// Whether a Responses payload declares the response stopped rather than finished: a populated
/// `incomplete_details` block, or any status other than `completed`. Gateways differ on where the
/// terminal state is carried (a dedicated `response.incomplete` event, or the final event's own
/// payload), and a stopped response must never be read as a normal end.
pub(super) fn response_declares_incomplete(response: &serde_json::Value) -> bool {
    // The field is present-but-null on a normal completion, so presence alone must not count.
    if response
        .get("incomplete_details")
        .is_some_and(|details| !details.is_null())
    {
        return true;
    }
    response
        .get("status")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|status| !status.trim().eq_ignore_ascii_case("completed"))
}

/// Payload for a response the provider declared incomplete. `max_output_tokens` maps onto
/// `finish_reason=length`: the partial text produced so far is kept, usage stays
/// available like on a completed response, and the existing truncation ladders
/// keep reading the shape they already handle.
///
/// A *named* stop reason other than the output cap stays an error, because a retry cannot fix a
/// content filter or a server-side cancel. A stop declared without any reason (a gateway that keeps
/// a non-`completed` status while dropping `incomplete_details`) is reported as a declared stop
/// instead: nothing proves a retry is useless there, and turning it into a terminal error is what
/// ends a turn whose partial body was already produced.
fn incomplete_response_payload(response: &serde_json::Value) -> ParsedStreamPayload {
    let reason = response
        .get("incomplete_details")
        .and_then(|details| details.get("reason"))
        .and_then(serde_json::Value::as_str)
        .filter(|reason| !reason.trim().is_empty());
    if let Some(reason) = reason.filter(|reason| !reason.eq_ignore_ascii_case("max_output_tokens"))
    {
        return ParsedStreamPayload::Error(format!("response incomplete: {reason}"));
    }
    // Reaching here means the output cap (named in `reason`) or an unnamed stop. Only the output cap
    // claims `finish_reason=length`; an unnamed stop leaves the field unset, because the provider
    // never said the model hit the cap and a fabricated `length` would drive cap-specific repair
    // (halving max_tokens on a zero-output stop) for a cause that was never reported.
    let finish_reason = reason.is_some().then(|| "length".to_string());
    let mut chunk = stream_chunk_with_delta(StreamDelta::default());
    if let Some(choice) = chunk.choices.first_mut() {
        choice.finish_reason = finish_reason;
    }
    if let Some(usage) = response.get("usage") {
        chunk.usage = serde_json::from_value(usage.clone()).ok();
    }
    ParsedStreamPayload::ResponseTerminal {
        status: ResponseTerminalStatus::Incomplete,
        chunk,
        server_text: String::new(),
    }
}

fn stream_chunk_with_delta(delta: StreamDelta) -> StreamChunk {
    StreamChunk {
        choices: vec![StreamChoice {
            delta,
            message: StreamDelta::default(),
            reasoning_content: String::new(),
            reasoning_details: String::new(),
            finish_reason: None,
        }],
        usage: None,
        model: String::new(),
    }
}

pub(in crate::ai) fn extract_output_index(value: &serde_json::Value) -> usize {
    // Prefer the output_index explicitly provided by the provider
    if let Some(idx) = value
        .get("output_index")
        .and_then(serde_json::Value::as_u64)
    {
        return idx as usize;
    }
    // Derive a synthetic index from the call/item identifier when output_index
    // is absent so parallel calls can be grouped by identity. The wrapping hash
    // can overlap provider-provided indices.
    let item = value.get("item").unwrap_or(value);
    let id = extract_stringish_field(item, &["item_id", "id", "call_id"]);
    if !id.is_empty() {
        let mut hash = 10000u64;
        for byte in id.bytes() {
            hash = hash.wrapping_mul(31).wrapping_add(byte as u64);
        }
        return hash as usize;
    }
    0
}

fn extract_function_call_item(
    value: &serde_json::Value,
    fallback_index: usize,
) -> Option<StreamToolCall> {
    let item_type = value
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if !item_type.is_empty() && item_type != "function_call" && item_type != "function" {
        return None;
    }

    let name = extract_function_name(value);
    let arguments = extract_stringish_field(value, &["arguments"]);
    let id = extract_call_identifier(value);
    if name.is_empty() && arguments.is_empty() && id.is_empty() {
        return None;
    }

    Some(StreamToolCall {
        index: Some(fallback_index),
        id,
        tool_type: "function".to_string(),
        function: StreamFunctionCall { name, arguments },
    })
}

fn extract_call_identifier(value: &serde_json::Value) -> String {
    for key in ["call_id", "id", "item_id"] {
        let extracted = extract_stringish_field(value, &[key]);
        if !extracted.is_empty() {
            return extracted;
        }
    }
    String::new()
}

fn extract_function_name(value: &serde_json::Value) -> String {
    let direct = extract_stringish_field(value, &["name"]);
    if !direct.is_empty() {
        return direct;
    }
    value
        .get("function")
        .map(|function| extract_stringish_field(function, &["name"]))
        .unwrap_or_default()
}

fn extract_stringish_field(value: &serde_json::Value, keys: &[&str]) -> String {
    for key in keys {
        let Some(inner) = value.get(*key) else {
            continue;
        };
        let extracted = match inner {
            serde_json::Value::Null => String::new(),
            serde_json::Value::String(text) => text.clone(),
            other => serde_json::to_string(other).unwrap_or_default(),
        };
        if !extracted.is_empty() {
            return extracted;
        }
    }
    String::new()
}

fn extract_event_text(value: &serde_json::Value, preferred_keys: &[&str]) -> String {
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            String::new()
        }
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(items) => items
            .iter()
            .map(|item| extract_event_text(item, preferred_keys))
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(""),
        serde_json::Value::Object(map) => {
            for key in preferred_keys {
                if let Some(inner) = map.get(*key) {
                    let extracted = extract_event_text(inner, preferred_keys);
                    if !extracted.is_empty() {
                        return extracted;
                    }
                }
            }
            String::new()
        }
    }
}

/// Extracts a readable error message from a JSON value (usually the value of an `error` field).
///
/// Supported formats:
/// - `{"message": "..."}` / `{"message": "...", "type": "..."}` / `{"code": "...", "message": "..."}`
/// - `"string message"`
/// - other objects: fall back to JSON serialization
pub(in crate::ai) fn extract_error_message(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(s) => {
            if s.is_empty() {
                None
            } else {
                Some(s.clone())
            }
        }
        serde_json::Value::Object(obj) => {
            let msg = obj.get("message").and_then(|v| v.as_str());
            let typ = obj
                .get("type")
                .and_then(|v| v.as_str())
                .or_else(|| obj.get("code").and_then(|v| v.as_str()));
            match (msg, typ) {
                (Some(m), Some(t)) => Some(format!("{t}: {m}")),
                (Some(m), None) => Some(m.to_string()),
                (None, Some(t)) => Some(t.to_string()),
                (None, None) => {
                    let s = value.to_string();
                    if s == "{}" { None } else { Some(s) }
                }
            }
        }
        _ => None,
    }
}
