use super::*;
use crate::ai::request::responses_stream::{extract_output_index, replayable_reasoning};
use serde_json::Value;

fn is_call(item: &Value) -> bool {
    matches!(item["type"].as_str(), Some("function_call" | "function"))
}

fn unfinished(item: &Value) -> bool {
    item["status"]
        .as_str()
        .is_some_and(|s| !s.eq_ignore_ascii_case("completed"))
}

fn has_arguments(item: &Value) -> bool {
    item["arguments"]
        .as_str()
        .is_some_and(|args| !args.trim().is_empty())
}

fn record_layout(content: &mut StreamContentState, index: u64, item: &Value) {
    if item["type"] != "reasoning" || replayable_reasoning(item, true) {
        content.response_layout.record(index, item);
    }
}

/// Track argument progress separately from the provider's confirmation of each call.
pub(super) fn observe_response_item(name: &str, value: &Value, content: &mut StreamContentState) {
    let item = value.get("item").unwrap_or(value);
    let added = name.eq_ignore_ascii_case("response.output_item.added");
    let done = name.eq_ignore_ascii_case("response.output_item.done");
    let args_delta = name.eq_ignore_ascii_case("response.function_call_arguments.delta");
    let args_done = name.eq_ignore_ascii_case("response.function_call_arguments.done");
    if (is_call(item) && (added || done)) || args_delta || args_done {
        content.responses_calls_seen = true;
        let index = extract_output_index(value);
        // A gateway may omit arguments on a redundant done after an already
        // confirmed snapshot, but an empty frame cannot confirm an open call.
        let missing_snapshot = (done || args_done)
            && !has_arguments(item)
            && (content.open_response_calls.contains(&index)
                || !content.tool_calls_map.contains_key(&index));
        if added || args_delta || (done && unfinished(item)) || missing_snapshot {
            if content.open_response_calls.insert(index) {
                content.mark_output_started();
                content.open_output_items += 1;
            }
        } else if content.open_response_calls.remove(&index) {
            content.generation_finished_at = Some(Instant::now());
            content.open_output_items = content.open_output_items.saturating_sub(1);
        }
    }
    if done && let Some(index) = value["output_index"].as_u64() {
        record_layout(content, index, item);
    }
    if name.eq_ignore_ascii_case("response.completed")
        && let Some(output) = value.get("response").unwrap_or(value)["output"].as_array()
    {
        // A full terminal output array is authoritative for calls. Never execute a
        // dangling earlier builder or use its partial arguments in place of the snapshot.
        if content.responses_calls_seen {
            content.tool_calls_map.clear();
            content.open_output_items = content
                .open_output_items
                .saturating_sub(content.open_response_calls.len());
            content.open_response_calls.clear();
        }
        content.response_layout = Default::default();
        for (index, item) in output.iter().enumerate() {
            if item["type"] == "reasoning"
                && replayable_reasoning(item, true)
                && (item.get("id").is_some() || !content.reasoning_items.contains(item))
            {
                content.reasoning_items.push(item.clone());
            }
            record_layout(content, index as u64, item);
            if is_call(item) {
                content.responses_calls_seen = true;
                if unfinished(item) || !has_arguments(item) {
                    content.open_response_calls.insert(index);
                }
            }
        }
        crate::ai::history::compress::dedup_reasoning_items_by_id(&mut content.reasoning_items);
    }
}
