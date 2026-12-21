//! `tool_call_id`-aware unit tests for `dedup_adjacent`.
//!
//! Parallel invocations may return identical text; deduplication must match
//! `tool_call_id` to preserve assistant/tool pairing.

use super::*;
use crate::ai::types::{FunctionCall, ToolCall};

fn tool_result(id: &str, content: &str) -> Message {
    Message {
        role: "tool".to_string(),
        content: Value::String(content.to_string()),
        tool_calls: None,
        tool_call_id: Some(id.to_string()),
        reasoning_content: None,
    }
}

fn assistant_call(id: &str, tool_name: &str, arguments: &str) -> Message {
    Message {
        role: "assistant".to_string(),
        content: Value::String(String::new()),
        tool_calls: Some(vec![ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: tool_name.to_string(),
                arguments: arguments.to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn structured_tool_result(id: &str, text: &str, reference_path: &str) -> Message {
    let mut message = tool_result(id, text);
    message.content = serde_json::json!([
        {"type": "reference", "kind": "file", "name": "result.txt", "path": reference_path},
        {"type": "text", "text": text},
    ]);
    message
}

/// Parallel batch: two different `tool_call_id`s returning identical content
/// must both be kept.
#[test]
fn keeps_parallel_tool_results_with_different_call_ids() {
    let mut messages = vec![tool_result("call_A", "done"), tool_result("call_B", "done")];
    dedup_adjacent(&mut messages);
    assert_eq!(
        messages.len(),
        2,
        "different tool_call_id must not be deduped"
    );
    assert_eq!(messages[0].tool_call_id.as_deref(), Some("call_A"));
    assert_eq!(messages[1].tool_call_id.as_deref(), Some("call_B"));
}

/// Same `tool_call_id` plus identical content is a true duplicate and should be
/// deduped to one.
#[test]
fn drops_genuine_duplicate_with_same_call_id() {
    let mut messages = vec![tool_result("call_A", "done"), tool_result("call_A", "done")];
    dedup_adjacent(&mut messages);
    assert_eq!(
        messages.len(),
        1,
        "same tool_call_id + same content is a real dup"
    );
    assert_eq!(messages[0].tool_call_id.as_deref(), Some("call_A"));
}

#[test]
fn keeps_adjacent_tool_results_with_different_content() {
    let mut messages = vec![
        tool_result("call_A", "result-1"),
        tool_result("call_B", "result-2"),
    ];
    dedup_adjacent(&mut messages);
    assert_eq!(messages.len(), 2);
}

#[test]
fn dedup_repeated_tool_results_preserves_changed_output_for_same_signature() {
    let arguments = r#"{"pattern":"needle","path":"src"}"#;
    let mut messages = vec![
        assistant_call("grep-old", "text_grep", arguments),
        tool_result("grep-old", "src/old.rs:1: needle"),
        assistant_call("grep-new", "text_grep", arguments),
        tool_result("grep-new", "src/new.rs:2: needle"),
    ];

    dedup_repeated_tool_results(&mut messages, &Default::default());

    assert_eq!(messages[1].content.as_str(), Some("src/old.rs:1: needle"));
    assert_eq!(messages[3].content.as_str(), Some("src/new.rs:2: needle"));
    assert!(
        !messages
            .iter()
            .any(|message| super::dedup::is_dedup_tool_stub(&message.content))
    );
}

#[test]
fn dedup_repeated_tool_results_compares_content_after_hash_match() {
    let arguments = r#"{"file_path":"src/lib.rs"}"#;
    let mut messages = vec![
        assistant_call("read-old", "read_file", arguments),
        structured_tool_result("read-old", "same rendered text", "/tmp/old-result.txt"),
        assistant_call("read-new", "read_file", arguments),
        structured_tool_result("read-new", "same rendered text", "/tmp/new-result.txt"),
    ];
    let old_content = messages[1].content.clone();
    let new_content = messages[3].content.clone();
    assert_eq!(value_to_string(&old_content), value_to_string(&new_content));

    dedup_repeated_tool_results(&mut messages, &Default::default());

    assert_eq!(messages[1].content, old_content);
    assert_eq!(messages[3].content, new_content);
}

#[test]
fn dedup_repeated_tool_results_folds_byte_identical_output_for_same_signature() {
    let arguments = r#"{"pattern":"needle","path":"src"}"#;
    let mut messages = vec![
        assistant_call("grep-old", "text_grep", arguments),
        tool_result("grep-old", "src/lib.rs:3: needle"),
        assistant_call("grep-new", "text_grep", arguments),
        tool_result("grep-new", "src/lib.rs:3: needle"),
    ];

    dedup_repeated_tool_results(&mut messages, &Default::default());

    let older = messages[1].content.as_str().unwrap();
    assert!(older.starts_with("[deduped: identical `text_grep` call"));
    assert!(older.contains("canonical_tool_call_id: grep-new"));
    assert_eq!(messages[3].content.as_str(), Some("src/lib.rs:3: needle"));
}
