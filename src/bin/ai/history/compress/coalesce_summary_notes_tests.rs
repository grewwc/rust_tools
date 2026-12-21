//! Regression coverage for merging legacy summary/archive notes.
//!
//! Preserve distinct summary bodies and archive paths while collapsing duplicates.
//! Histories already satisfying the policy must remain unchanged.

use super::*;

fn note(content: &str) -> Message {
    Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(content.to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn msg(role: &str, content: &str) -> Message {
    Message {
        role: role.to_string(),
        content: Value::String(content.to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn summary_note(body: &str) -> Message {
    note(&format!("长期记忆摘要（压缩保留）:\n{body}"))
}

fn archive_note() -> Message {
    note("长期记忆归档: 见 overflow-history.md（原文已归档）")
}

/// A normal summary + archive note pair must not be rewritten (the return value must equal the input item by item, avoiding pointless persistence).
#[test]
fn coalesce_leaves_small_histories_untouched() {
    let input = vec![
        msg("system", "sys"),
        msg("user", "hi"),
        summary_note("目标 A"),
        archive_note(),
        msg("assistant", "ok"),
    ];
    let out = coalesce_accumulated_summary_notes(input.clone());
    assert_eq!(out, input, "正常 note 对不应触发折叠");
}

/// Even without a summary, two identical archive pointers must converge; covers the minimal reproduction
/// where two identical `internal_note`s appear at the start of a history file.
#[test]
fn coalesce_dedups_two_identical_archive_notes() {
    let input = vec![archive_note(), archive_note(), msg("user", "继续")];
    let out = coalesce_accumulated_summary_notes(input);

    assert_eq!(
        out.iter().filter(|m| is_archive_note_message(m)).count(),
        1,
        "相同归档指针应只保留一条"
    );
    assert!(out.iter().any(|m| m.role == "user"));
}

/// Different archive paths may come from session import/migration and must not be deleted just to clean up context.
#[test]
fn coalesce_preserves_distinct_archive_notes() {
    let first = archive_note();
    let second = note("长期记忆归档: 见 imported-overflow-history.md（原文已归档）");
    let input = vec![first, second, msg("user", "继续")];
    let out = coalesce_accumulated_summary_notes(input.clone());

    assert_eq!(out, input, "不同归档指针必须全部保留");
}

/// The writer itself must be idempotent and must not rely on the next request entry to clean up the duplicate note it just produced.
#[test]
fn archive_note_insertion_is_idempotent() {
    let archive_text = value_to_string(&archive_note().content);
    let mut messages = vec![summary_note("目标 A"), archive_note(), msg("user", "继续")];

    insert_archive_note_if_missing(&mut messages, archive_text);

    assert_eq!(
        messages
            .iter()
            .filter(|m| is_archive_note_message(m))
            .count(),
        1,
        "重复注入相同归档指针必须是 no-op"
    );
}

/// Multiple stacked "summary + archive" note pairs should fold into one merged summary + one archive pointer,
/// keeping every distinct summary body (lossless).
#[test]
fn coalesce_merges_accumulated_notes_losslessly() {
    let input = vec![
        msg("system", "sys"),
        summary_note("目标 A"),
        archive_note(),
        summary_note("目标 B"),
        archive_note(),
        summary_note("目标 C"),
        archive_note(),
        msg("user", "继续"),
        msg("assistant", "好的"),
    ];
    let out = coalesce_accumulated_summary_notes(input);

    let summaries: Vec<&Message> = out.iter().filter(|m| is_summary_message(m)).collect();
    assert_eq!(summaries.len(), 1, "多条摘要应被折叠为一条");
    let archives: Vec<&Message> = out.iter().filter(|m| is_archive_note_message(m)).collect();
    assert_eq!(archives.len(), 1, "多条归档指针应去重为一条");

    // All three distinct targets are kept (lossless).
    let merged = value_to_string(&summaries[0].content);
    assert!(merged.contains("目标 A"), "merged={merged}");
    assert!(merged.contains("目标 B"), "merged={merged}");
    assert!(merged.contains("目标 C"), "merged={merged}");

    // Non-summary/archive messages are kept as-is, in the same order.
    assert_eq!(out.first().map(|m| m.role.as_str()), Some("system"));
    assert!(
        out.iter()
            .any(|m| m.role == "user" && value_to_string(&m.content) == "继续")
    );
    assert!(
        out.iter()
            .any(|m| m.role == "assistant" && value_to_string(&m.content) == "好的")
    );
}

/// Duplicate bodies are kept once, deduplicated while preserving order.
#[test]
fn coalesce_dedups_identical_summary_bodies() {
    let input = vec![
        summary_note("同一目标"),
        archive_note(),
        summary_note("同一目标"),
        archive_note(),
        summary_note("同一目标"),
        archive_note(),
    ];
    let out = coalesce_accumulated_summary_notes(input);
    let summaries: Vec<&Message> = out.iter().filter(|m| is_summary_message(m)).collect();
    assert_eq!(summaries.len(), 1);
    let merged = value_to_string(&summaries[0].content);
    // "Same target" should appear only once (deduplicated).
    assert_eq!(merged.matches("同一目标").count(), 1, "merged={merged}");
}

/// The merged summary note must still be recognized by `is_summary_message` -- otherwise, after one fold,
/// the next round treats it as "new content" again, meaning the duplicate guard was not really fixed.
#[test]
fn coalesced_summary_is_recognized_by_guard() {
    let input = vec![
        summary_note("目标 A"),
        archive_note(),
        summary_note("目标 B"),
        archive_note(),
        summary_note("目标 C"),
        archive_note(),
    ];
    let out = coalesce_accumulated_summary_notes(input);
    let summary = out
        .iter()
        .find(|m| is_summary_message(m))
        .expect("应有合并摘要");
    // Idempotence: folding the already-folded result again leaves the note count unchanged.
    let again = coalesce_accumulated_summary_notes(out.clone());
    assert_eq!(
        again
            .iter()
            .filter(|m| is_summary_or_archive_note(m))
            .count(),
        out.iter().filter(|m| is_summary_or_archive_note(m)).count(),
        "折叠应幂等"
    );
    assert!(is_summary_note_text(&value_to_string(&summary.content)));
}
