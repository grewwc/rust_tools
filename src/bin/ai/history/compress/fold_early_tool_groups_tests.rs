use super::*;
use crate::ai::types::{FunctionCall, ToolCall};
use rustc_hash::FxHashSet;

/// Fallback wrapper: a zero caller threshold still observes the shared floor.
fn prepare_tool_messages_structured(
    messages: &mut [Message],
    max_chars_per_msg: usize,
    keep_recent_groups: usize,
    overflow_dir: Option<&std::path::Path>,
    cwd: Option<&std::path::Path>,
    protected_tool_call_ids: &FxHashSet<String>,
) {
    super::prepare_tool_messages_structured(
        messages,
        max_chars_per_msg,
        0,
        keep_recent_groups,
        overflow_dir,
        cwd,
        protected_tool_call_ids,
    );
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

#[test]
fn plain_encrypted_reasoning_markers_survive_dedup_and_truncate() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let model = crate::ai::model_names::all()
        .iter()
        .find(|entry| entry.reasoning_encrypted_replay)
        .expect("registry must contain an encrypted replay model")
        .key
        .clone();
    let mut messages = vec![msg("user", "question")];
    let mut markers = Vec::new();
    for index in 0..5 {
        let mut assistant = msg("assistant", "same answer");
        assistant.tool_calls = (index % 2 == 1).then(Vec::new);
        let marker = encode_encrypted_reasoning_replay_state(
            &model,
            None,
            &[
                serde_json::json!({"type":"reasoning", "id":format!("rs_plain_compress_{index}"), "encrypted_content":"x".repeat(4_000)}),
            ],
        );
        assistant.reasoning_content = Some(marker.clone());
        markers.push(marker);
        messages.push(assistant);
    }
    keep_only_recent_reasoning_content(&mut messages);
    dedup_adjacent(&mut messages);
    assert_eq!(messages.len(), 6);
    assert!(emergency_cap_messages_to_fit(
        &mut messages,
        usize::MAX,
        160,
        None,
        &FxHashSet::default()
    ));
    for (message, marker) in messages[1..].iter_mut().zip(&markers) {
        assert_eq!(message.reasoning_content.as_deref(), Some(marker.as_str()));
        assert!(!truncate_mutable_field(
            message,
            MutableMessageField::Reasoning,
            marker.len(),
            None,
            FieldArchivePolicy::BestEffort
        ));
        assert_eq!(message.reasoning_content.as_deref(), Some(marker.as_str()));
    }
    // A marker larger than the whole budget must remain intact even when the
    // compression attempt cannot fit it.
    assert!(!emergency_cap_messages_to_fit(
        &mut messages,
        160,
        usize::MAX,
        None,
        &FxHashSet::default()
    ));
    for (message, marker) in messages[1..].iter().zip(&markers) {
        assert_eq!(message.reasoning_content.as_deref(), Some(marker.as_str()));
        assert!(decode_encrypted_reasoning_replay_for_model(&model, None, marker).is_some());
    }
}

fn large_fold_result(content: &str) -> String {
    format!("{content}\n{}", "fold fixture padding\n".repeat(400))
}

fn tool_result_for_fold(id: &str, content: &str) -> Message {
    if super::tool_overflow::is_preserved_tool_overflow_stub(content) || content.trim().is_empty() {
        tool_result(id, content)
    } else {
        tool_result(id, &large_fold_result(content))
    }
}

fn assistant_call(id: &str, name: &str) -> Message {
    Message {
        role: "assistant".to_string(),
        content: Value::String(String::new()),
        tool_calls: Some(vec![ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: name.to_string(),
                arguments: "{}".to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn tool_result(id: &str, content: &str) -> Message {
    Message {
        role: "tool".to_string(),
        content: Value::String(content.to_string()),
        tool_calls: None,
        tool_call_id: Some(id.to_string()),
        reasoning_content: None,
    }
}

/// Builds system + user + N (assistant tool_calls + tool results) groups in a single
/// user turn (only one user message), modeling all excess content accumulating in the current turn.
fn single_turn_with_groups(n: usize, tool_result_chars: usize) -> Vec<Message> {
    let mut messages = vec![msg("system", "system prompt"), msg("user", "干活")];
    for i in 0..n {
        let id = format!("call-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, &"x".repeat(tool_result_chars)));
    }
    messages
}

fn assert_tool_pairs_consistent(messages: &[Message]) {
    let mut assistant_ids: FxHashSet<String> = FxHashSet::default();
    for m in messages {
        if m.role == "assistant"
            && let Some(calls) = &m.tool_calls
        {
            for c in calls {
                assistant_ids.insert(c.id.clone());
            }
        }
    }
    let mut tool_ids: FxHashSet<String> = FxHashSet::default();
    for m in messages {
        if m.role == "tool"
            && let Some(id) = &m.tool_call_id
        {
            tool_ids.insert(id.clone());
        }
    }
    assert_eq!(
        assistant_ids, tool_ids,
        "every assistant.tool_calls id must have a paired tool message and vice versa"
    );
}

fn archive_file_path_from_text(text: &str) -> String {
    text.lines()
        .find_map(|line| line.trim().strip_prefix("- archive_file_path: "))
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .expect("text should contain archive_file_path")
        .to_string()
}

fn resolve_stub_locator_for_test(
    overflow_dir: &std::path::Path,
    locator: &str,
) -> std::path::PathBuf {
    crate::ai::tools::storage::file_store::session_asset_for_alias(locator, overflow_dir)
        .expect("stub locator must be a resolvable session-asset alias")
}

#[test]
fn cached_group_planner_matches_independent_window_plans() {
    let dir = std::env::temp_dir().join(format!("ai-fold-cache-{}", uuid::Uuid::new_v4()));
    let messages = single_turn_with_groups(12, 8_000);
    let protected = FxHashSet::default();
    let mut planner =
        ToolGroupFoldPlanner::new(&messages, Some(&dir), &protected, CharBudget::Payload);
    for keep_recent in [4usize, 2, 1, 0, 2] {
        let cached = planner.plan(keep_recent);
        let fresh = super::tool_groups::plan_early_tool_groups_with_budget(
            &messages,
            keep_recent,
            Some(&dir),
            &protected,
            CharBudget::Payload,
        );
        assert_eq!(
            serde_json::to_string(cached.messages()).unwrap(),
            serde_json::to_string(fresh.messages()).unwrap(),
            "messages must match for keep_recent={keep_recent}"
        );
        assert_eq!(
            cached.folded_groups(),
            fresh.folded_groups(),
            "folded count must match for keep_recent={keep_recent}"
        );
        if keep_recent == 4 {
            assert!(
                cached.folded_groups() > 0,
                "the fixture must exercise actual group folding, not a vacuous no-op"
            );
            assert!(
                cached.messages().len() < messages.len(),
                "folded output must shorten the message list"
            );
        }
        assert_eq!(
            cached.planned_archives(),
            fresh.planned_archives(),
            "archives must match for keep_recent={keep_recent}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cached_group_planner_keeps_pending_patch_read_verbatim_across_windows() {
    let dir = std::env::temp_dir().join(format!("ai-fold-cache-pending-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "改代码")];
    messages.push(assistant_call_args(
        "call-rf",
        "read_file",
        r#"{"file_path":"/a.rs"}"#,
    ));
    messages.push(tool_result_for_fold(
        "call-rf",
        "PENDING_READ_SENTINEL\nOutput preserved for non-compressible tool `read_file`.\n- file_path: /a.rs\n- use read_file to inspect exact content.",
    ));
    messages.push(assistant_call_args(
        "call-ap",
        "apply_patch",
        r#"{"file_path":"/a.rs","patch":"@@ @@\n-x\n+y\n"}"#,
    ));
    messages.push(tool_result(
        "call-ap",
        "Error: apply_patch failed: context mismatch: patch hunk could not be located.",
    ));
    for i in 0..6 {
        let id = format!("call-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result_for_fold(&id, "recent"));
    }
    let mut protected = FxHashSet::default();
    protected.insert("call-0".to_string());
    let mut planner =
        ToolGroupFoldPlanner::new(&messages, Some(&dir), &protected, CharBudget::Payload);
    let mut folded_any = false;
    for keep_recent in [4usize, 2, 1, 0, 2] {
        let cached = planner.plan(keep_recent);
        let fresh = super::tool_groups::plan_early_tool_groups_with_budget(
            &messages,
            keep_recent,
            Some(&dir),
            &protected,
            CharBudget::Payload,
        );
        assert_eq!(
            serde_json::to_string(cached.messages()).unwrap(),
            serde_json::to_string(fresh.messages()).unwrap(),
            "messages must match for keep_recent={keep_recent}"
        );
        assert_eq!(
            cached.folded_groups(),
            fresh.folded_groups(),
            "folded count must match for keep_recent={keep_recent}"
        );
        assert_eq!(
            cached.planned_archives(),
            fresh.planned_archives(),
            "archives must match for keep_recent={keep_recent}"
        );
        let has_read_file = cached.messages().iter().any(|m| {
            m.role == "assistant"
                && m.tool_calls
                    .as_ref()
                    .and_then(|calls| calls.first())
                    .map(|call| call.function.name == "read_file")
                    .unwrap_or(false)
        });
        assert!(
            has_read_file,
            "pending-patch read_file group must stay inline for keep_recent={keep_recent}"
        );
        let has_protected_call = cached.messages().iter().any(|m| {
            m.role == "assistant"
                && m.tool_calls
                    .as_ref()
                    .and_then(|calls| calls.first())
                    .map(|call| call.id == "call-0")
                    .unwrap_or(false)
        });
        assert!(
            has_protected_call,
            "protected tool_call_id group must stay inline for keep_recent={keep_recent}"
        );
        folded_any |= cached.folded_groups() > 0;
    }
    assert!(
        folded_any,
        "other groups must still fold while the cached read_file group stays verbatim"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn folded_group_archive_uses_short_content_hash_name() {
    let dir = std::env::temp_dir().join(format!("ai-fold-short-name-{}", uuid::Uuid::new_v4()));
    let messages = single_turn_with_groups(6, 8_000);
    let (folded, count) = fold_early_tool_groups(&messages, 4, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 2);
    for note in folded
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
    {
        let locator = archive_file_path_from_text(note.content.as_str().unwrap());
        let name = locator.rsplit('/').next().unwrap();
        let stem = name.strip_suffix(".md").expect("fold archive must be .md");
        assert_eq!(stem.len(), 24, "fold archive must use 24-hex names: {name}");
        assert!(stem.chars().all(|c| c.is_ascii_hexdigit()), "{name}");
        // The locator itself must be session-relative.
        assert!(
            locator.starts_with("session-asset:folded-tool-groups/"),
            "{locator}"
        );
        // The alias must still resolve to the archived file.
        assert!(resolve_stub_locator_for_test(&dir, &locator).is_file());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn recursive_file_count(path: &std::path::Path) -> usize {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                recursive_file_count(&path)
            } else {
                1
            }
        })
        .sum()
}

#[test]
fn fold_archives_assistant_bulk_and_keeps_short_results_inline() {
    for name in ["read_file", "plan"] {
        for bulk in ["exact", "encrypted", "arguments"] {
            let dir = std::env::temp_dir().join(format!(
                "ai-short-result-fold-{bulk}-{}",
                uuid::Uuid::new_v4()
            ));
            let mut assistant = assistant_call("old", name);
            let payload = "opaque assistant state ".repeat(400);
            match bulk {
                "exact" => {
                    assistant.reasoning_content =
                        Some(encode_reasoning_replay_state("synthetic-replay", &payload));
                }
                "encrypted" => {
                    assistant.reasoning_content = Some(encode_encrypted_reasoning_replay_state(
                        "synthetic-replay",
                        None,
                        &[serde_json::json!({
                            "type": "reasoning",
                            "encrypted_content": payload,
                            "summary": []
                        })],
                    ));
                }
                _ => {
                    assistant.tool_calls.as_mut().unwrap()[0].function.arguments =
                        serde_json::json!({
                            "file_path": "src/example.rs",
                            "context": payload
                        })
                        .to_string();
                }
            }
            let result = "Exit code: 101\nerror: missing input\nkeep this exact diagnostic";
            let messages = vec![
                assistant,
                tool_result("old", result),
                assistant_call("recent", name),
                tool_result("recent", "recent result"),
            ];
            let original = serde_json::to_string(&messages).unwrap();
            let plan = plan_early_tool_groups(&messages, 1, Some(&dir), &FxHashSet::default());
            assert_eq!(plan.folded_groups(), 1, "{name}, {bulk}");
            assert!(!dir.exists(), "planning must remain pure");
            assert!(plan.commit());
            let folded = plan.messages();
            let text = value_to_string(&folded[0].content);
            assert!(text.contains(result), "{name}, {bulk}: {text}");
            assert!(!text.contains("opaque assistant state"), "{text}");
            let locator = archive_file_path_from_text(&text);
            let archive =
                std::fs::read_to_string(resolve_stub_locator_for_test(&dir, &locator)).unwrap();
            assert!(archive.contains(&serde_json::to_string_pretty(&messages[..2]).unwrap()));
            assert_eq!(recursive_file_count(&dir), 1, "no per-result spill");
            assert!(messages_total_chars(folded) < messages_total_chars(&messages));
            assert_eq!(serde_json::to_string(&messages).unwrap(), original);
            assert_eq!(&folded[1..], &messages[2..]);
            assert_tool_pairs_consistent(folded);
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

#[test]
fn fold_reclaims_replay_even_when_entire_group_is_below_result_floor() {
    let dir = std::env::temp_dir().join(format!("ai-modest-replay-fold-{}", uuid::Uuid::new_v4()));
    let assistant = assistant_call_with_reasoning(
        "old",
        "read_file",
        &encode_reasoning_replay_state("synthetic-replay", &"r".repeat(2_800)),
    );
    let messages = vec![assistant, tool_result("old", "1\tfn observed() {}")];
    assert!(messages_total_chars(&messages) < super::tool_overflow::TOOL_RESULT_FOLD_MIN_CHARS);
    let (folded, count) = fold_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 1);
    assert!(value_to_string(&folded[0].content).contains("1\tfn observed() {}"));
    assert!(messages_total_chars(&folded) < messages_total_chars(&messages));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn folded_short_overflow_stub_keeps_original_locator_without_respilling() {
    let dir = std::env::temp_dir().join(format!("ai-short-stub-fold-{}", uuid::Uuid::new_v4()));
    let result = "[context-overflow-truncated] full original archived at: \
                  session-asset:overflow-history.md\n- field: content\noriginal diagnostic";
    let messages = vec![
        assistant_call_with_reasoning(
            "old",
            "execute_command",
            &encode_reasoning_replay_state("synthetic-replay", &"r".repeat(6_000)),
        ),
        tool_result("old", result),
    ];
    let (folded, count) = fold_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 1);
    let text = value_to_string(&folded[0].content);
    assert!(text.contains(result), "{text}");
    assert_eq!(
        recursive_file_count(&dir),
        1,
        "do not archive a stub as new output"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn mixed_tool_group_folds_without_short_result_veto() {
    let dir = std::env::temp_dir().join(format!("ai-mixed-result-fold-{}", uuid::Uuid::new_v4()));
    let mut assistant = assistant_call("short", "execute_command");
    assistant.tool_calls.as_mut().unwrap().push(
        assistant_call("large", "read_file")
            .tool_calls
            .unwrap()
            .remove(0),
    );
    let messages = vec![
        assistant,
        tool_result("short", "Exit code: 0\nunchanged"),
        tool_result("large", &"exact large result\n".repeat(800)),
    ];
    let (folded, count) = fold_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 1);
    let text = value_to_string(&folded[0].content);
    assert!(text.contains("Exit code: 0\nunchanged"), "{text}");
    assert_eq!(
        recursive_file_count(&dir),
        2,
        "one group and one large result archive"
    );
    assert!(messages_total_chars(&folded) < messages_total_chars(&messages));
    assert_tool_pairs_consistent(&folded);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn folded_group_keeps_short_results_past_recall_display_limit() {
    let dir = std::env::temp_dir().join(format!("ai-parallel-short-fold-{}", uuid::Uuid::new_v4()));
    let mut assistant = assistant_call_with_reasoning(
        "short-0",
        "read_file",
        &encode_reasoning_replay_state("synthetic-replay", &"r".repeat(20_000)),
    );
    for index in 1..10 {
        assistant.tool_calls.as_mut().unwrap().push(
            assistant_call(&format!("short-{index}"), "read_file")
                .tool_calls
                .unwrap()
                .remove(0),
        );
    }
    let mut messages = vec![assistant];
    for index in 0..10 {
        messages.push(tool_result(
            &format!("short-{index}"),
            &format!("exact small result {index}\nunique observation {index}"),
        ));
    }
    let (folded, count) = fold_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 1);
    let text = value_to_string(&folded[0].content);
    for message in &messages[1..] {
        assert!(text.contains(message.content.as_str().unwrap()), "{text}");
    }
    assert_eq!(recursive_file_count(&dir), 1);
    assert_tool_pairs_consistent(&folded);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn short_result_fold_requires_committed_group_archive() {
    let blocked =
        std::env::temp_dir().join(format!("ai-short-fold-blocked-{}", uuid::Uuid::new_v4()));
    std::fs::write(&blocked, "not a directory").unwrap();
    for name in ["read_file", "plan"] {
        let messages = vec![
            assistant_call_with_reasoning(
                "old",
                name,
                &encode_reasoning_replay_state("synthetic-replay", &"r".repeat(8_000)),
            ),
            tool_result("old", "exact short result"),
        ];
        for sink in [None, Some(blocked.as_path())] {
            let (folded, count) = fold_early_tool_groups(&messages, 0, sink, &FxHashSet::default());
            assert_eq!(count, 0);
            assert_eq!(folded, messages, "{name}: preserve the whole group");
            assert_tool_pairs_consistent(&folded);
        }
    }
    // Replay cannot be discarded without an archive even when its tool result
    // independently passes the ordinary per-result folding floor.
    let messages = vec![
        assistant_call_with_reasoning(
            "old",
            "plan",
            &encode_reasoning_replay_state("synthetic-replay", &"r".repeat(8_000)),
        ),
        tool_result("old", &"large result\n".repeat(800)),
    ];
    let (folded, count) = fold_early_tool_groups(&messages, 0, None, &FxHashSet::default());
    assert_eq!(count, 0);
    assert_eq!(folded, messages);
    let _ = std::fs::remove_file(blocked);
}

#[test]
fn fold_rejects_net_expansion_after_preserving_short_results() {
    let dir = std::env::temp_dir().join(format!("ai-expanding-fold-{}", uuid::Uuid::new_v4()));
    let mut assistant = assistant_call("short-0", "read_file");
    let mut messages = Vec::new();
    for index in 1..8 {
        assistant.tool_calls.as_mut().unwrap().push(
            assistant_call(&format!("short-{index}"), "read_file")
                .tool_calls
                .unwrap()
                .remove(0),
        );
    }
    messages.push(assistant);
    for index in 0..8 {
        messages.push(tool_result(&format!("short-{index}"), &"x".repeat(600)));
    }
    let plan = plan_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(plan.folded_groups(), 0);
    assert_eq!(plan.messages(), messages.as_slice());
    assert!(plan.commit());
    assert!(!dir.exists(), "rejected candidates must not write archives");
}

#[test]
fn request_compression_reclaims_old_replay_groups_with_short_results() {
    let dir = std::env::temp_dir().join(format!("ai-replay-budget-fold-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "runtime policy")];
    for index in 0..240 {
        if index == 236 {
            messages.push(msg("user", "continue the original task"));
        }
        let id = format!("call-{index}");
        let mut assistant = assistant_call_with_reasoning(
            &id,
            "execute_command",
            &encode_reasoning_replay_state(
                "synthetic-replay",
                &format!("state-{index}:{}", "r".repeat(3_600)),
            ),
        );
        assistant.tool_calls.as_mut().unwrap()[0].function.arguments =
            serde_json::json!({ "command": format!("inspect item-{index}"), "cwd": "/repo" })
                .to_string();
        messages.push(assistant);
        messages.push(tool_result(
            &id,
            &format!(
                "[context-overflow-truncated] full original archived at: \
                 session-asset:overflow-history.md\nitem-{index} observed"
            ),
        ));
    }
    let original = serde_json::to_string(&messages).unwrap();
    let recent = messages[messages.len() - 2 * KEEP_RECENT_TOOL_GROUPS..].to_vec();
    let user = messages
        .iter()
        .find(|message| message.role == "user")
        .unwrap()
        .clone();
    let outcome = compress_messages_for_context_with_outcome(
        messages.clone(),
        200_000,
        256,
        8_000,
        Some(dir.clone()),
        None,
    );
    assert!(
        outcome.before_chars > 900_000,
        "fixture must reproduce the bloated projection"
    );
    assert!(
        outcome.budget_met(),
        "{:?}: {} chars",
        outcome.status,
        outcome.after_chars
    );
    assert_eq!(outcome.status, ContextCompressionStatus::Complete);
    assert!(outcome.diagnostic().is_none());
    assert!(
        outcome.messages.ends_with(&recent),
        "the normal recent replay window remains exact when it fits after evidence archival"
    );
    assert!(
        outcome.messages.contains(&user),
        "latest user remains exact"
    );
    assert_eq!(serde_json::to_string(&messages).unwrap(), original);
    assert_tool_pairs_consistent(&outcome.messages);
    println!(
        "replay projection: {} -> {} chars; retained {} replay groups",
        outcome.before_chars,
        outcome.after_chars,
        outcome
            .messages
            .iter()
            .filter(|message| message.tool_calls.is_some())
            .count()
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn folds_early_groups_in_a_single_bloated_turn() {
    let messages = single_turn_with_groups(10, 8_000);
    let before = messages_total_chars(&messages);

    let (folded, folded_groups) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());

    // Ten groups with one result each give ten tool messages. With keep_recent_groups=4,
    // the latest four complete groups remain verbatim and the earliest six are folded.
    assert_eq!(folded_groups, 6);
    let after = messages_total_chars(&folded);
    assert!(
        after < before,
        "folding must reduce size: {after} !< {before}"
    );
    assert_tool_pairs_consistent(&folded);
}

#[test]
fn dedup_stubs_fold_instead_of_pinning_the_hard_target() {
    let dir = std::env::temp_dir().join(format!("ai-dedup-fold-{}", uuid::Uuid::new_v4()));
    let body = "same read_file body\n".repeat(116);
    let mut messages = vec![msg("system", "s"), msg("user", "repeat the same read")];
    for index in 0..60 {
        let id = format!("dup-read-{index}");
        messages.push(assistant_call(&id, "read_file"));
        messages.push(tool_result(&id, &body));
    }
    super::dedup::dedup_repeated_tool_results(&mut messages, &FxHashSet::default());
    let before = messages_total_chars(&messages);
    assert!(
        before > 120_000,
        "fixture must reproduce the pinned duplicate projection: {before}"
    );
    assert_eq!(
        messages
            .iter()
            .filter(|message| super::dedup::is_dedup_tool_stub(&message.content))
            .count(),
        59
    );

    let shrunk = shrink_messages_to_fit(
        messages.clone(),
        40_000,
        Some(dir.as_path()),
        None,
        &FxHashSet::default(),
    );
    let after = messages_total_chars(&shrunk);
    assert!(
        after <= 40_000,
        "the hard target must hold for repeated identical results: {before} -> {after}"
    );
    assert_tool_pairs_consistent(&shrunk);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn dedup_stubs_stay_verbatim_without_an_archive_to_recover_them() {
    let body = "same read_file body\n".repeat(116);
    let mut messages = vec![msg("system", "s"), msg("user", "repeat the same read")];
    for index in 0..60 {
        let id = format!("dup-read-{index}");
        messages.push(assistant_call(&id, "read_file"));
        messages.push(tool_result(&id, &body));
    }
    super::dedup::dedup_repeated_tool_results(&mut messages, &FxHashSet::default());
    assert_eq!(
        messages
            .iter()
            .filter(|message| super::dedup::is_dedup_tool_stub(&message.content))
            .count(),
        59
    );

    let shrunk =
        shrink_messages_to_fit(messages.clone(), 40_000, None, None, &FxHashSet::default());
    assert!(
        !shrunk.iter().any(|message| message
            .content
            .as_str()
            .is_some_and(|text| text.starts_with("compressed_tool_round:"))),
        "a dedup stub carries the only inline excerpt; without an archive the fold must keep it"
    );
}

#[test]
fn structured_dedup_stubs_stay_verbatim_without_an_archive() {
    let body = "same read_file body\n".repeat(116);
    let mut messages = vec![msg("system", "s"), msg("user", "repeat the same read")];
    for index in 0..60 {
        let id = format!("dup-read-{index}");
        messages.push(assistant_call(&id, "read_file"));
        messages.push(tool_result(&id, &body));
    }
    super::dedup::dedup_repeated_tool_results(&mut messages, &FxHashSet::default());
    for message in &mut messages {
        if super::dedup::is_dedup_tool_stub(&message.content) {
            let text = value_to_string(&message.content);
            message.content = serde_json::json!([{"type": "text", "text": text}]);
        }
    }

    let shrunk =
        shrink_messages_to_fit(messages.clone(), 40_000, None, None, &FxHashSet::default());
    assert!(
        !shrunk.iter().any(|message| message
            .content
            .as_str()
            .is_some_and(|text| text.starts_with("compressed_tool_round:"))),
        "structured dedup stubs must not fold without an archive"
    );
}

#[test]
fn compact_fold_guidance_keeps_each_record_self_describing_and_archived() {
    let dir = std::env::temp_dir().join(format!("ai-compact-fold-{}", uuid::Uuid::new_v4()));
    let messages = single_turn_with_groups(6, 8_000);
    let (folded, count) = fold_early_tool_groups(&messages, 4, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 2);
    let notes = folded
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
        .collect::<Vec<_>>();
    assert_eq!(notes.len(), 2);
    for (index, note) in notes.iter().enumerate() {
        let text = note.content.as_str().unwrap();
        assert!(text.starts_with("compressed_tool_round:"));
        assert!(text.contains("assistant_checkpoint:"));
        assert_eq!(text.matches("context_budget_note:").count(), 1);
        assert_eq!(text.matches("recovery_guidance:").count(), 1);
        assert!(text.contains("context_budget_note: folded for budget; not a file/command limit."));
        assert!(text.contains(
            "recovery_guidance: historical recovery is read-only; read saved archives, never replay tools/commands."
        ));
        assert!(super::folded_prune::provenance(note).is_some());
        let locator = archive_file_path_from_text(text);
        let archive =
            std::fs::read_to_string(resolve_stub_locator_for_test(&dir, &locator)).unwrap();
        let start = 2 + 2 * index;
        let exact_group = serde_json::to_string_pretty(&messages[start..start + 2]).unwrap();
        assert!(archive.contains(&exact_group));
    }
    assert_tool_pairs_consistent(&folded);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn folded_preserved_stubs_keep_exact_saved_source_for_all_policies() {
    let dir = std::env::temp_dir().join(format!("ai-direct-fold-source-{}", uuid::Uuid::new_v4()));
    // Keep the source outside the alias layout to exercise an opaque path with
    // repeated spaces and more characters than the old display truncation cap.
    let source = dir
        .join(format!("saved  {}", "a".repeat(100)))
        .join(format!("saved  {}", "b".repeat(100)))
        .join("historical  result.txt");
    std::fs::create_dir_all(source.parent().unwrap()).unwrap();
    std::fs::write(&source, "EXACT_HISTORICAL_SOURCE_SENTINEL").unwrap();
    let locator = source.to_string_lossy();
    assert!(locator.chars().count() > 240);

    for tool_name in ["tree", "plan", "read_file", "execute_command"] {
        for wrapped in [false, true] {
            let stub = format!(
                "Output preserved for tool `{tool_name}`.\n- file_path: {locator}\n- original_file_path: current-target.rs\nPreview (head):\nSAVED_PREVIEW_SENTINEL\n{}",
                "archived excerpt\n".repeat(300)
            );
            let result = if wrapped {
                format!("Recovered tool output:\n```text\n{stub}\n```")
            } else {
                stub
            };
            let messages = vec![
                assistant_call_args(
                    "saved-source",
                    tool_name,
                    r#"{"file_path":"current-target.rs"}"#,
                ),
                tool_result("saved-source", &result),
            ];
            let before = serde_json::to_value(&messages).unwrap();
            let (folded, count) =
                fold_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
            assert_eq!(count, 1, "tool={tool_name}, wrapped={wrapped}");
            assert_eq!(before, serde_json::to_value(&messages).unwrap());
            let note = folded[0].content.as_str().unwrap();
            assert!(note.contains(locator.as_ref()), "{note}");
            assert!(
                note.contains("original_file_path: current-target.rs"),
                "{note}"
            );
            assert!(
                note.contains("archive_scope: folded_tool_group_projection_messages"),
                "{note}"
            );
            assert!(note.contains("historical recovery is read-only"), "{note}");
            assert!(
                !dir.join("tool-overflow-compressed").exists(),
                "an existing stub must not be spilled again"
            );
            assert_eq!(
                std::fs::read_to_string(&source).unwrap(),
                "EXACT_HISTORICAL_SOURCE_SENTINEL"
            );
            let archive = std::fs::read_to_string(resolve_stub_locator_for_test(
                &dir,
                &archive_file_path_from_text(note),
            ))
            .unwrap();
            assert!(
                archive.contains("Missing historical detail remains\nunknown"),
                "{archive}"
            );
            assert!(
                !archive.contains("re-run the tool against the same"),
                "{archive}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn folded_pointerless_stub_keeps_history_recovery_without_guessing_an_archive() {
    let stub = "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]\nOutput preserved for tool `tree`.\n- recovery: canonical history; locate the full result using the retained task ids.\n[COMPRESSED: pointer]";
    assert!(super::tool_overflow::is_preserved_tool_overflow_stub(stub));
    let messages = vec![
        assistant_call_args_with_content(
            "pointerless",
            "tree",
            "{}",
            &"earlier narration ".repeat(400),
        ),
        tool_result("pointerless", stub),
    ];
    let (folded, count) = fold_early_tool_groups(&messages, 0, None, &FxHashSet::default());
    assert_eq!(count, 1);
    let note = folded[0].content.as_str().unwrap();
    assert!(note.contains(stub), "{note}");
    assert!(!note.contains("archive_file_path"), "{note}");
    assert!(
        note.contains("If recovery fails, missing detail stays unknown"),
        "{note}"
    );
    assert!(!note.contains("Re-run"), "{note}");
}

#[test]
fn folded_sources_after_the_eighth_tool_remain_directly_recoverable() {
    let dir = std::env::temp_dir().join(format!("ai-many-fold-sources-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut assistant = assistant_call("source-0", "tree");
    let mut calls = Vec::new();
    let mut results = Vec::new();
    let mut sources = Vec::new();
    for index in 0..10 {
        let id = format!("source-{index}");
        calls.extend(assistant_call(&id, "tree").tool_calls.unwrap());
        let source = dir.join(format!("historical  result-{index}.txt"));
        let body = format!("EXACT_SAVED_RESULT_{index}");
        std::fs::write(&source, &body).unwrap();
        let stub = format!(
            "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]\nOutput preserved for tool `tree`.\n- file_path: {}\nPreview (head):\n{}",
            source.display(),
            "preview padding\n".repeat(300)
        );
        results.push(tool_result(&id, &stub));
        sources.push((source, body));
    }
    assistant.tool_calls = Some(calls);
    let mut messages = vec![assistant];
    messages.extend(results);
    let (folded, count) = fold_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 1);
    let note = folded[0].content.as_str().unwrap();
    for (source, body) in &sources {
        assert!(note.contains(source.to_str().unwrap()), "{note}");
        assert_eq!(std::fs::read_to_string(source).unwrap(), *body);
    }
    assert!(!dir.join("tool-overflow-compressed").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn folded_saved_source_survives_a_second_fold_without_replaying_history() {
    let dir = std::env::temp_dir().join(format!("ai-repeat-fold-source-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("saved  historical result.txt");
    std::fs::write(&source, "EXACT_RESULT_BEFORE_TWO_FOLDS").unwrap();
    let stub = format!(
        "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]\nOutput preserved for tool `execute_command`.\n- file_path: {}\nPreview (head):\n{}",
        source.display(),
        "historical preview\n".repeat(300)
    );
    let messages = vec![
        assistant_call("first", "execute_command"),
        tool_result("first", &stub),
    ];
    let (mut folded, count) =
        fold_early_tool_groups(&messages, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 1);
    folded.push(assistant_call("second", "tree"));
    folded.push(tool_result_for_fold("second", "later independent result"));
    let (folded_again, count) =
        fold_early_tool_groups(&folded, 0, Some(&dir), &FxHashSet::default());
    assert_eq!(count, 1);
    let notes = folded_again
        .iter()
        .filter_map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(notes.contains(source.to_str().unwrap()), "{notes}");
    assert!(
        notes.contains("historical recovery is read-only"),
        "{notes}"
    );
    assert_eq!(
        std::fs::read_to_string(&source).unwrap(),
        "EXACT_RESULT_BEFORE_TWO_FOLDS"
    );
    assert!(!dir.join("tool-overflow-compressed").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn rejected_speculative_fold_has_no_archive_side_effects() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-rejected-fold-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "检查短结果")];
    for index in 0..5 {
        let id = format!("short-read-{index}");
        messages.push(assistant_call(&id, "read_file"));
        messages.push(tool_result(&id, "ok"));
    }
    let before = serde_json::to_string(&messages).unwrap();
    let budget = messages_total_chars(&messages).saturating_sub(1);

    let changed = fold_noncompressible_tool_groups_to_fit(
        &mut messages,
        budget,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );

    assert!(!changed, "larger fold stubs must be rejected");
    assert_eq!(serde_json::to_string(&messages).unwrap(), before);
    assert!(
        !overflow_dir.exists(),
        "planning a rejected fold must not create archives"
    );
}

#[test]
fn fold_evidence_window_is_pure_until_the_candidate_is_committed() {
    let dir = std::env::temp_dir().join(format!("ai-fold-window-plan-{}", uuid::Uuid::new_v4()));
    let messages = single_turn_with_groups(24, 8_000);
    let original = messages.clone();
    let fold = plan_early_tool_groups(&messages, 4, Some(&dir), &FxHashSet::default());
    assert!(compressed_tool_evidence_exceeds_inline_budget(
        fold.messages()
    ));
    let plan = fold.with_capped_evidence(Some(&dir));
    assert_eq!(plan.folded_groups(), 20);
    assert!(!compressed_tool_evidence_exceeds_inline_budget(
        plan.messages()
    ));
    assert!(plan.messages().ends_with(&messages[messages.len() - 8..]));
    assert!(plan.messages().iter().any(is_archive_note_message));
    assert!(!dir.exists(), "speculative window selection must not write");

    assert!(plan.commit());
    let archived = std::fs::read_to_string(dir.join(OVERFLOW_HISTORY_FILENAME)).unwrap();
    assert!(archived.contains(COMPRESSED_TOOL_EVIDENCE_MARKER));
    assert!(
        archived.contains("call-0"),
        "removed notes retain their provenance"
    );
    assert!(dir.join(FOLDED_TOOL_GROUP_ARCHIVE_DIR).is_dir());
    assert_eq!(messages, original);
    assert_tool_pairs_consistent(plan.messages());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn fold_evidence_archive_failure_preserves_the_entire_raw_projection() {
    let dir = std::env::temp_dir().join(format!("ai-fold-window-blocked-{}", uuid::Uuid::new_v4()));
    // Group archives can be committed, but the selected evidence-window append
    // cannot. Neither stage may cause the candidate to replace the raw context.
    std::fs::create_dir_all(dir.join(OVERFLOW_HISTORY_FILENAME)).unwrap();
    let mut messages = single_turn_with_groups(24, 8_000);
    let original = messages.clone();

    assert!(!fold_noncompressible_tool_groups_to_fit(
        &mut messages,
        80_000,
        Some(&dir),
        &FxHashSet::default(),
    ));
    assert_eq!(messages, original);
    assert_tool_pairs_consistent(&messages);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn accepted_fold_archives_are_idempotent_across_rebuilds() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-idempotent-fold-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "检查长结果")];
    for index in 0..8 {
        let id = format!("long-read-{index}");
        messages.push(assistant_call(&id, "read_file"));
        messages.push(tool_result(&id, &format!("{index}:{}", "x".repeat(8_000))));
    }

    let (first, first_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    let first_file_count = recursive_file_count(&overflow_dir);
    assert_eq!(first_groups, 4);
    assert!(first_file_count > 0);
    assert!(!overflow_dir.join(OVERFLOW_HISTORY_FILENAME).exists());

    let (second, second_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(second_groups, first_groups);
    assert_eq!(
        serde_json::to_string(&second).unwrap(),
        serde_json::to_string(&first).unwrap()
    );
    assert_eq!(
        recursive_file_count(&overflow_dir),
        first_file_count,
        "rebuilding the same fold must reuse content-addressed archives"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn fold_archive_failure_keeps_raw_tool_group() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-failed-fold-{}", uuid::Uuid::new_v4()));
    std::fs::write(&overflow_dir, "not a directory").unwrap();
    let mut messages = vec![msg("system", "s"), msg("user", "保留原始证据")];
    for index in 0..5 {
        let id = format!("failed-archive-read-{index}");
        messages.push(assistant_call(&id, "read_file"));
        messages.push(tool_result(&id, &"x".repeat(8_000)));
    }
    let before = serde_json::to_string(&messages).unwrap();

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );

    assert_eq!(folded_groups, 0);
    assert_eq!(serde_json::to_string(&folded).unwrap(), before);
    assert_tool_pairs_consistent(&folded);

    let _ = std::fs::remove_file(overflow_dir);
}

#[test]
fn removable_messages_are_archived_in_one_batch() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-batched-trim-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s")];
    for index in 0..20 {
        messages.push(msg(
            ROLE_INTERNAL_NOTE,
            &format!(
                "compressed_tool_round: old-{index}\n{}\n{}",
                COMPRESSED_TOOL_EVIDENCE_MARKER,
                "x".repeat(400)
            ),
        ));
    }
    for index in 0..4 {
        messages.push(msg("user", &format!("user-{index}")));
        messages.push(msg("assistant", &format!("answer-{index}")));
    }
    let budget = 1;

    assert!(trim_removable_messages_batch(
        &mut messages,
        budget,
        Some(overflow_dir.as_path()),
    ));

    let archive = std::fs::read_to_string(overflow_dir.join(OVERFLOW_HISTORY_FILENAME)).unwrap();
    assert_eq!(archive.matches("## Removed messages (verbatim)").count(), 1);
    // Body messages (plain assistant text) are archived together...
    assert!(archive.contains("answer-0"));
    assert!(archive.contains("answer-2"));
    // ...but internal notes are not appended again: their evidence already resides in individual
    // disk files, and re-archiving it would grow overflow-history.md on every compression pass.
    assert!(!archive.contains("old-0"));
    assert!(!archive.contains(COMPRESSED_TOOL_EVIDENCE_MARKER));

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn preserves_user_message_verbatim() {
    let messages = single_turn_with_groups(8, 8_000);
    let (folded, _) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());

    let user = folded
        .iter()
        .find(|m| m.role == "user")
        .expect("user message must survive");
    assert_eq!(value_to_string(&user.content), "干活");
}

#[test]
fn keeps_recent_groups_verbatim() {
    let messages = single_turn_with_groups(8, 8_000);
    let (folded, _) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());

    // Eight groups with one result each: keep the latest four complete groups and fold the first four into stubs.
    let full_tool_results = folded
        .iter()
        .filter(|m| m.role == "tool" && value_to_string(&m.content) == "x".repeat(8_000))
        .count();
    assert_eq!(full_tool_results, 4);
}

#[test]
fn no_op_when_group_count_within_keep_window() {
    let messages = single_turn_with_groups(3, 8_000);
    let (folded, folded_groups) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());

    assert_eq!(folded_groups, 0);
    assert_eq!(folded.len(), messages.len());
}

#[test]
fn interrupted_newest_anchor_does_not_consume_recent_group_slot() {
    let mut messages = single_turn_with_groups(KEEP_RECENT_TOOL_GROUPS + 1, 8_000);
    messages.push(assistant_call("interrupted-newest", "text_grep"));
    let protected_start = messages.len() - 1 - (2 * KEEP_RECENT_TOOL_GROUPS);

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        KEEP_RECENT_TOOL_GROUPS,
        None,
        &FxHashSet::default(),
    );

    assert_eq!(
        folded_groups, 1,
        "only the oldest answered group is outside the recent window"
    );
    assert!(
        folded.ends_with(&messages[protected_start..]),
        "the newest answered groups and the interrupted anchor must remain verbatim"
    );
}

#[test]
fn interrupted_group_checkpoint_does_not_claim_completed_activity() {
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-interrupted-group-fold-{}",
        uuid::Uuid::new_v4()
    ));
    let messages = vec![assistant_call_with_reasoning(
        "interrupted-only",
        "text_grep",
        &encode_reasoning_replay_state("synthetic-replay", &"r".repeat(8_000)),
    )];

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        0,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );

    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| is_compressed_tool_evidence_note(message))
        .map(|message| value_to_string(&message.content))
        .expect("interrupted group should become an evidence note");
    assert!(
        stub.contains("assistant_checkpoint: no assistant narration was persisted; reconstructed interrupted tool activity (not all tool calls have persisted results): text_grep"),
        "{stub}"
    );
    assert!(
        stub.contains("- text_grep => no tool result was persisted (interrupted or unanswered)"),
        "{stub}"
    );
    assert!(
        !stub.contains("reconstructed completed tool activity"),
        "{stub}"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

/// Group atomicity invariant: folding must handle complete tool groups, even with the most
/// aggressive `keep_recent_groups=0`, rather than split a parallel batch by flat tool-message
/// counts and expose only half its results, prompting unnecessary reruns of the other half.
#[test]
fn fold_never_crosses_recent_tool_message_protection_window() {
    let messages = single_turn_with_groups(10, 8_000);

    // keep_recent_groups=0 requests folding all ten groups.
    let (folded, folded_groups) = fold_early_tool_groups(&messages, 0, None, &FxHashSet::default());

    // Each group has one tool result; the caller retains zero groups, so all ten may be folded.
    assert_eq!(folded_groups, 10);
    let full_tool_results = folded
        .iter()
        .filter(|m| m.role == "tool" && value_to_string(&m.content) == "x".repeat(8_000))
        .count();
    assert_eq!(
        full_tool_results, 0,
        "调用方要求保留 0 组时，不应留下任何原始 tool 结果"
    );
    assert_tool_pairs_consistent(&folded);
}

#[test]
fn stub_preserves_file_path_recall_anchor() {
    let mut messages = vec![msg("system", "s"), msg("user", "干活")];
    // Early group: the read_file result is already offloaded; its file_path pointer must survive in the stub.
    messages.push(assistant_call_args_with_content(
        "call-old",
        "read_file",
        "{}",
        &"earlier activity ".repeat(400),
    ));
    messages.push(tool_result(
            "call-old",
            "Output preserved for non-compressible tool `read_file`.\n- file_path: /tmp/session/xyz.txt\n- use read_file to inspect exact content.",
        ));
    // Append enough recent groups to push the earlier group into the folding region.
    for i in 0..6 {
        let id = format!("call-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "recent"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());
    assert!(folded_groups >= 1);
    let stub_text: String = folded
        .iter()
        .filter(|m| m.role == ROLE_INTERNAL_NOTE)
        .map(|m| value_to_string(&m.content))
        .collect();
    assert!(
        stub_text.contains("/tmp/session/xyz.txt"),
        "folded stub must retain the file_path recall anchor, got: {stub_text}"
    );
}

#[test]
fn folded_read_file_group_keeps_preview_and_original_target_anchor() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-read-preview-fold-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "排查 prompt")];
    messages.push(assistant_call_args(
        "read-prompt",
        "read_file",
        r#"{"file_path":"src/bin/ai/prompt.rs","offset":1,"limit":220}"#,
    ));
    messages.push(tool_result(
        "read-prompt",
        &large_fold_result(
            "1\tuse std::{\n\
         2\t    fs,\n\
         3\t    io::{self, BufRead},\n\
         4\t    path::{Path, PathBuf},\n\
         5\t};\n\
         110\tpub(super) fn read_multi_line(&mut self) -> io::Result<Option<String>> {\n\
         111\t    use std::io::IsTerminal;\n\
         112\t    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {\n\
         113\t        return self.read_multi_line_no_tty();\n\
         114\t    }\n\
         115\t    self.read_multi_line_tui()\n\
         116\t}\n",
        ),
    ));
    for i in 0..4 {
        let id = format!("later-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
        })
        .map(|message| value_to_string(&message.content))
        .expect("folded read_file group should become evidence note");

    assert!(stub.contains("preview:"), "{stub}");
    assert!(
        stub.contains("pub(super) fn read_multi_line(&mut self) -> io::Result<Option<String>>"),
        "{stub}"
    );
    assert!(
        stub.contains("- original_file_path: src/bin/ai/prompt.rs"),
        "{stub}"
    );
    assert!(stub.contains("- original_range: lines=1..220"), "{stub}");
    assert!(stub.contains("- archive_file_path:"), "{stub}");
    assert!(
        !stub.contains("=> - file_path: "),
        "folded recall should not surface archive file as primary file_path anchor: {stub}"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

/// Second-level tool-group folding must preserve original invocation arguments already present
/// in first-level overflow stubs or reconstructible from tool calls. Otherwise only opaque internal
/// archive paths remain, which the model may reread as source and misdiagnose as missing artifacts or code.
#[test]
fn folded_archived_precision_tools_keep_original_invocation_anchors() {
    let mut messages = vec![msg("system", "s"), msg("user", "排查问题")];
    let cases = [
        (
            "read",
            "read_file",
            r#"{"file_path":"src/bin/ai/driver/turn_runtime/orchestrator.rs","offset":120,"limit":40}"#,
        ),
        (
            "command",
            "execute_command",
            r#"{"command":"git status --short","cwd":"/repo"}"#,
        ),
        ("list", "tree", r#"{"path":"src/bin/ai"}"#),
    ];
    for (id, name, arguments) in cases {
        messages.push(assistant_call_args_with_content(
            id,
            name,
            arguments,
            &"earlier activity ".repeat(400),
        ));
        let archive_path = std::path::PathBuf::from(format!("/tmp/session/{id}.txt"));
        // Omit recall lines so folding must reconstruct anchors from the tool call.
        let stub = super::tool_overflow::build_preserved_tool_overflow_stub(
            &archive_path,
            name,
            "archived result",
            &[],
        );
        assert!(super::tool_overflow::is_preserved_tool_overflow_stub(&stub));
        messages.push(tool_result(id, &stub));
    }
    for i in 0..4 {
        let id = format!("later-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "recent"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());
    assert_eq!(folded_groups, 3);
    let folded_text = folded
        .iter()
        .filter(|message| message.role == ROLE_INTERNAL_NOTE)
        .map(|message| value_to_string(&message.content))
        .collect::<Vec<_>>()
        .join("\n");

    assert!(
        folded_text
            .contains("- original_file_path: src/bin/ai/driver/turn_runtime/orchestrator.rs"),
        "{folded_text}"
    );
    assert!(
        folded_text.contains("- original_range: lines=120..159"),
        "{folded_text}"
    );
    assert!(
        folded_text.contains("- original_command: git status --short"),
        "{folded_text}"
    );
    assert!(
        folded_text.contains("- original_cwd: /repo"),
        "{folded_text}"
    );
    assert!(
        folded_text.contains("- original_path: src/bin/ai"),
        "{folded_text}"
    );
}

/// With many tool groups in one user turn, commands such as `cargo test` may leave the recent-group window.
/// Folding must retain the failure outcome and key diagnostics, with `file_path` pointing to the full log.
#[test]
fn folded_command_failure_keeps_diagnostics_and_full_output_pointer() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-command-fold-{}", uuid::Uuid::new_v4()));
    let command_output = large_fold_result(
        "Exit code: 101\n\
        Checking rust_tools v0.1.0 (/repo)\n\
        error[E0425]: cannot find value `missing` in this scope\n\
        error: could not compile `rust_tools` (bin \"a\") due to 1 previous error\n\
        test result: FAILED. 0 passed; 1 failed",
    );
    let mut messages = vec![msg("system", "s"), msg("user", "修复编译失败")];
    messages.push(assistant_call("command", "execute_command"));
    messages.push(tool_result("command", &command_output));
    // Push the command outside the latest four groups for structural folding after many reads/searches in one turn.
    for i in 0..4 {
        let id = format!("later-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains("execute_command")
        })
        .map(|message| value_to_string(&message.content))
        .expect("command group should be folded into a recall stub");
    assert!(stub.contains("Exit code: 101"), "{stub}");
    assert!(stub.contains("error[E0425]"), "{stub}");
    assert!(stub.contains("could not compile"), "{stub}");
    let path = stub
        .lines()
        .find_map(|line| line.trim().strip_prefix("- file_path: "))
        .expect("folded command must retain a full-output file path");
    let archive_path = super::tool_overflow::archived_asset_path_from_raw(path, &overflow_dir)
        .expect("stub must resolve to a session archive");
    assert_eq!(
        std::fs::read_to_string(&archive_path).expect("archived command output should be readable"),
        command_output
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

fn assistant_call_with_reasoning(id: &str, name: &str, reasoning: &str) -> Message {
    let mut m = assistant_call(id, name);
    m.reasoning_content = Some(reasoning.to_string());
    m
}

fn assistant_plain_with_reasoning(reasoning: &str) -> Message {
    Message {
        role: "assistant".to_string(),
        content: Value::String("答复".to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: Some(reasoning.to_string()),
    }
}

/// Across-turn sliding window: retain only the latest `KEEP_RECENT_TOOL_CALL_REASONING`
/// assistant reasoning entries with tool_calls, setting older ones to None; keep only the latest plain-answer reasoning.
#[test]
fn keeps_only_recent_tool_call_reasoning_across_turns() {
    assert_eq!(KEEP_RECENT_TOOL_CALL_REASONING, 3);

    let mut messages = vec![
        msg("system", "s"),
        msg("user", "干活"),
        // Earlier plain-answer reasoning is not the latest and should be dropped.
        assistant_plain_with_reasoning("early-plain"),
    ];
    // Five reasoning groups with tool_calls: drop ranks 0/1 and retain ranks 2/3/4.
    for i in 0..5 {
        let id = format!("call-{i}");
        messages.push(assistant_call_with_reasoning(
            &id,
            "text_grep",
            &format!("tc-{i}"),
        ));
        messages.push(tool_result(&id, "r"));
    }
    // The latest plain-answer reasoning should be retained.
    messages.push(assistant_plain_with_reasoning("final-plain"));

    keep_only_recent_reasoning_content(&mut messages);

    let tc_reasoning = |id: &str| -> Option<String> {
        messages
            .iter()
            .find(|m| {
                m.tool_calls
                    .as_ref()
                    .map(|calls| calls.iter().any(|c| c.id == id))
                    .unwrap_or(false)
            })
            .and_then(|m| m.reasoning_content.clone())
    };
    assert_eq!(
        tc_reasoning("call-0"),
        None,
        "rank 0 tool-call reasoning must be dropped"
    );
    assert_eq!(
        tc_reasoning("call-1"),
        None,
        "rank 1 tool-call reasoning must be dropped"
    );
    assert_eq!(tc_reasoning("call-2").as_deref(), Some("tc-2"));
    assert_eq!(tc_reasoning("call-3").as_deref(), Some("tc-3"));
    assert_eq!(tc_reasoning("call-4").as_deref(), Some("tc-4"));

    // Plain-answer reasoning: retain only the latest (final-plain), setting the earlier one to None.
    let plain_reasonings: Vec<Option<String>> = messages
        .iter()
        .filter(|m| m.role == "assistant" && m.tool_calls.is_none())
        .map(|m| m.reasoning_content.clone())
        .collect();
    assert_eq!(
        plain_reasonings,
        vec![None, Some("final-plain".to_string())]
    );
}

fn exact_replay_test_model() -> String {
    crate::ai::model_names::all()
        .into_iter()
        .filter(|model| model.reasoning_content_replay)
        .map(crate::ai::model_names::model_handle)
        .find(|model| {
            let endpoint = crate::ai::models::endpoint_for_model(model, "");
            crate::ai::models::reasoning_replay_policy(model, &endpoint)
                .tool_call_replay
                .enabled(true)
                && plaintext_reasoning_route_for_test(model).is_some()
        })
        .expect("registered model with exact plaintext tool reasoning replay")
}

#[test]
fn exact_replay_reasoning_survives_recent_reasoning_window() {
    let model = exact_replay_test_model();
    let mut messages = Vec::new();
    for i in 0..5 {
        let original = assistant_call_with_reasoning(
            &format!("glm-call-{i}"),
            "read_file",
            &format!("glm-reasoning-{i}"),
        );
        messages.push(sanitize_message_for_persisted_history_for_model(
            &model, &original,
        ));
    }

    keep_only_recent_reasoning_content(&mut messages);

    assert!(
        messages
            .iter()
            .all(|message| message.reasoning_content.is_some()),
        "exact replay 模型的跨工具 continuation state 不能被通用三轮窗口裁掉"
    );
}

#[test]
fn encrypted_replay_reasoning_survives_recent_reasoning_window() {
    let model = "muse-spark-1.2-contributor";
    let mut messages = Vec::new();
    for i in 0..5 {
        let mut assistant = assistant_call(&format!("spark-call-{i}"), "read_file");
        assistant.reasoning_content = Some(encode_encrypted_reasoning_replay_state(
            model,
            None,
            &[serde_json::json!({
                "type": "reasoning",
                "encrypted_content": format!("ENC-{i}-{}", "x".repeat(64)),
                "summary": []
            })],
        ));
        messages.push(assistant);
        messages.push(tool_result(&format!("spark-call-{i}"), "ok"));
    }

    keep_only_recent_reasoning_content(&mut messages);

    // Five tool-call reasoning entries exceed the retention window: unmarked reasoning would be trimmed,
    // but all encrypted replay state must remain byte-exact, just like exact-replay state.
    assert!(
        messages.iter().filter(|m| m.tool_calls.is_some()).all(|m| m
            .reasoning_content
            .as_deref()
            .is_some_and(|r| r.starts_with(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX))),
        "encrypted replay 状态不能被通用三轮窗口裁掉"
    );
}

#[test]
fn runtime_metadata_reasoning_is_never_truncated_or_billed() {
    let runtime = crate::ai::history::request_error_message(
        "request failed",
        &format!("internal diagnostic: {}", "sensitive detail ".repeat(400)),
    );
    let runtime_reasoning = runtime
        .reasoning_content
        .clone()
        .expect("request error metadata");
    let runtime_billable_chars = message_billable_chars(&runtime);
    let normal = assistant_plain_with_reasoning(&"ordinary reasoning ".repeat(100));
    let original = vec![runtime, normal];
    let budget = messages_total_chars(&original) - 200;

    let mut projected = original[0].clone();
    crate::ai::history::clear_runtime_message_metadata(&mut projected);
    assert_eq!(projected.reasoning_content, None);
    assert_eq!(
        message_billable_chars(&original[0]),
        message_billable_chars(&projected)
    );

    let mut direct = original[0].clone();
    assert!(!truncate_mutable_field(
        &mut direct,
        MutableMessageField::Reasoning,
        runtime_reasoning.chars().count(),
        None,
        FieldArchivePolicy::BestEffort,
    ));
    assert_eq!(
        direct.reasoning_content.as_deref(),
        Some(runtime_reasoning.as_str())
    );

    let mut hard = original.clone();
    assert!(truncate_mutable_messages_to_fit(
        &mut hard,
        budget,
        None,
        &FxHashSet::default(),
    ));
    assert_eq!(
        hard[0].reasoning_content.as_deref(),
        Some(runtime_reasoning.as_str())
    );
    assert_eq!(message_billable_chars(&hard[0]), runtime_billable_chars);
    assert!(messages_total_chars(&hard) <= budget);
    assert!(
        hard[1]
            .reasoning_content
            .as_deref()
            .is_some_and(is_context_overflow_truncated_stub),
        "ordinary reasoning must remain truncatable"
    );
    let mut projected = hard[0].clone();
    crate::ai::history::clear_runtime_message_metadata(&mut projected);
    assert_eq!(projected.reasoning_content, None);

    let mut emergency = original;
    assert!(emergency_cap_messages_to_fit(
        &mut emergency,
        usize::MAX,
        160,
        None,
        &FxHashSet::default(),
    ));
    assert_eq!(
        emergency[0].reasoning_content.as_deref(),
        Some(runtime_reasoning.as_str())
    );
    assert_eq!(
        message_billable_chars(&emergency[0]),
        runtime_billable_chars
    );
    assert!(
        emergency[1]
            .reasoning_content
            .as_deref()
            .is_some_and(is_context_overflow_truncated_stub),
        "the emergency cap must still truncate ordinary reasoning"
    );
    let mut projected = emergency[0].clone();
    crate::ai::history::clear_runtime_message_metadata(&mut projected);
    assert_eq!(projected.reasoning_content, None);
}

#[test]
fn path_c_preserves_exact_replay_reasoning_verbatim() {
    let model = exact_replay_test_model();
    let raw_reasoning = "reasoning-state-".repeat(64);
    let assistant = sanitize_message_for_persisted_history_for_model(
        &model,
        &assistant_call_with_reasoning("glm-call", "read_file", &raw_reasoning),
    );
    let encoded = assistant
        .reasoning_content
        .clone()
        .expect("exact-replay reasoning should be encoded");
    assert!(is_tool_reasoning_replay(&encoded));

    // The emergency per-field cap must not truncate marker+payload as ordinary reasoning.
    let mut per_field_capped = vec![assistant.clone(), tool_result("glm-call", "ok")];
    assert!(emergency_cap_messages_to_fit(
        &mut per_field_capped,
        usize::MAX,
        160,
        None,
        &FxHashSet::default(),
    ));
    assert_eq!(
        per_field_capped[0].reasoning_content.as_deref(),
        Some(encoded.as_str())
    );

    let mut directly_capped = assistant.clone();
    assert!(!truncate_mutable_field(
        &mut directly_capped,
        MutableMessageField::Reasoning,
        encoded.chars().count(),
        None,
        FieldArchivePolicy::BestEffort,
    ));
    assert_eq!(
        directly_capped.reasoning_content.as_deref(),
        Some(encoded.as_str())
    );

    // A live tool round still bills exact replay and cannot fit by truncating it.
    let mut live_assistant = assistant;
    let route = plaintext_reasoning_route_for_test(&model).unwrap();
    let encoded = encode_route_bound_reasoning(&model, &route, true, &raw_reasoning);
    live_assistant.reasoning_content = Some(encoded.clone());
    let mut aggregate_capped = vec![live_assistant, tool_result("glm-call", "ok")];
    assert!(!emergency_cap_messages_to_fit(
        &mut aggregate_capped,
        160,
        usize::MAX,
        None,
        &FxHashSet::default(),
    ));
    assert_eq!(
        aggregate_capped[0].reasoning_content.as_deref(),
        Some(encoded.as_str())
    );
    assert_eq!(
        decode_reasoning_replay_for_model(
            &model,
            aggregate_capped[0]
                .reasoning_content
                .as_deref()
                .expect("replay marker should remain present"),
        )
        .as_deref(),
        Some(raw_reasoning.as_str())
    );
}

#[test]
fn path_c_preserves_encrypted_replay_reasoning_verbatim() {
    let model = "muse-spark-1.2-contributor";
    let raw_items = vec![serde_json::json!({
        "type": "reasoning",
        "encrypted_content": format!("ENC-{}", "y".repeat(128)),
        "summary": []
    })];
    let mut assistant = assistant_call("spark-call", "read_file");
    assistant.reasoning_content = Some(encode_encrypted_reasoning_replay_state(
        model, None, &raw_items,
    ));
    let encoded = assistant
        .reasoning_content
        .clone()
        .expect("encrypted replay reasoning should be encoded");
    assert!(encoded.starts_with(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX));

    // The emergency per-field cap must not truncate marker+payload as ordinary reasoning.
    let mut per_field_capped = vec![assistant.clone(), tool_result("spark-call", "ok")];
    assert!(emergency_cap_messages_to_fit(
        &mut per_field_capped,
        usize::MAX,
        160,
        None,
        &FxHashSet::default(),
    ));
    assert_eq!(
        per_field_capped[0].reasoning_content.as_deref(),
        Some(encoded.as_str())
    );

    let mut directly_capped = assistant.clone();
    assert!(!truncate_mutable_field(
        &mut directly_capped,
        MutableMessageField::Reasoning,
        encoded.chars().count(),
        None,
        FieldArchivePolicy::BestEffort,
    ));
    assert_eq!(
        directly_capped.reasoning_content.as_deref(),
        Some(encoded.as_str())
    );

    // If encrypted replay alone exceeds the total budget, report failure to fit rather than create undecodable state.
    let mut aggregate_capped = vec![assistant, tool_result("spark-call", "ok")];
    assert!(!emergency_cap_messages_to_fit(
        &mut aggregate_capped,
        160,
        usize::MAX,
        None,
        &FxHashSet::default(),
    ));
    assert_eq!(
        aggregate_capped[0].reasoning_content.as_deref(),
        Some(encoded.as_str())
    );
    assert_eq!(
        decode_encrypted_reasoning_replay_for_model(model, None, encoded.as_str()),
        Some(raw_items)
    );
}

#[test]
fn encrypted_reasoning_replay_roundtrip_same_model() {
    let model = "muse-spark-1.2-contributor";
    let items = vec![
        serde_json::json!({"type":"reasoning","encrypted_content":"AAA","summary":[]}),
        serde_json::json!({"type":"reasoning","encrypted_content":"BBB","summary":[]}),
    ];
    let encoded = encode_encrypted_reasoning_replay_state(model, None, &items);
    assert!(encoded.starts_with(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX));
    // The encrypted and exact-replay prefixes must remain distinguishable.
    assert!(!encoded.starts_with(PERSISTED_REASONING_REPLAY_PREFIX));

    let decoded = decode_encrypted_reasoning_replay_for_model(model, None, &encoded)
        .expect("same-model decode should succeed");
    assert_eq!(decoded, items);
}

#[test]
fn encrypted_reasoning_replay_dedups_same_id_duplicate() {
    // The gateway sends .added (partial payload) and .done (full payload) for the same reasoning resource:
    // identical id, different encrypted_content lengths. History may persist both entries, so decoding
    // must deduplicate by id and keep the longest payload; replaying the same resource id twice triggers modelhub
    // -4003 (Duplicate item found).
    let model = "muse-spark-1.2-contributor";
    let items = vec![
        serde_json::json!({
            "type": "reasoning",
            "id": "rs_duplicate",
            "encrypted_content": "PARTIAL_908",
            "summary": []
        }),
        serde_json::json!({
            "type": "reasoning",
            "id": "rs_duplicate",
            "encrypted_content": "FULL_1720_PAYLOAD",
            "summary": []
        }),
    ];
    let encoded = encode_encrypted_reasoning_replay_state(model, None, &items);
    let decoded = decode_encrypted_reasoning_replay_for_model(model, None, &encoded)
        .expect("same-model decode should succeed");
    assert_eq!(decoded.len(), 1, "同 id 的两项必须收敛为一项");
    assert_eq!(
        decoded[0]
            .get("encrypted_content")
            .and_then(serde_json::Value::as_str),
        Some("FULL_1720_PAYLOAD"),
        "必须保留最长（完整）载荷"
    );

    // Entries with distinct ids are unaffected and all remain.
    let mixed = vec![
        serde_json::json!({"type":"reasoning","id":"rs_a","encrypted_content":"A"}),
        serde_json::json!({"type":"reasoning","id":"rs_b","encrypted_content":"B"}),
    ];
    let encoded_mixed = encode_encrypted_reasoning_replay_state(model, None, &mixed);
    let decoded_mixed = decode_encrypted_reasoning_replay_for_model(model, None, &encoded_mixed)
        .expect("same-model decode should succeed");
    assert_eq!(decoded_mixed.len(), 2);
}

#[test]
fn encrypted_reasoning_replay_rejects_cross_model() {
    let items = vec![serde_json::json!({"type":"reasoning","encrypted_content":"X"})];
    let encoded =
        encode_encrypted_reasoning_replay_state("muse-spark-1.2-contributor", None, &items);
    // Switching/falling back to another model must decode to None, never passing model A's encrypted state to B.
    assert!(decode_encrypted_reasoning_replay_for_model("gpt-5.6-terra", None, &encoded).is_none());
    // The exact-replay decoder must also reject payloads with the encrypted prefix.
    assert!(decode_reasoning_replay_for_model("muse-spark-1.2-contributor", &encoded).is_none());
}

#[test]
fn encrypted_reasoning_marker_survives_persist_sanitize() {
    let model = "muse-spark-1.2-contributor";
    let items =
        vec![serde_json::json!({"type":"reasoning","encrypted_content":"ENC","summary":[]})];
    let mut assistant = assistant_call("spark-call", "read_file");
    assistant.reasoning_content =
        Some(encode_encrypted_reasoning_replay_state(model, None, &items));

    // Persistence sanitization must preserve marked encrypted continuation state idempotently.
    let sanitized = sanitize_message_for_persisted_history_for_model(model, &assistant);
    let encoded = sanitized
        .reasoning_content
        .as_deref()
        .expect("encrypted replay marker must survive persist sanitize");
    assert!(encoded.starts_with(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX));
    assert_eq!(
        decode_encrypted_reasoning_replay_for_model(model, None, encoded),
        Some(items)
    );
}

#[test]
fn truncating_mutable_content_archives_original_field() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-truncate-field-{}", uuid::Uuid::new_v4()));
    let original = format!("prefix-{}-suffix", "x".repeat(2_000));
    let mut message = msg("assistant", &original);

    assert!(truncate_mutable_field(
        &mut message,
        MutableMessageField::Content,
        1_600,
        Some(overflow_dir.as_path()),
        FieldArchivePolicy::BestEffort,
    ));

    let truncated = value_to_string(&message.content);
    assert!(
        truncated.contains("[context-overflow-truncated] full original archived at:"),
        "{truncated}"
    );
    assert!(truncated.contains("head+tail preview"), "{truncated}");

    let archived = std::fs::read_to_string(overflow_dir.join("overflow-history.md"))
        .expect("truncated original field should be archived");
    assert!(archived.contains("- field: content"), "{archived}");
    assert!(archived.contains(&original), "{archived}");
    assert!(archived.contains("raw_message_json"), "{archived}");

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn truncating_content_refuses_empty_preview_stub_for_long_archive_paths() {
    // Long archive paths can consume the entire preview budget, leaving a path-only stub with no actual content.
    // Replacing small results (such as task_status polls) with empty previews hides the real status and
    // can cause endless polling to confirm it. Reject such truncation and preserve the original text.
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-truncate-empty-preview-{}-{}",
        "d".repeat(120),
        uuid::Uuid::new_v4()
    ));
    let original = format!("prefix-{}-suffix", "x".repeat(300));
    let mut message = msg("assistant", &original);

    assert!(!truncate_mutable_field(
        &mut message,
        MutableMessageField::Content,
        100,
        Some(overflow_dir.as_path()),
        FieldArchivePolicy::BestEffort,
    ));
    assert_eq!(value_to_string(&message.content), original);
    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn truncating_reasoning_refuses_empty_preview_stub_for_long_archive_paths() {
    // As with Content, long archive paths can exhaust the preview budget, leaving a reasoning stub with
    // only a path and no actual content. Reject truncation, preserve the original, and defer to the hard budget.
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-truncate-reasoning-empty-preview-{}-{}",
        "d".repeat(120),
        uuid::Uuid::new_v4()
    ));
    let reasoning = format!("reasoning-prefix-{}-suffix", "r".repeat(300));
    let mut message = assistant_plain_with_reasoning(&reasoning);

    assert!(!truncate_mutable_field(
        &mut message,
        MutableMessageField::Reasoning,
        100,
        Some(overflow_dir.as_path()),
        FieldArchivePolicy::BestEffort,
    ));
    assert_eq!(
        message.reasoning_content.as_deref(),
        Some(reasoning.as_str())
    );
    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn hard_budget_truncation_converges_with_archive_pointer_overhead() {
    let overflow_root =
        std::env::temp_dir().join(format!("ai-truncate-converges-{}", uuid::Uuid::new_v4()));
    let overflow_dir = overflow_root
        .join("a".repeat(40))
        .join("b".repeat(40))
        .join("c".repeat(40));
    let mut messages = vec![msg("assistant", &"x".repeat(4_000))];

    assert!(truncate_mutable_messages_to_fit(
        &mut messages,
        700,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    ));
    assert!(messages_total_chars(&messages) <= 700);
    let archive_note = messages
        .iter()
        .find(|message| is_archive_note_message(message))
        .expect("archive pointer");
    let archive_text = value_to_string(&archive_note.content);
    assert_eq!(archive_text.lines().count(), 2, "{archive_text}");

    let _ = std::fs::remove_dir_all(overflow_root);
}

#[test]
fn hard_budget_truncation_falls_back_when_archive_write_fails() {
    let blocked_dir =
        std::env::temp_dir().join(format!("ai-truncate-blocked-{}", uuid::Uuid::new_v4()));
    std::fs::write(&blocked_dir, "not a directory").expect("create blocking file");
    let overflow_dir = blocked_dir.join("session-assets");
    let mut messages = vec![msg("assistant", &"x".repeat(4_000))];

    assert!(truncate_mutable_messages_to_fit(
        &mut messages,
        600,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    ));
    assert!(messages_total_chars(&messages) <= 600);
    assert!(
        !value_to_string(&messages[0].content).contains("full original archived at:"),
        "failed archive must not leave a dangling pointer"
    );

    let _ = std::fs::remove_file(blocked_dir);
}

#[test]
fn inline_content_fallback_is_not_rearchived_as_full_original() {
    let mut message = msg("assistant", &"x".repeat(4_000));
    assert!(truncate_mutable_field(
        &mut message,
        MutableMessageField::Content,
        3_200,
        None,
        FieldArchivePolicy::BestEffort,
    ));
    let first = value_to_string(&message.content);
    assert!(first.contains("full original unavailable; do not reconstruct or guess its contents"));
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-inline-stub-{}", uuid::Uuid::new_v4()));

    assert!(truncate_mutable_field(
        &mut message,
        MutableMessageField::Content,
        first.chars().count().saturating_sub(160),
        Some(overflow_dir.as_path()),
        FieldArchivePolicy::BestEffort,
    ));
    let collapsed = value_to_string(&message.content);
    assert!(collapsed.contains("full original was not archived"));
    assert!(collapsed.contains("do not reconstruct or guess its contents"));
    assert!(!collapsed.contains("archived at:"));
    assert!(
        !overflow_dir.join(OVERFLOW_HISTORY_FILENAME).exists(),
        "a preview-only fallback must not later be represented as an archived full original"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn inline_tool_arguments_fallback_is_not_rearchived_as_full_original() {
    let mut message = assistant_call("call-w", "write_file");
    let arguments = format!(
        r#"{{"file_path":"/tmp/out.txt","content":"{}"}}"#,
        "x".repeat(4_000)
    );
    message.tool_calls.as_mut().unwrap()[0].function.arguments = arguments;
    assert!(truncate_mutable_field(
        &mut message,
        MutableMessageField::ToolArguments(0),
        800,
        None,
        FieldArchivePolicy::BestEffort,
    ));
    let first = message.tool_calls.as_ref().unwrap()[0]
        .function
        .arguments
        .clone();
    let mut legacy: Value = serde_json::from_str(&first).expect("stub must remain JSON");
    assert!(legacy.get("preview").is_none());
    let original_chars = legacy["original_chars"].clone();
    // Older persisted stubs retain a preview; minimizing one must never
    // re-archive that partial payload as if it were the full original.
    legacy["preview"] = Value::String("legacy partial arguments".repeat(100));
    let first = legacy.to_string();
    message.tool_calls.as_mut().unwrap()[0].function.arguments = first.clone();
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-inline-args-stub-{}", uuid::Uuid::new_v4()));

    assert!(truncate_mutable_field(
        &mut message,
        MutableMessageField::ToolArguments(0),
        first.chars().count().saturating_sub(160),
        Some(overflow_dir.as_path()),
        FieldArchivePolicy::BestEffort,
    ));
    let collapsed: Value =
        serde_json::from_str(&message.tool_calls.as_ref().unwrap()[0].function.arguments)
            .expect("compact fallback pointer must remain JSON");
    assert_eq!(collapsed["archive_file_path"], Value::Null);
    assert_eq!(collapsed["original_unavailable"], Value::Bool(true));
    assert_eq!(
        collapsed["recovery"],
        Value::String("do_not_reconstruct_or_guess".to_string())
    );
    assert_eq!(collapsed["original_chars"], original_chars);
    assert!(collapsed.get("preview").is_none());
    assert!(
        !overflow_dir.join(OVERFLOW_HISTORY_FILENAME).exists(),
        "a preview-only fallback must not later be represented as an archived full original"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn summary_shrink_preserves_system_order_when_archive_write_fails() {
    let blocked_dir =
        std::env::temp_dir().join(format!("ai-summary-blocked-{}", uuid::Uuid::new_v4()));
    std::fs::write(&blocked_dir, "not a directory").expect("create blocking file");
    let overflow_dir = blocked_dir.join("session-assets");
    let messages = vec![
        msg("system", "system prompt"),
        msg("assistant", &"old answer ".repeat(600)),
        msg("user", "recent request"),
    ];

    let shrunk = shrink_messages_to_fit_with_summary(
        messages,
        500,
        200,
        Some(overflow_dir.as_path()),
        None,
        &FxHashSet::default(),
    );

    assert_eq!(shrunk.len(), 3);
    assert_eq!(shrunk[0].role, "system");
    assert_eq!(shrunk[1].role, "assistant");
    assert_eq!(shrunk[2].role, "user");
    assert_eq!(value_to_string(&shrunk[0].content), "system prompt");
    assert_eq!(value_to_string(&shrunk[2].content), "recent request");

    let _ = std::fs::remove_file(blocked_dir);
}

#[test]
fn summary_shrink_without_archive_sink_preserves_removed_dialogue() {
    let messages = vec![
        msg("system", "system prompt"),
        msg("user", "earlier request"),
        msg("assistant", &"old evidence ".repeat(600)),
        msg("user", "recent request"),
    ];
    let shrunk = shrink_messages_to_fit_with_summary(
        messages.clone(),
        500,
        200,
        None,
        None,
        &FxHashSet::default(),
    );
    assert!(
        shrunk == messages,
        "no-sink removal must restore the entire pre-drop projection"
    );
}

#[test]
fn persisted_summary_excludes_prior_summary_from_new_increment() {
    let messages = vec![
        msg(
            ROLE_INTERNAL_NOTE,
            "历史摘要（自动压缩，以下为更早对话的简短语义）：\n- 更早摘要: 初始目标: 修复压缩\n- 已知结论: 保留路径",
        ),
        msg("user", "继续排查 compress.rs"),
        msg("assistant", "发现摘要递归污染"),
    ];

    let summary = build_persisted_summary_text(&messages, 2_000);

    assert!(!summary.contains("初始目标: 修复压缩"), "{summary}");
    assert!(summary.contains("compress.rs"), "{summary}");
    assert!(
        !summary.contains("更早摘要: - 更早摘要:"),
        "summary should not recursively wrap prior summaries: {summary}"
    );
}

#[test]
fn summary_model_input_drops_ephemeral_internal_notes() {
    let mut messages = vec![
        msg("user", "修复问题"),
        msg(ROLE_INTERNAL_NOTE, "self_note:\n一次性观察"),
        msg(ROLE_INTERNAL_NOTE, "tool_followup:output_truncated"),
        msg(
            ROLE_INTERNAL_NOTE,
            &format!(
                "compressed_tool_round: 1 tool calls (folded for context budget)\n{}\nevidence:\n- read_file [file: src/lib.rs] => 已读过",
                COMPRESSED_TOOL_EVIDENCE_MARKER
            ),
        ),
        msg(
            ROLE_INTERNAL_NOTE,
            "对话摘要（自动压缩，以下为早期对话要点）：\n初始目标: 保留",
        ),
        msg(
            ROLE_INTERNAL_NOTE,
            "历史摘要（自动压缩，以下为更早对话的简短语义）：\n初始目标: 应去重",
        ),
    ];

    normalize_internal_notes_for_summary_model(&mut messages);

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "user");
    let note = value_to_string(&messages[1].content);
    assert!(
        note.contains(COMPRESSED_TOOL_EVIDENCE_MARKER),
        "compressed tool evidence should survive summary input normalization: {note}"
    );
    assert!(note.contains("src/lib.rs"), "{note}");
    assert!(!note.contains("self_note"), "{note}");
    assert!(!note.contains("tool_followup"), "{note}");
    assert!(!note.contains("应去重"), "{note}");
    assert!(!messages.iter().any(is_summary_message));
}

#[test]
fn zero_budget_second_pass_preserves_existing_summary_note() {
    // A second budget pass must keep the first pass's summary and archive the
    // older raw span before dropping it, even with no budget for a new summary.
    let archive = std::env::temp_dir().join(format!("ai-zero-budget-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg(
        ROLE_INTERNAL_NOTE,
        "对话摘要（自动压缩，以下为早期对话要点）：\n初始目标: 修复压缩回归",
    )];
    for i in 0..6 {
        messages.push(msg("user", &format!("第 {i} 轮请求")));
        messages.push(msg("assistant", &format!("第 {i} 轮回答")));
    }

    let compressed =
        compress_messages_for_context(messages, 100_000, 2, 0, Some(archive.clone()), None);

    let texts: Vec<String> = compressed
        .iter()
        .map(|m| value_to_string(&m.content))
        .collect();
    assert!(
        texts.iter().any(|t| t.contains("对话摘要（自动压缩")),
        "existing summary note must survive the zero-budget second pass: {texts:?}"
    );
    assert!(texts.iter().any(|t| t.contains("第 5 轮请求")), "{texts:?}");
    assert!(texts.iter().any(|t| t.contains("第 4 轮请求")), "{texts:?}");
    assert!(
        !texts.iter().any(|t| t.contains("第 0 轮请求")),
        "older raw turns remain replaced by their summary: {texts:?}"
    );
    let archived = std::fs::read_to_string(archive.join(OVERFLOW_HISTORY_FILENAME)).unwrap();
    assert!(archived.contains("第 0 轮请求"), "{archived}");
    let _ = std::fs::remove_dir_all(archive);
}

fn assistant_call_args(id: &str, name: &str, arguments: &str) -> Message {
    let mut m = assistant_call(id, name);
    if let Some(calls) = &mut m.tool_calls {
        calls[0].function.arguments = arguments.to_string();
    }
    m
}

fn assistant_call_args_with_content(
    id: &str,
    name: &str,
    arguments: &str,
    content: &str,
) -> Message {
    let mut m = assistant_call_args(id, name, arguments);
    m.content = Value::String(content.to_string());
    m
}

#[test]
fn folded_tool_group_keeps_assistant_checkpoint_and_evidence_targets() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-evidence-fold-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "分析历史")];
    messages.push(assistant_call_args_with_content(
        "read-history",
        "read_file",
        r#"{"file_path":"0341-history.json","offset":1,"limit":120}"#,
        "已确认文件存在，下一步只统计 role 分布。",
    ));
    messages.push(tool_result(
        "read-history",
        &large_fold_result(
            "     1\t[\n     2\t{\"role\":\"user\"}\n... [truncated: showing lines 1-120 of 6393]",
        ),
    ));
    for i in 0..4 {
        let id = format!("later-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
        })
        .map(|message| value_to_string(&message.content))
        .expect("folded read group should become evidence note");

    assert!(
        stub.contains("assistant_checkpoint: 已确认文件存在，下一步只统计 role 分布。"),
        "{stub}"
    );
    assert!(stub.contains("evidence:"), "{stub}");
    assert!(
        stub.contains("context_budget_note: folded for budget; not a file/command limit."),
        "stub should explain the context-budget cause: {stub}"
    );
    assert!(
        stub.contains(
            "historical recovery is read-only; read saved archives, never replay tools/commands."
        ),
        "stub should steer historical recovery toward read-only archives: {stub}"
    );
    assert!(
        stub.contains("read_file [file: 0341-history.json; range: lines=1..120]"),
        "{stub}"
    );
    assert!(
        stub.contains("compression_decision: reuse the evidence above"),
        "{stub}"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn folded_tool_group_points_to_raw_group_archive() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-raw-group-archive-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "查找 needle")];
    messages.push(assistant_call_args_with_content(
        "grep-raw",
        "text_grep",
        r#"{"pattern":"needle","path":"src/bin/ai"}"#,
        "准备按 needle 搜索目标模块。",
    ));
    messages.push(tool_result_for_fold(
        "grep-raw",
        "src/bin/ai/example.rs:42: unique raw grep result",
    ));
    for i in 0..4 {
        let id = format!("later-raw-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content)
                    .contains("- archive_scope: folded_tool_group_projection_messages")
        })
        .map(|message| value_to_string(&message.content))
        .expect("folded group should expose an archive pointer");

    assert!(
        stub.contains("- archive_scope: folded_tool_group_projection_messages"),
        "{stub}"
    );
    let archive_locator = archive_file_path_from_text(&stub);
    let archived = std::fs::read_to_string(resolve_stub_locator_for_test(
        &overflow_dir,
        &archive_locator,
    ))
    .expect("folded group raw archive should be readable");
    assert!(archived.contains("grep-raw"), "{archived}");
    assert!(archived.contains("text_grep"), "{archived}");
    assert!(
        archived.contains("准备按 needle 搜索目标模块。"),
        "{archived}"
    );
    assert!(archived.contains("unique raw grep result"), "{archived}");
    assert!(archived.contains("raw_message_json"), "{archived}");

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn folded_lossy_group_advises_archive_read_and_archive_header_is_honest() {
    let overflow_dir = std::env::temp_dir().join(format!("ai-lossy-fold-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "查看项目结构")];
    messages.push(assistant_call("tree-lossy", "tree"));
    messages.push(tool_result_for_fold(
        "tree-lossy",
        "src\n  bin/a.rs\n  lib.rs\n  ... [truncated: 398 lines omitted]",
    ));
    for i in 0..4 {
        let id = format!("later-lossy-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
        })
        .map(|message| value_to_string(&message.content))
        .expect("folded lossy group should become evidence note");

    assert!(
        stub.contains("survived lossy summarization"),
        "lossy-only groups must explain what the archive holds: {stub}"
    );
    assert!(
        stub.contains("Read it for saved historical content; missing detail stays unknown"),
        "lossy-only groups must point at archived history and report missing detail: {stub}"
    );
    assert!(
        !stub.contains("reuse the evidence above"),
        "lossy-only groups must not claim a recoverable pointer: {stub}"
    );

    let archive_locator = archive_file_path_from_text(&stub);
    let archived = std::fs::read_to_string(resolve_stub_locator_for_test(
        &overflow_dir,
        &archive_locator,
    ))
    .expect("folded group archive should be readable");
    assert!(
        archived.starts_with("# Folded tool group (request-projection copy)"),
        "{archived}"
    );
    assert!(archived.contains("raw_message_json"), "{archived}");

    let _ = std::fs::remove_dir_all(overflow_dir);
}

/// When folding runs without an overflow dir (`overflow_dir = None`, e.g. the
/// injected `DefaultCompressor` or test paths), no archive is written and no
/// `archive_file_path` line can exist; the lossy guidance must not reference a
/// nonexistent archive and must state that the evidence lines are the only
/// inline record. Missing historical detail cannot be reconstructed by replay.
#[test]
fn lossy_fold_without_archive_does_not_reference_nonexistent_archive() {
    let mut messages = vec![msg("system", "s"), msg("user", "查看项目结构")];
    messages.push(assistant_call("tree-noarchive", "tree"));
    messages.push(tool_result_for_fold(
        "tree-noarchive",
        "src\n  bin/a.rs\n  lib.rs\n  ... [truncated: 398 lines omitted]",
    ));
    for i in 0..4 {
        let id = format!("later-noarchive-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
        })
        .map(|message| value_to_string(&message.content))
        .expect("folded lossy group should become evidence note");

    assert!(
        !stub.contains("archive_file_path"),
        "no-archive fold must not reference an archive pointer: {stub}"
    );
    assert!(
        !stub.contains("survived lossy summarization"),
        "no-archive fold must not claim archive content: {stub}"
    );
    assert!(
        stub.contains("no archive was written for this fold"),
        "no-archive fold must say the evidence lines are the only record: {stub}"
    );
    assert!(
        stub.contains("Omitted historical detail is unknown; do not replay tools to recover it."),
        "no-archive fold must fail closed instead of replaying historical actions: {stub}"
    );
    assert!(
        stub.contains(
            "The original is unavailable in this fold; do not reconstruct or guess its contents."
        ),
        "no-archive fold must forbid reconstructing omitted content: {stub}"
    );
}

/// A lossy tool result large enough (many lines, above the per-message summary
/// budget) that `prepare_tool_messages_structured` replaces it with a summary.
fn big_lossy_text(prefix: &str) -> String {
    (0..16)
        .map(|i| format!("{prefix} line {i:04} {}", "padding ".repeat(100)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Regression: the fold ladder tightens the protection window (4 -> 2 -> 1)
/// without re-running `prepare_tool_messages_structured` between rungs, so
/// groups folded at keep=2 (e.g. the 3rd/4th most recent) may still carry
/// their FULL lossy result in the request projection at fold time. The archive
/// then holds the full text, and the stub must point the model at
/// `archive_file_path` instead of blanket-telling it to re-run the tool.
#[test]
fn tightened_ladder_rung_archives_full_text_and_advises_archive_read() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-lossy-ladder-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "查看项目结构")];
    // Six lossy groups: A is oldest (outside recent-4 at prepare -> summarized),
    // B is also outside recent-4 (summarized), C and D are inside recent-4 at
    // prepare time (kept full) but outside keep=2 at fold time (folded with
    // their full text), and E/F stay inside the protected window (not folded).
    // Narration makes folding worthwhile after the old results are summarized.
    messages.push(assistant_call_args_with_content(
        "tree-A",
        "tree",
        "{}",
        &"earlier activity ".repeat(400),
    ));
    messages.push(tool_result("tree-A", &big_lossy_text("TREE-A")));
    for id in ["grep-B", "grep-C", "grep-D", "grep-E", "grep-F"] {
        messages.push(assistant_call_args_with_content(
            id,
            "text_grep",
            "{}",
            &"earlier activity ".repeat(400),
        ));
        let text = if matches!(id, "grep-E" | "grep-F") {
            "later".to_string()
        } else {
            big_lossy_text(id)
        };
        messages.push(tool_result(id, &text));
    }
    // Replicate shrink_messages_to_fit's order: prepare once with the
    // protection window (4), then fold with a tighter window (2) without any
    // re-summarization in between.
    prepare_tool_messages_structured(
        &mut messages,
        480,
        4,
        Some(overflow_dir.as_path()),
        None,
        &FxHashSet::default(),
    );
    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        2,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 4);

    let stubs: Vec<String> = folded
        .iter()
        .filter(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
        })
        .map(|message| value_to_string(&message.content))
        .collect();
    assert_eq!(stubs.len(), 4, "one evidence note per folded group");
    for stub in &stubs {
        assert!(
            stub.contains("Read it for saved historical content; missing detail stays unknown"),
            "every lossy stub must direct the model to the archive first: {stub}"
        );
    }

    // Prove the mixed archive content: summarized groups (A, B) archived only
    // the summary, while groups protected at prepare time (C, D) archived their
    // full text - so "read the archive" is the only truthful instruction.
    let archive_dir = overflow_dir.join("folded-tool-groups");
    let mut saw_full_c = false;
    for entry in std::fs::read_dir(&archive_dir).expect("archive dir should exist") {
        let archived = std::fs::read_to_string(entry.expect("entry").path())
            .expect("archive should be readable");
        if archived.contains("grep-C line 0012") {
            saw_full_c = true;
        }
        assert!(
            !archived.contains("TREE-A line 0012"),
            "summarized lossy results must not archive the full text: {archived}"
        );
        assert!(
            !archived.contains("grep-B line 0012"),
            "summarized lossy results must not archive the full text: {archived}"
        );
    }
    assert!(
        saw_full_c,
        "a keep=2-folded group that was protected at prepare time must archive its full text"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

/// Regression: the ladder can also tighten the window onto HIGH-PRECISION
/// groups (lossy_compress: Never, e.g. read_file). Prepare spills only
/// precision results outside its recent-4 window; results protected at prepare
/// time are still full text when the fold archives them (the archive JSON is
/// serialized before the fold's own spill planning, and the fold never writes
/// the stub back into the archived copy). The archive header must therefore
/// describe BOTH forms - spill stubs and verbatim full text - instead of
/// claiming every precision result appears as a stub.
#[test]
fn protected_precision_group_archives_full_text_so_header_must_not_claim_stub_only() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-precision-ladder-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "读取代码")];
    // Precision results must exceed the shared floor and be larger than their
    // spill stubs; otherwise prepare keeps the full text inline.
    let big_text = |prefix: &str| {
        (0..120)
            .map(|i| format!("{prefix} line {i:04} padding padding padding"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    // Narration makes folding worthwhile after the old results are spilled.
    messages.push(assistant_call_args_with_content(
        "read-A",
        "read_file",
        "{}",
        &"earlier activity ".repeat(400),
    ));
    messages.push(tool_result("read-A", &big_text("read-A")));
    for id in ["read-B", "read-C", "read-D", "read-E", "read-F"] {
        messages.push(assistant_call_args_with_content(
            id,
            "read_file",
            "{}",
            &"earlier activity ".repeat(400),
        ));
        let text = if matches!(id, "read-E" | "read-F") {
            "later".to_string()
        } else {
            big_text(id)
        };
        messages.push(tool_result(id, &text));
    }
    // Replicate shrink_messages_to_fit's order: prepare once with the
    // protection window (4), then fold with a tighter window (2) without any
    // re-spill/re-summarization in between.
    prepare_tool_messages_structured(
        &mut messages,
        480,
        4,
        Some(overflow_dir.as_path()),
        None,
        &FxHashSet::default(),
    );
    let (_, folded_groups) = fold_early_tool_groups(
        &messages,
        2,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 4);
    let archive_dir = overflow_dir.join("folded-tool-groups");

    let mut saw_full_c = false;
    for entry in std::fs::read_dir(&archive_dir).expect("archive dir should exist") {
        let archived = std::fs::read_to_string(entry.expect("entry").path())
            .expect("archive should be readable");
        assert!(
            archived.starts_with("# Folded tool group (request-projection copy)"),
            "{archived}"
        );
        assert!(
            archived.contains("appear here either as spill stubs")
                && archived.contains("or as their full text"),
            "archive header must describe both spill-stub and verbatim full-text forms: {archived}"
        );
        assert!(
            !archived.contains("were spilled zero-compression to `tool-overflow-compressed/` and appear\nhere as stubs"),
            "archive header must not claim every precision result is a stub: {archived}"
        );
        // Groups protected at prepare time (C, D) were still full text when the
        // archive JSON was serialized: the archived copy must be the full
        // result, not a spill stub.
        if archived.contains("read-C line 0055") {
            saw_full_c = true;
            assert!(
                !archived.contains("[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]"),
                "protected precision results must archive the full text, not a stub: {archived}"
            );
        }
        // Groups spilled by prepare (A, B) were stubs before folding: their
        // archived copy is the stub carrying the spill pointer, never the full
        // text re-archived. `line 0055` lies inside the preview-omitted middle
        // (head 4 + tail 2 of 120), so its presence proves full text.
        assert!(
            !archived.contains("read-A line 0055"),
            "prepare-spilled precision results must archive the stub, not the full text: {archived}"
        );
        assert!(
            !archived.contains("read-B line 0055"),
            "prepare-spilled precision results must archive the stub, not the full text: {archived}"
        );
    }
    assert!(
        saw_full_c,
        "a keep=2-folded precision group protected at prepare time must archive its full text"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

/// Tool-call turns often have empty assistant.content (tool_calls without narration). Reconstruct
/// activity summaries only from structured tool_calls, never promoting hidden reasoning into later model-visible facts.
#[test]
fn folded_tool_group_ignores_reasoning_when_content_empty() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-evidence-fold-reason-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "分析历史")];
    let mut call = assistant_call_args(
        "read-history",
        "read_file",
        r#"{"file_path":"0341-history.json","offset":1,"limit":120}"#,
    );
    // Leave content empty, as is typical for tool-call turns, and provide only reasoning.
    call.content = Value::String(String::new());
    call.reasoning_content = Some(
        "已确认该文件是 6393 行的会话历史；下一步只统计 role 分布，不再整文件回读。".to_string(),
    );
    messages.push(call);
    messages.push(tool_result(
        "read-history",
        &large_fold_result(
            "     1\t[\n     2\t{\"role\":\"user\"}\n... [truncated: showing lines 1-120 of 6393]",
        ),
    ));
    for i in 0..4 {
        let id = format!("later-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
        })
        .map(|message| value_to_string(&message.content))
        .expect("folded read group should become evidence note");

    assert!(stub.contains("assistant_checkpoint: no assistant narration was persisted; reconstructed completed tool activity: read_file [file: 0341-history.json; range: lines=1..120]"), "{stub}");
    assert!(
        !stub.contains("已确认该文件是 6393 行的会话历史"),
        "hidden reasoning must not be promoted into compressed context: {stub}"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn folded_tool_group_reconstructs_checkpoint_when_tool_call_has_no_text() {
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-evidence-fold-reconstructed-{}",
        uuid::Uuid::new_v4()
    ));
    let mut messages = vec![msg("system", "s"), msg("user", "分析历史")];
    let mut call = assistant_call_args(
        "read-history",
        "read_file",
        r#"{"file_path":"0341-history.json","offset":1,"limit":120}"#,
    );
    call.content = Value::Null;
    call.reasoning_content = None;
    call.tool_calls
        .as_mut()
        .expect("assistant call should contain tool calls")
        .push(ToolCall {
            id: "opaque-call".to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: "opaque_tool".to_string(),
                arguments: r#"{"payload":"DO_NOT_SURFACE_RAW_ARGUMENTS"}"#.to_string(),
            },
        });
    messages.push(call);
    messages.push(tool_result_for_fold(
        "read-history",
        "     1\t[\n     2\t{\"role\":\"user\"}\n... [truncated: showing lines 1-120 of 6393]",
    ));
    messages.push(tool_result_for_fold("opaque-call", "opaque result"));
    for i in 0..4 {
        let id = format!("later-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
        })
        .map(|message| value_to_string(&message.content))
        .expect("folded read group should become evidence note");

    assert!(
        stub.contains("assistant_checkpoint: no assistant narration was persisted; reconstructed completed tool activity: read_file [file: 0341-history.json; range: lines=1..120]; opaque_tool"),
        "{stub}"
    );
    assert!(
        !stub.contains("DO_NOT_SURFACE_RAW_ARGUMENTS"),
        "generic tool arguments must not be copied into the checkpoint: {stub}"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn current_turn_identical_reread_folds_earlier_copy_and_keeps_newest_raw() {
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-current-turn-precision-{}",
        uuid::Uuid::new_v4()
    ));
    let content = (1..=120)
        .map(|line| format!("{line:>6}\tlet value_{line} = {line};\n"))
        .collect::<String>();
    let mut messages = vec![
        msg("system", "system prompt"),
        msg("user", "当前轮读取后应直接修复"),
    ];
    messages.push(assistant_call_args(
        "read-1",
        "read_file",
        r#"{"file_path":"src/lib.rs","offset":1,"limit":120}"#,
    ));
    messages.push(tool_result("read-1", &content));
    messages.push(assistant_call_args(
        "read-2",
        "read_file",
        r#"{"file_path":"src/lib.rs","offset":1,"limit":120}"#,
    ));
    messages.push(tool_result("read-2", &content));

    let (compressed, _, _) = mid_turn_compress(messages, 2_000, Some(&overflow_dir), None);
    let results = compressed
        .iter()
        .filter(|message| message.role == "tool")
        .map(|message| value_to_string(&message.content))
        .collect::<Vec<_>>();

    // Content deduplication also covers current-turn precision-protected read_file results: fold older
    // byte-identical copies into stubs pointing to the latest raw full-text copy. This preserves the
    // latest-result-is-raw precision invariant while preventing duplicate full-text buildup within one turn.
    assert_eq!(
        results.len(),
        2,
        "两个 read_file 结果仍在：较早副本折叠为 stub、最新副本 raw"
    );
    assert!(
        results[0].contains("[deduped: byte-identical")
            && results[0].contains("No need to re-read"),
        "较早的逐字节相同副本应折叠为回指最新副本的 stub，实际: {}",
        &results[0][..results[0].len().min(160)]
    );
    assert!(
        results[0].contains("canonical_message_index"),
        "stub 应回指最新 raw 副本的 message index"
    );
    assert_eq!(results[1], content, "最新副本保持 raw 全文");
    assert!(
        !results[1].contains("[deduped:") && !results[1].contains("Output preserved for tool"),
        "最新 precision 输出必须保持 raw: {}",
        &results[1][..results[1].len().min(160)]
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn mid_turn_compress_preserves_current_reasoning_only_retry_marker() {
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-reasoning-retry-marker-{}",
        uuid::Uuid::new_v4()
    ));
    let retry_marker = "[reasoning-only-retry]\nAutomatic recovery attempt 1/2";
    let mut messages = vec![
        msg("system", "system prompt"),
        msg("user", "当前轮必须继续生成最终回答"),
        msg(ROLE_INTERNAL_NOTE, retry_marker),
    ];
    for index in 0..10 {
        let id = format!("grep-{index}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, &"old tool evidence\n".repeat(500)));
    }

    let (compressed, before, after) = mid_turn_compress(messages, 2_000, Some(&overflow_dir), None);

    assert!(after < before, "test must exercise the compression path");
    assert!(
        compressed.iter().any(|message| {
            message.role == ROLE_INTERNAL_NOTE && message.content.as_str() == Some(retry_marker)
        }),
        "current-turn retry marker must survive mid-turn compression"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn current_turn_task_wait_is_protected_from_path_c_lossy_truncation() {
    let messages = vec![
        msg("system", "system prompt"),
        msg("user", "等待并采用子任务结论"),
        assistant_call("wait-1", "task_wait"),
        tool_result("wait-1", &"aggregated conclusion\n".repeat(600)),
    ];

    let precision_ids = current_turn_precision_tool_call_ids(&messages);
    let lossless_ids = current_turn_lossless_tool_call_ids(&messages);

    assert!(
        !precision_ids.contains("wait-1"),
        "task_wait must not consume the precision inline budget"
    );
    assert!(
        lossless_ids.contains("wait-1"),
        "Path C must preserve task_wait instead of truncating its conclusion"
    );
}

#[test]
fn synthetic_only_history_protects_non_compressible_tool_results() {
    let messages = vec![
        msg("system", "background session bootstrap"),
        assistant_call("read-1", "read_file"),
        tool_result("read-1", &"source evidence\n".repeat(800)),
        assistant_call("wait-1", "task_wait"),
        tool_result("wait-1", &"subagent conclusion\n".repeat(800)),
    ];

    let precision_ids = current_turn_precision_tool_call_ids(&messages);
    let lossless_ids = current_turn_lossless_tool_call_ids(&messages);

    assert!(
        precision_ids.contains("read-1"),
        "a history without a real user boundary is one conservative synthetic turn"
    );
    assert!(
        lossless_ids.contains("read-1") && lossless_ids.contains("wait-1"),
        "Path C must not truncate non-compressible results in a synthetic-only history"
    );
}

#[test]
fn leading_compressed_tool_evidence_notes_are_not_immortal_prefix_context() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-leading-tool-evidence-{}", uuid::Uuid::new_v4()));
    let compressed_note = format!(
        "compressed_tool_round: 1 tool calls (folded for context budget)\n{}\nassistant_checkpoint: <empty; no persisted decision before these tool calls>\nevidence:\n- read_file [file: src/lib.rs] => {}",
        COMPRESSED_TOOL_EVIDENCE_MARKER,
        "x".repeat(1_200)
    );
    let mut messages = vec![
        msg("system", "system prompt"),
        msg(
            ROLE_INTERNAL_NOTE,
            "历史摘要（自动压缩，以下为更早对话的简短语义）：\n初始目标: 修复上下文压缩",
        ),
    ];
    for _ in 0..8 {
        messages.push(msg(ROLE_INTERNAL_NOTE, &compressed_note));
    }
    for i in 0..4 {
        messages.push(msg("user", &format!("旧问题 {i}")));
        messages.push(msg("assistant", "旧回答"));
    }
    messages.push(msg("user", "当前问题必须保留"));

    let trim_idx = first_trim_candidate(&messages, 2_000)
        .expect("leading compressed evidence should be eligible for trimming");
    assert_eq!(
        value_to_string(&messages[trim_idx].content),
        compressed_note,
        "summary/system prefix should stay protected, but compressed tool evidence should not"
    );

    let (compressed, before, after) = mid_turn_compress(messages, 2_000, Some(&overflow_dir), None);
    assert!(after < before, "compression should make progress");
    assert!(
        compressed.iter().any(|message| message.role == "user"
            && message.content.as_str() == Some("当前问题必须保留")),
        "latest user message must remain protected"
    );
    let remaining_evidence = compressed
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
        .count();
    assert!(
        remaining_evidence < 8,
        "stale compressed evidence notes should not remain an immortal prefix"
    );
    // Do not re-archive internal notes: their evidence already resides in folded-group files.
    // The archive may be absent when no body messages are trimmed; if present, it must not contain note text.
    let archived =
        std::fs::read_to_string(overflow_dir.join("overflow-history.md")).unwrap_or_default();
    assert!(!archived.contains("compressed_tool_round"), "{archived}");
    assert!(
        !archived.contains(COMPRESSED_TOOL_EVIDENCE_MARKER),
        "{archived}"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn compressed_tool_evidence_has_independent_inline_budget() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-bounded-tool-evidence-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "system prompt"), msg("user", "分析长工具链")];
    for index in 0..24 {
        messages.push(msg(
            ROLE_INTERNAL_NOTE,
            &format!(
                "compressed_tool_round: 1 tool calls (folded for context budget)\n{}\nassistant_checkpoint: checkpoint-{index:02}\nevidence:\n- read_file => {}",
                COMPRESSED_TOOL_EVIDENCE_MARKER,
                "x".repeat(900)
            ),
        ));
    }
    assert!(compressed_tool_evidence_exceeds_inline_budget(&messages));

    // Even far below the global 100K budget, tool evidence should shrink proactively to its own 12K cap.
    let compressed = compress_messages_for_context(
        messages,
        100_000,
        256,
        8_000,
        Some(overflow_dir.clone()),
        None,
    );
    let evidence = compressed
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
        .map(|message| value_to_string(&message.content))
        .collect::<Vec<_>>();
    let inline_chars = compressed
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
        .map(message_billable_chars)
        .sum::<usize>();

    assert!(inline_chars <= MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS);
    assert!(evidence.iter().any(|text| text.contains("checkpoint-23")));
    assert!(!evidence.iter().any(|text| text.contains("checkpoint-00")));
    assert_eq!(
        compressed
            .iter()
            .filter(|message| is_archive_note_message(message))
            .count(),
        1
    );
    let archived = std::fs::read_to_string(overflow_dir.join("overflow-history.md"))
        .expect("older evidence should be archived before removal");
    assert!(archived.contains("checkpoint-00"), "{archived}");
    assert!(!archived.contains("checkpoint-23"), "{archived}");

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn persisted_shrink_caps_evidence_created_during_the_same_pass() {
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-persisted-post-fold-evidence-cap-{}",
        uuid::Uuid::new_v4()
    ));
    let mut messages = vec![msg("system", "system prompt"), msg("user", "older turn")];
    for index in 0..32 {
        let id = format!("persisted-{index}");
        let args = serde_json::json!({
            "pattern": format!("{index}:{}", "x".repeat(8_000))
        })
        .to_string();
        messages.push(assistant_call_args(&id, "text_grep", &args));
        messages.push(tool_result_for_fold(&id, "matching line"));
    }
    messages.push(msg("user", "latest turn"));

    let compressed = compress_messages_for_context(
        messages,
        80_000,
        256,
        8_000,
        Some(overflow_dir.clone()),
        None,
    );
    let inline_chars = compressed
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
        .map(message_billable_chars)
        .sum::<usize>();

    assert!(
        compressed.iter().any(is_compressed_tool_evidence_note),
        "the oversized history should exercise the folded-evidence producer"
    );
    assert!(inline_chars <= MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS);
    let archived = std::fs::read_to_string(overflow_dir.join("overflow-history.md"))
        .expect("evidence created above the inline cap should be archived");
    assert!(archived.contains(COMPRESSED_TOOL_EVIDENCE_MARKER));

    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn mid_turn_shrink_caps_evidence_created_during_the_same_pass() {
    let overflow_dir = std::env::temp_dir().join(format!(
        "ai-mid-turn-post-fold-evidence-cap-{}",
        uuid::Uuid::new_v4()
    ));
    let mut messages = vec![msg("system", "system prompt"), msg("user", "current turn")];
    for index in 0..32 {
        let id = format!("mid-turn-{index}");
        let args = serde_json::json!({
            "pattern": format!("{index}:{}", "x".repeat(8_000))
        })
        .to_string();
        messages.push(assistant_call_args(&id, "text_grep", &args));
        messages.push(tool_result_for_fold(&id, "matching line"));
    }

    let (compressed, before_chars, after_chars) =
        mid_turn_compress(messages, 80_000, Some(&overflow_dir), None);
    let inline_chars = compressed
        .iter()
        .filter(|message| is_compressed_tool_evidence_note(message))
        .map(message_billable_chars)
        .sum::<usize>();

    assert!(after_chars < before_chars);
    assert!(
        compressed.iter().any(is_compressed_tool_evidence_note),
        "the oversized turn should exercise the folded-evidence producer"
    );
    assert!(inline_chars <= MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS);
    let archived = std::fs::read_to_string(overflow_dir.join("overflow-history.md"))
        .expect("evidence created above the inline cap should be archived");
    assert!(archived.contains(COMPRESSED_TOOL_EVIDENCE_MARKER));

    let _ = std::fs::remove_dir_all(overflow_dir);
}

/// Compressed command groups must retain invocation arguments. "Succeeded with no output" alone cannot
/// identify the author/date/cwd combination already checked, so the model may repeat the same git log investigation.
#[test]
fn folded_command_keeps_invocation_for_empty_success() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-command-invocation-{}", uuid::Uuid::new_v4()));
    let command = r#"git log --all --author="wangwenchao.129" --since="2026-07-22 00:00" --until="2026-07-23 00:00""#;
    let mut messages = vec![msg("system", "s"), msg("user", "审查今天的改动")];
    messages.push(assistant_call_args(
        "git-log",
        "execute_command",
        r#"{"command":"git log --all --author=\"wangwenchao.129\" --since=\"2026-07-22 00:00\" --until=\"2026-07-23 00:00\"","cwd":"/data01/AeolusLLM"}"#,
    ));
    messages.push(tool_result(
        "git-log",
        &"(command succeeded with exit code 0 and produced no output)\n".repeat(100),
    ));
    for i in 0..4 {
        let id = format!("later-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "later"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert_eq!(folded_groups, 1);
    let stub = folded
        .iter()
        .find(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && value_to_string(&message.content).contains("execute_command")
        })
        .map(|message| value_to_string(&message.content))
        .expect("command group should be folded into a recall stub");
    assert!(stub.contains(&format!("command: {command}")), "{stub}");
    assert!(stub.contains("cwd: /data01/AeolusLLM"), "{stub}");
    assert!(stub.contains(COMPRESSED_TOOL_EVIDENCE_MARKER), "{stub}");
    assert!(
        stub.contains("command succeeded with exit code 0 and produced no output"),
        "{stub}"
    );
    assert!(
        stub.contains("compression_decision: reuse the evidence above; recover exact historical text only by reading its saved source."),
        "{stub}"
    );

    let _ = std::fs::remove_dir_all(overflow_dir);
}

/// After apply_patch fails, the latest read_file result for that path must not be folded; otherwise,
/// missing exact context can cause another patch failure and a loop of rereads followed by failures.
#[test]
fn preserves_read_file_for_pending_patch_path() {
    let overflow_dir =
        std::env::temp_dir().join(format!("ai-pending-patch-fold-{}", uuid::Uuid::new_v4()));
    let mut messages = vec![msg("system", "s"), msg("user", "改代码")];
    // Early read_file invocation reads /a.rs, which apply_patch will reference.
    messages.push(assistant_call_args(
        "call-rf",
        "read_file",
        r#"{"file_path":"/a.rs"}"#,
    ));
    messages.push(tool_result_for_fold(
        "call-rf",
        "PENDING_READ_SENTINEL\nOutput preserved for non-compressible tool `read_file`.\n- file_path: /a.rs\n- use read_file to inspect exact content.",
    ));
    // apply_patch fails for /a.rs, leaving the patch pending.
    messages.push(assistant_call_args(
        "call-ap",
        "apply_patch",
        r#"{"file_path":"/a.rs","patch":"@@ @@\n-x\n+y\n"}"#,
    ));
    messages.push(tool_result(
        "call-ap",
        "Error: apply_patch failed: context mismatch: patch hunk could not be located.",
    ));
    // Append enough recent groups to push the earlier interactions into the folding region.
    for i in 0..6 {
        let id = format!("call-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result_for_fold(&id, "recent"));
    }

    let (folded, folded_groups) = fold_early_tool_groups(
        &messages,
        4,
        Some(overflow_dir.as_path()),
        &FxHashSet::default(),
    );
    assert!(
        folded_groups >= 1,
        "at least one apply_patch/grep group must fold"
    );
    // The read_file group must remain verbatim, not become a ROLE_INTERNAL_NOTE stub.
    let rf = folded
        .iter()
        .find(|m| {
            m.role == "assistant"
                && m.tool_calls
                    .as_ref()
                    .and_then(|cs| cs.first())
                    .map(|c| c.function.name == "read_file")
                    .unwrap_or(false)
        })
        .expect("pending-patch 路径的 read_file 组不应被折叠");
    let _ = rf; // Assert only that it exists and its role remains assistant.
    assert_tool_pairs_consistent(&folded);
    let group_archive_dir = overflow_dir.join(FOLDED_TOOL_GROUP_ARCHIVE_DIR);
    let archive = std::fs::read_dir(&group_archive_dir)
        .expect("other folded groups should create content-addressed archives")
        .filter_map(Result::ok)
        .filter_map(|entry| std::fs::read_to_string(entry.path()).ok())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !archive.contains("PENDING_READ_SENTINEL"),
        "pending-patch read group must not be archived while it remains inline"
    );
    let _ = std::fs::remove_dir_all(overflow_dir);
}

#[test]
fn preserves_read_file_for_each_pending_path_from_multi_file_patch() {
    let mut messages = vec![msg("system", "s"), msg("user", "批量改代码")];
    messages.push(assistant_call_args(
        "call-rf-a",
        "read_file",
        r#"{"file_path":"/a.rs"}"#,
    ));
    messages.push(tool_result(
        "call-rf-a",
        "Output preserved for non-compressible tool `read_file`.\n- file_path: /a.rs\n- use read_file to inspect exact content.",
    ));
    messages.push(assistant_call_args(
        "call-rf-b",
        "read_file",
        r#"{"file_path":"/b.rs"}"#,
    ));
    messages.push(tool_result(
        "call-rf-b",
        "Output preserved for non-compressible tool `read_file`.\n- file_path: /b.rs\n- use read_file to inspect exact content.",
    ));
    messages.push(assistant_call_args(
        "call-ap",
        "apply_patch",
        r#"{"patch":"*** Begin Patch\n*** Update File: /a.rs\n@@\n-old_a\n+new_a\n*** Update File: /b.rs\n@@\n-old_b\n+new_b\n*** End Patch"}"#,
    ));
    messages.push(tool_result(
        "call-ap",
        "Error: apply_patch failed: failed while preparing patch for /b.rs: context mismatch: patch hunk could not be located.",
    ));
    for i in 0..6 {
        let id = format!("call-multi-{i}");
        messages.push(assistant_call(&id, "text_grep"));
        messages.push(tool_result(&id, "recent"));
    }

    let (folded, _) = fold_early_tool_groups(&messages, 4, None, &FxHashSet::default());
    for target in ["/a.rs", "/b.rs"] {
        let preserved = folded.iter().any(|m| {
            m.role == "assistant"
                && m.tool_calls
                    .as_ref()
                    .and_then(|cs| cs.first())
                    .map(|c| {
                        c.function.name == "read_file"
                            && c.function.arguments.contains(&format!("\"{target}\""))
                    })
                    .unwrap_or(false)
        });
        assert!(
            preserved,
            "pending multi-file patch path {target} should be preserved"
        );
    }
    assert_tool_pairs_consistent(&folded);
}

#[test]
fn removes_only_byte_identical_overlap_from_an_aged_read_file_result() {
    let mut messages = vec![
        assistant_call_args(
            "older",
            "read_file",
            r#"{"file_path":"/a.rs","offset":1,"limit":3}"#,
        ),
        tool_result("older", "     1\tone\n     2\ttwo\n     3\tthree"),
        assistant_call_args(
            "later",
            "read_file",
            r#"{"file_path":"/a.rs","offset":2,"limit":3}"#,
        ),
        tool_result("later", "     2\ttwo\n     3\tthree\n     4\tfour"),
    ];
    let signatures = rustc_hash::FxHashMap::from_iter([
        (
            "older".to_string(),
            (
                "read_file".to_string(),
                r#"{"file_path":"/a.rs","offset":1,"limit":3}"#.to_string(),
            ),
        ),
        (
            "later".to_string(),
            (
                "read_file".to_string(),
                r#"{"file_path":"/a.rs","offset":2,"limit":3}"#.to_string(),
            ),
        ),
    ]);

    dedup_overlapping_read_file_results(
        &mut messages,
        &signatures,
        &FxHashSet::default(),
        &FxHashSet::default(),
    );

    let earlier = value_to_string(&messages[1].content);
    assert!(earlier.contains("overlap dedup: 2"), "{earlier}");
    assert!(earlier.contains("1\tone"), "{earlier}");
    assert!(!earlier.contains("2\ttwo"), "{earlier}");
    assert_eq!(
        value_to_string(&messages[3].content),
        "     2\ttwo\n     3\tthree\n     4\tfour"
    );
}

#[test]
fn retains_overlap_when_the_file_changed_between_reads() {
    let mut messages = vec![
        assistant_call_args("older", "read_file", r#"{"file_path":"/a.rs"}"#),
        tool_result("older", "     1\tone\n     2\tbefore"),
        assistant_call_args("later", "read_file", r#"{"file_path":"/a.rs"}"#),
        tool_result("later", "     2\tafter\n     3\tthree"),
    ];
    let signatures = rustc_hash::FxHashMap::from_iter([
        (
            "older".to_string(),
            (
                "read_file".to_string(),
                r#"{"file_path":"/a.rs"}"#.to_string(),
            ),
        ),
        (
            "later".to_string(),
            (
                "read_file".to_string(),
                r#"{"file_path":"/a.rs"}"#.to_string(),
            ),
        ),
    ]);

    dedup_overlapping_read_file_results(
        &mut messages,
        &signatures,
        &FxHashSet::default(),
        &FxHashSet::default(),
    );

    assert_eq!(
        value_to_string(&messages[1].content),
        "     1\tone\n     2\tbefore"
    );
}

/// Progressive folding windows start at maximum protection and decrease but **never reach 0**:
/// retain at least one recent tool group verbatim so the latest structured tool context never becomes a stub.
#[test]
fn progressive_fold_windows_never_reach_zero() {
    let windows = progressive_fold_windows();
    assert_eq!(
        *windows.first().unwrap(),
        KEEP_RECENT_TOOL_GROUPS,
        "sequence must start at the max protection window"
    );
    assert_eq!(
        *windows.last().unwrap(),
        MIN_KEEP_RECENT_TOOL_GROUPS,
        "sequence must end at the minimum protection window, not 0"
    );
    assert!(
        windows.iter().all(|&w| w >= MIN_KEEP_RECENT_TOOL_GROUPS),
        "no window may drop below the minimum (was {windows:?})"
    );
    assert!(
        !windows.contains(&0),
        "window 0 folds the most recent tool interaction into a stub (was {windows:?})"
    );
    // Strictly decrease so every step expands the folding region rather than doing no work.
    assert!(
        windows.windows(2).all(|pair| pair[0] > pair[1]),
        "windows must be strictly decreasing (was {windows:?})"
    );
}

#[test]
fn context_compaction_state_is_model_visible_and_idempotent() {
    let mut messages = vec![
        msg("system", "system"),
        msg("user", "finish the investigation"),
    ];

    upsert_context_compaction_state(&mut messages);
    upsert_context_compaction_state(&mut messages);

    let notes = messages
        .iter()
        .filter(|message| is_context_compaction_state(message))
        .collect::<Vec<_>>();
    assert_eq!(
        notes.len(),
        1,
        "repeated compaction must update one state note"
    );
    let user_index = messages
        .iter()
        .position(|message| message.role == "user")
        .expect("test setup has user message");
    let note_index = messages
        .iter()
        .position(is_context_compaction_state)
        .expect("compaction state note should be inserted");
    assert!(
        note_index > user_index,
        "compaction state note must stay after the latest user message"
    );

    let content = value_to_string(&notes[0].content);
    assert!(content.contains("passed the runtime budget guard"));
    assert!(content.contains("does not mean the model context is full"));
    assert!(content.contains("original_file_path"));
}

#[test]
fn persisted_replay_overhead_is_exempt_from_history_budget() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let model = crate::ai::model_names::all()
        .into_iter()
        .find(|entry| entry.reasoning_encrypted_replay)
        .expect("registry must contain an encrypted replay model")
        .key
        .clone();
    let marker = encode_encrypted_reasoning_replay_state(
        &model,
        None,
        &[serde_json::json!({
            "type": "reasoning",
            "id": "rs_budget_overhead",
            "encrypted_content": "x".repeat(40_000),
        })],
    );
    let mut messages = vec![msg("user", "keep working")];
    for index in 0..2 {
        let mut call = assistant_call(&format!("call_replay_{index}"), "read_file");
        call.reasoning_content = Some(marker.clone());
        messages.push(call);
        messages.push(tool_result(
            &format!("call_replay_{index}"),
            &format!("current tool evidence {index}"),
        ));
    }

    let replay_chars = messages
        .iter()
        .map(billed_persisted_reasoning_replay_chars)
        .sum::<usize>();
    assert!(replay_chars > 40_000);
    let budget_chars = messages_history_budget_chars(&messages);
    assert!(budget_chars < 2_000);
    assert_eq!(budget_chars, messages_total_chars(&messages) - replay_chars);

    // The editable history fits a 2k budget only when replay overhead is
    // excluded; without the exemption the replay would drive folding/truncation.
    let root = std::env::temp_dir().join(format!("ai-replay-budget-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let outcome =
        compress_messages_for_context_with_outcome(messages, 2_000, 0, 0, Some(root.clone()), None);
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        outcome.budget_met(),
        "replay overhead must not consume the editable history budget: {outcome:?}"
    );
    assert_eq!(outcome.messages.len(), 5);
    assert_eq!(
        outcome
            .messages
            .iter()
            .map(billed_persisted_reasoning_replay_chars)
            .sum::<usize>(),
        replay_chars
    );
    for index in 0..2 {
        let id = format!("call_replay_{index}");
        let content = outcome
            .messages
            .iter()
            .find(|message| {
                message.role == "tool" && message.tool_call_id.as_deref() == Some(id.as_str())
            })
            .map(|message| value_to_string(&message.content))
            .unwrap_or_default();
        assert_eq!(content, format!("current tool evidence {index}"));
    }
}

#[test]
fn history_budget_excludes_older_replay_with_keep_last() {
    let marker = encode_encrypted_reasoning_replay_state(
        "fixture-model",
        None,
        &[serde_json::json!({
            "type": "reasoning",
            "id": "rs_keep_last_overhead",
            "encrypted_content": "x".repeat(4_000),
        })],
    );
    let mut older_reply = assistant_plain_with_reasoning(&marker);
    older_reply.content = Value::String("older answer".into());
    let mut newer_reply = assistant_plain_with_reasoning(&marker);
    newer_reply.content = Value::String("newer answer".into());
    let messages = vec![
        msg("user", "older question"),
        older_reply,
        msg("user", "newer question"),
        newer_reply,
    ];
    assert!(messages_total_chars(&messages) > 5_000);
    assert!(messages_history_budget_chars(&messages) < 200);

    let root = std::env::temp_dir().join(format!("ai-replay-keep-last-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let outcome =
        compress_messages_for_context_with_outcome(messages, 1_000, 1, 0, Some(root.clone()), None);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(outcome.status, ContextCompressionStatus::Complete);
    assert!(outcome.budget_met(), "{outcome:?}");
    assert!(messages_history_budget_chars(&outcome.messages) <= 1_000);
    let kept_replies: Vec<_> = outcome
        .messages
        .iter()
        .filter(|message| message.role == "assistant")
        .collect();
    assert_eq!(kept_replies.len(), 1);
    assert_eq!(
        kept_replies[0].reasoning_content.as_deref(),
        Some(marker.as_str())
    );
}

#[test]
fn history_budget_folds_replay_groups_and_stays_met() {
    let marker = encode_encrypted_reasoning_replay_state(
        "fixture-model",
        None,
        &[serde_json::json!({
            "type": "reasoning",
            "id": "rs_fold_overhead",
            "encrypted_content": "x".repeat(4_000),
        })],
    );
    let mut messages = vec![msg("user", "audit")];
    for index in 0..8 {
        let id = format!("call_replay_group_{index}");
        let mut call = assistant_call(&id, "read_file");
        call.tool_calls.as_mut().unwrap()[0].function.arguments =
            serde_json::json!({"file_path": "x".repeat(2_000)}).to_string();
        call.reasoning_content = Some(marker.clone());
        messages.push(call);
        messages.push(tool_result(&id, "ok"));
    }
    let initial_budget = messages_history_budget_chars(&messages);
    let max_chars = initial_budget - 3_000;
    let root = std::env::temp_dir().join(format!("ai-replay-fold-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let outcome = compress_messages_for_context_with_outcome(
        messages,
        max_chars,
        0,
        0,
        Some(root.clone()),
        None,
    );
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(
        outcome.status,
        ContextCompressionStatus::Complete,
        "initial={initial_budget} max={max_chars} after={} len={} diag={:?}",
        messages_history_budget_chars(&outcome.messages),
        outcome.messages.len(),
        outcome.diagnostic(),
    );
    assert!(outcome.budget_met(), "{outcome:?}");
    assert!(messages_history_budget_chars(&outcome.messages) <= max_chars);
    let remaining_replay = outcome
        .messages
        .iter()
        .filter(|message| {
            message.role == "assistant"
                && message.reasoning_content.as_deref() == Some(marker.as_str())
        })
        .count();
    assert!(
        remaining_replay < 8,
        "shrinking must be able to fold replay-carrying groups without crediting stale replay"
    );
}

#[test]
fn history_budget_keeps_recent_turn_window_under_replay_overhead() {
    let marker = encode_encrypted_reasoning_replay_state(
        "fixture-model",
        None,
        &[serde_json::json!({
            "type": "reasoning",
            "id": "rs_turn_window_replay",
            "encrypted_content": "x".repeat(20_000),
        })],
    );
    let mut messages = Vec::new();
    for index in 0..3 {
        messages.push(msg("user", &format!("question {index}")));
        let mut answer = msg("assistant", "answer");
        answer.reasoning_content = Some(marker.clone());
        messages.push(answer);
    }
    assert!(messages_total_chars(&messages) > KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS);
    assert!(messages_history_budget_chars(&messages) <= KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS);
    let budget = 10_000;
    assert_eq!(keep_recent_user_turns_when_trimming(&messages, budget), 1);
    assert_eq!(
        keep_recent_user_turns_when_trimming_with_budget(&messages, budget, CharBudget::History),
        3
    );
}

#[test]
fn outcome_budget_met_tracks_the_accounting_mode_used_by_the_shrinker() {
    let marker = encode_encrypted_reasoning_replay_state(
        "fixture-model",
        None,
        &[serde_json::json!({
            "type": "reasoning",
            "id": "rs_outcome_mode",
            "encrypted_content": "x".repeat(4_000),
        })],
    );
    let mut answer = msg("assistant", "answer");
    answer.reasoning_content = Some(marker);
    let messages = vec![msg("user", "question"), answer];
    let protected = rustc_hash::FxHashSet::default();
    let payload = shrink_messages_to_fit_with_summary_outcome(
        messages.clone(),
        100,
        0,
        None,
        None,
        &protected,
    );
    assert!(!payload.budget_met(), "{payload:?}");
    let history = shrink_messages_to_fit_with_summary_outcome_with_budget(
        messages,
        100,
        0,
        None,
        None,
        &protected,
        CharBudget::History,
    );
    assert!(history.budget_met(), "{history:?}");
}
