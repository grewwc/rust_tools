//! Tests for the `completion_gate` cluster.

use super::super::*;
use super::common::*;

#[test]
fn completion_and_outstanding_gates_keep_independent_reopens() {
    let mutation = test_tool_call(
        "call_patch",
        "apply_patch",
        serde_json::json!({
            "patch": "*** Begin Patch\n*** Update File: /tmp/project/lib.rs\n@@\n-old\n+new\n*** End Patch"
        }),
    );
    let evidence_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_patch", "Successfully patched 1 file."),
    ];
    let (mut app, base) =
        super::outstanding::test_app_with_session_and_tools(&["apply_patch", "execute_command"]);
    super::outstanding::two_step_plan(&app);
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = evidence_messages.clone();
    let mut turn_messages = evidence_messages;
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;
    const FINAL_RESPONSE: &str = "已修复。";
    let mut turn_had_tool_error = false;

    let final_response = || {
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            assistant_text: FINAL_RESPONSE.to_string(),
            skip_response_drain: true,
            ..Default::default()
        })
    };
    let first_step = handle_iteration_execution(
        &mut app,
        "fix the bug",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        final_response(),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        true,
        2,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(matches!(first_step, TurnLoopStep::Continue));
    assert!(final_assistant_text.is_empty());
    assert!(!final_assistant_recorded);
    assert_eq!(terminal_dedupe_candidate, None);
    assert_eq!(
        messages
            .iter()
            .filter(|message| {
                message.role == ROLE_INTERNAL_NOTE
                    && message
                        .content
                        .as_str()
                        .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_REQUIRED_MARKER))
            })
            .count(),
        1
    );

    let second_step = handle_iteration_execution(
        &mut app,
        "fix the bug",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        final_response(),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        true,
        3,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(matches!(second_step, TurnLoopStep::Continue));
    assert!(final_assistant_text.is_empty());
    assert!(!final_assistant_recorded);
    assert_eq!(terminal_dedupe_candidate, None);

    for step in 1..=2 {
        crate::ai::tools::plan_state::update_plan_step(
            &app,
            step,
            crate::ai::tools::plan_state::StepStatus::Done,
            None,
        )
        .unwrap();
    }
    let third_step = handle_iteration_execution(
        &mut app,
        "fix the bug",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        final_response(),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        true,
        4,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(matches!(third_step, TurnLoopStep::Break));
    assert!(final_assistant_recorded);
    assert!(final_assistant_text.starts_with("已修复。"));
    assert!(final_assistant_text.contains(COMPLETION_EVIDENCE_WARNING));
    assert_eq!(
        terminal_dedupe_candidate.as_deref(),
        Some(final_assistant_text.as_str()),
        "only the accepted final, including its runtime warning, is committed to the terminal"
    );
    assert!(messages.iter().any(|message| {
        message.role == "assistant"
            && message
                .content
                .as_str()
                .is_some_and(|text| text.contains(COMPLETION_EVIDENCE_WARNING))
    }));
    assert_eq!(
        messages
            .iter()
            .filter(|message| {
                message.role == ROLE_INTERNAL_NOTE
                    && message
                        .content
                        .as_str()
                        .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_REQUIRED_MARKER))
            })
            .count(),
        1
    );
    assert!(turn_messages.iter().any(|message| {
        message.role == ROLE_INTERNAL_NOTE
            && message
                .content
                .as_str()
                .is_some_and(|text| text.contains(COMPLETION_EVIDENCE_UNVERIFIED_NOTE))
    }));
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn recoverable_pause_gate_reopens_the_turn_until_the_paused_call_is_retried() {
    // A paused mutation is recoverable: the runtime removes the blocker on the
    // next model step, so a final that only announces the retry leaves the
    // requested action unperformed. The completion gate cannot see this state
    // (a paused call mutates nothing), so the pause needs its own one-time
    // reopen — and its own warning once the reopen budget is spent.
    let paused_call = test_tool_call(
        "call_pause",
        "execute_command",
        serde_json::json!({"command": "git add src/lib.rs && git commit -m x", "pty": false}),
    );
    let pause_result = rejected_tool_call_message(
        "execute_command",
        ToolCallRejectionReason::ScopedInstructionsNeedReload(vec![std::path::PathBuf::from(
            "/tmp/project/src/lib.rs",
        )]),
    );
    let evidence_messages = vec![
        assistant_tool_call_message(paused_call),
        tool_result_message("call_pause", &pause_result),
    ];
    let mut app = test_app_with_tools(&["execute_command"]);
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = evidence_messages.clone();
    let mut turn_messages = evidence_messages.clone();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;
    let mut turn_had_tool_error = false;

    let final_response = || {
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            assistant_text: "Preflight wants the instruction documents loaded; I will retry the commit next round.".to_string(),
            skip_response_drain: true,
            ..Default::default()
        })
    };

    let first_step = handle_iteration_execution(
        &mut app,
        "commit the change",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        final_response(),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        false,
        2,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(
        matches!(first_step, TurnLoopStep::Continue),
        "a paused call must be retried before the turn may end"
    );
    assert_eq!(
        messages
            .iter()
            .filter(|message| {
                message.role == ROLE_INTERNAL_NOTE
                    && message
                        .content
                        .as_str()
                        .is_some_and(|text| text.starts_with(RECOVERABLE_PAUSE_RETRY_MARKER))
            })
            .count(),
        1
    );

    let second_step = handle_iteration_execution(
        &mut app,
        "commit the change",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        final_response(),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        false,
        3,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(matches!(second_step, TurnLoopStep::Break));
    assert!(
        final_assistant_text.ends_with(RECOVERABLE_PAUSE_WARNING),
        "{final_assistant_text}"
    );

    // A tool result that merely quotes the pause sentence is not a pause: these
    // prefixes are source text in this repository, so a read of the rejection
    // module reproduces them verbatim and must not fabricate a reopen.
    let quoted = vec![
        assistant_tool_call_message(test_tool_call(
            "call_read",
            "read_file",
            serde_json::json!({"file_path": "/repo/src/bin/ai/driver/turn_runtime/tool_result/execution/rejection.rs"}),
        )),
        tool_result_message(
            "call_read",
            "70\tpub(in crate::ai::driver::turn_runtime) const SCOPED_INSTRUCTIONS_PAUSE_PREFIX: &str =\n71\t    \"was paused before execution because target-scoped project instructions were not loaded yet\";",
        ),
    ];
    assert_eq!(
        recoverable_pause_gate_action(&mut messages, &quoted, false, 4, 16),
        RecoverablePauseGateAction::Allow
    );
}

#[test]
fn completion_gate_ignores_plan_bookkeeping_after_a_patch() {
    use serde_json::json;

    let mut record = vec![
        assistant_tool_call_message(test_tool_call(
            "patch",
            "apply_patch",
            json!({"patch": "*** Begin Patch\n*** Update File: lib.rs\n@@\n-fn old() {}\n+fn updated() {}\n*** End Patch"}),
        )),
        tool_result_message("patch", "Successfully patched 1 file."),
    ];
    for (name, args) in [
        (
            "plan_update",
            json!({"step": 1, "status": "done", "verification": {"status": "verified"}}),
        ),
        ("plan_read", json!({})),
        ("plan", json!({"steps": [{"action": "Verify"}]})),
    ] {
        record.push(assistant_tool_call_message(test_tool_call(
            name, name, args,
        )));
        record.push(tool_result_message(
            name,
            "Plan: Demo\nProgress: 1/1 steps done.",
        ));
        let mut messages = record.clone();
        assert_eq!(
            completion_evidence_gate_action(&mut messages, &record, "Done.", false, 2, 16),
            CompletionEvidenceGateAction::Reopen,
            "{name}"
        );
    }
    record.push(assistant_tool_call_message(test_tool_call(
        "read",
        "read_file",
        json!({"file_path": "lib.rs"}),
    )));
    record.push(tool_result_message("read", "1\tfn updated() {}"));
    let mut messages = record.clone();
    assert_eq!(
        completion_evidence_gate_action(&mut messages, &record, "Done.", false, 2, 16),
        CompletionEvidenceGateAction::Allow
    );
}

#[test]
fn completion_evidence_gate_allows_unrecognized_post_mutation_activity_silently() {
    // The model verified after the mutation only with commands the classifier cannot
    // recognize (python3 scripts): there is real post-mutation activity but no
    // “recognized check”. Silently Allow here — neither Reopen nor append a false
    // “no check observed” warning (and record no internal note either), otherwise the
    // model defensively restates its conclusions. This is exactly the root of
    // “repeated conclusions”, and the runtime must never be its source.
    let mutation = test_tool_call(
        "call_patch",
        "apply_patch",
        serde_json::json!({
            "patch": "*** Begin Patch\n*** Update File: /tmp/project/lib.rs\n@@\n-old\n+new\n*** End Patch"
        }),
    );
    let unrecognized_check = test_tool_call(
        "call_verify",
        "execute_command",
        serde_json::json!({ "command": "python3 /tmp/project/verify.py" }),
    );
    let evidence_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_patch", "Successfully patched 1 file."),
        assistant_tool_call_message(unrecognized_check),
        tool_result_message("call_verify", "all checks passed"),
    ];
    let evidence = completion_evidence_state(&evidence_messages);
    assert!(evidence.successful_mutation);
    assert!(!evidence.successful_post_mutation_verification);
    assert!(
        evidence.successful_post_mutation_activity,
        "python3 校验虽未被识别为检查，也应记为变更后活动"
    );

    let (mut app, base) =
        super::outstanding::test_app_with_session_and_tools(&["apply_patch", "execute_command"]);
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut turn_messages = evidence_messages;
    let mut messages = turn_messages.clone();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;
    let mut turn_had_tool_error = false;

    let final_response = || {
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            assistant_text: "已修复。".to_string(),
            skip_response_drain: true,
            ..Default::default()
        })
    };
    let step = handle_iteration_execution(
        &mut app,
        "fix the bug",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        final_response(),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        true,
        2,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    // The first final is accepted directly (silent Allow) with no Reopen and no
    // warning appended, so the model never restates its conclusion.
    assert!(matches!(step, TurnLoopStep::Break));
    assert!(final_assistant_recorded);
    assert_eq!(final_assistant_text, "已修复。");
    assert!(
        !final_assistant_text.contains(COMPLETION_EVIDENCE_WARNING),
        "变更后活动静默 Allow，不应追加'未观察到检查'的虚假警告"
    );
    assert!(
        !turn_messages.iter().any(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && message
                    .content
                    .as_str()
                    .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_UNVERIFIED_NOTE))
        }),
        "变更后活动静默 Allow，不应记入'未观察到验证'的内部注记"
    );
    assert_eq!(
        messages
            .iter()
            .filter(|message| {
                message.role == ROLE_INTERNAL_NOTE
                    && message
                        .content
                        .as_str()
                        .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_REQUIRED_MARKER))
            })
            .count(),
        0,
        "有变更后活动时不应注入 completion_evidence_required 重开笔记"
    );
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn completion_gate_owns_mutation_state_finals_regardless_of_wording() {
    let mutation = test_tool_call(
        "call_patch",
        "apply_patch",
        serde_json::json!({
            "patch": "*** Begin Patch\n*** Update File: /tmp/project/lib.rs\n@@\n-old\n+new\n*** End Patch"
        }),
    );
    let evidence_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_patch", "Successfully patched 1 file."),
    ];
    let mut app = test_app_with_tools(&["apply_patch", "execute_command"]);
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = evidence_messages.clone();
    let mut turn_messages = evidence_messages;
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;
    let mut turn_had_tool_error = false;

    let step = handle_iteration_execution(
        &mut app,
        "fix the bug",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            assistant_text: "Let me inspect the diff and run the targeted test.".to_string(),
            skip_response_drain: true,
            ..Default::default()
        }),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        true,
        2,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(matches!(step, TurnLoopStep::Continue));
    // The gate is purely structural: after a provable tool-level mutation with zero
    // post-mutation activity, any final — whatever its wording — is reopened once so
    // the model actually verifies (positive and negative word lists are both
    // inherently incomplete, so no wording is ever classified). A final that merely
    // announces an action is the ideal case: the reopen note tells it to inspect the
    // diff and run the narrowest check, which is exactly what it promised.
    assert!(
        !force_final_response,
        "the completion reopen must not force a no-tool synthesis"
    );
    assert!(
        messages.iter().any(|message| {
            message
                .content
                .as_str()
                .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_REQUIRED_MARKER))
        }),
        "a mutation-state final must be reopened by the completion gate"
    );
    assert!(
        !messages.iter().any(|message| {
            message.role == ROLE_INTERNAL_NOTE
                && message
                    .content
                    .as_str()
                    .is_some_and(|text| text.starts_with("[runtime-tool-stop]"))
        }),
        "the completion gate must own mutation-state finals, not the dangling gate"
    );
}

#[test]
fn completion_evidence_gate_requires_check_after_generic_mutation_claim() {
    let mutation = test_tool_call(
        "call_write",
        "write_file",
        serde_json::json!({ "file_path": "/tmp/project/lib.rs", "content": "new" }),
    );
    let turn_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_write", "Successfully wrote to /tmp/project/lib.rs"),
    ];
    let mut messages = turn_messages.clone();

    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "Changes are ready.",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Reopen
    );
}

#[test]
fn completion_evidence_gate_ignores_temp_write_file() {
    let temp_write = test_tool_call(
        "call_temp",
        "write_file",
        serde_json::json!({ "file_path": "scratch.txt", "content": "x", "temp": true }),
    );
    assert!(!tool_call_is_successful_mutation_candidate(&temp_write));
}

#[test]
fn completion_evidence_gate_ignores_execute_command_temp_redirections() {
    let command = test_tool_call(
        "call_command",
        "execute_command",
        serde_json::json!({
            "command": "grep -rhoE 'name: \"[a-z_]+\"' src/bin/ai/tools/ | sed 's/name: //' | tr -d '\"' | sort -u > /tmp/registered.txt; ls src/bin/ai/tool_descriptions/ | sed 's/.json//' | sort -u > /tmp/jsonnames.txt; comm -23 /tmp/registered.txt /tmp/jsonnames.txt",
            "cwd": crate::ai::driver::runtime_ctx::effective_cwd().unwrap(),
        }),
    );
    let turn_messages = vec![
        assistant_tool_call_message(command),
        tool_result_message("call_command", "48 registrations match 48 JSON files"),
    ];
    let evidence = completion_evidence_state(&turn_messages);
    let mut messages = turn_messages.clone();

    assert!(
        !evidence.successful_mutation,
        "系统临时文件不应触发项目变更证据门"
    );
    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "名称完全对齐，没有发现漂移。",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Allow
    );
}

#[test]
fn completion_evidence_gate_accepts_successful_post_mutation_check() {
    let mutation = test_tool_call(
        "call_write",
        "write_file",
        serde_json::json!({ "file_path": "/tmp/project/lib.rs", "content": "new" }),
    );
    let verification = test_tool_call(
        "call_check",
        "execute_command",
        serde_json::json!({ "command": "cargo check --bin a" }),
    );
    let turn_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_write", "Successfully wrote to /tmp/project/lib.rs"),
        assistant_tool_call_message(verification),
        tool_result_message("call_check", "Finished dev profile"),
    ];
    let mut messages = turn_messages.clone();

    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "Implemented and fixed.",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Allow
    );
    assert!(!messages.iter().any(|message| {
        message.role == ROLE_INTERNAL_NOTE
            && message
                .content
                .as_str()
                .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_REQUIRED_MARKER))
    }));
}

#[test]
fn completion_evidence_gate_sleep_wrapped_running_session_requires_terminal_result() {
    use crate::ai::driver::turn_runtime::progress::{
        ToolResultProgressStatus, classify_tool_result_progress,
    };
    let output = "Note: this command runs `sleep`, which blocks the whole turn on dead time — it is expensive. Use it only when truly necessary (e.g. waiting for a server to accept connections); prefer starting the work with `yield_time_ms` and polling it with `command_session`, or `task_wait` for subagent tasks.\n[session sleep-check]\n[command session running]\nstdout:\nFinished dev target(s)\n";
    let messages = vec![
        assistant_tool_call_message(test_tool_call(
            "write",
            "write_file",
            serde_json::json!({"file_path": "/tmp/project/lib.rs", "content": "changed"}),
        )),
        tool_result_message("write", "Successfully wrote file"),
        assistant_tool_call_message(test_tool_call(
            "start",
            "execute_command",
            serde_json::json!({"command": "sleep 30 && cargo check --bin a"}),
        )),
        tool_result_message("start", output),
    ];
    assert_eq!(
        classify_tool_result_progress(output),
        ToolResultProgressStatus::Running
    );
    assert!(!completion_tool_result_succeeded(&messages[3].content));
    let evidence = completion_evidence_state(&messages);
    assert!(evidence.successful_mutation);
    assert!(!evidence.successful_post_mutation_verification);
    assert!(!evidence.successful_post_mutation_activity);
    assert!(!evidence.successful_post_mutation_failed_check);
    for (body, passed) in [
        (
            "[session sleep-check]\n[command session exited: exit code 0]\n",
            true,
        ),
        (
            "Exit code: 1\n[session sleep-check]\n[command session exited: exit code 1]\nFinished dev target(s)\n",
            false,
        ),
    ] {
        let mut terminal = messages.clone();
        terminal.push(assistant_tool_call_message(test_tool_call(
            "poll",
            "command_session",
            serde_json::json!({"action": "poll", "session_id": "sleep-check"}),
        )));
        terminal.push(tool_result_message(
            "poll",
            &format!("Note: result wrapper\n{body}"),
        ));
        let evidence = completion_evidence_state(&terminal);
        assert_eq!(
            evidence.successful_post_mutation_verification, passed,
            "{body}"
        );
        assert_eq!(
            evidence.successful_post_mutation_failed_check, !passed,
            "{body}"
        );
    }
}

#[test]
fn completion_evidence_gate_compound_pytest_failure_dominates_cargo_success() {
    for join in [";", "||", "|", "&&"] {
        for failure in [
            "FAILED tests/test_example.py::test_assertion - AssertionError",
            "1 failed in 0.01s",
            "================ FAILURES ================",
        ] {
            let messages = vec![
                assistant_tool_call_message(test_tool_call(
                    "write",
                    "write_file",
                    serde_json::json!({"file_path": "/tmp/project/lib.rs", "content": "changed"}),
                )),
                tool_result_message("write", "Successfully wrote file"),
                assistant_tool_call_message(test_tool_call(
                    "check",
                    "execute_command",
                    serde_json::json!({"command": format!("pytest -q {join} cargo check --bin a")}),
                )),
                tool_result_message("check", &format!("{failure}\nFinished dev target(s)\n")),
            ];
            assert!(behavior_check_output_reports_failure(&messages[3].content));
            assert!(!behavior_check_output_confirms_success(
                &messages[3].content
            ));
            let evidence = completion_evidence_state(&messages);
            assert!(
                !evidence.successful_post_mutation_verification,
                "{join}: {failure}"
            );
            assert!(
                evidence.successful_post_mutation_failed_check,
                "{join}: {failure}"
            );
            let mut projected = messages.clone();
            assert_eq!(
                completion_evidence_gate_action(
                    &mut projected,
                    &messages,
                    "Completed.",
                    false,
                    2,
                    16
                ),
                CompletionEvidenceGateAction::Warn
            );
        }
    }
    assert!(!behavior_check_output_reports_failure(&serde_json::json!(
        "test result: ok. 1 passed; 0 failed; 0 ignored"
    )));
}

#[test]
fn completion_evidence_gate_compound_success_sentinel_requires_known_source() {
    for command in [
        "pytest -q; cargo check --bin a",
        "pytest -q || cargo check --bin a",
        "cargo check; echo 'Finished dev target(s)'",
        "cargo check | tail results.txt",
    ] {
        let messages = vec![
            assistant_tool_call_message(test_tool_call(
                "write",
                "write_file",
                serde_json::json!({"file_path": "/tmp/project/lib.rs", "content": "changed"}),
            )),
            tool_result_message("write", "Successfully wrote file"),
            assistant_tool_call_message(test_tool_call(
                "check",
                "execute_command",
                serde_json::json!({"command": command}),
            )),
            tool_result_message(
                "check",
                "unrecognized check output\nFinished dev target(s)\n",
            ),
        ];
        let evidence = completion_evidence_state(&messages);
        assert!(!evidence.successful_post_mutation_verification, "{command}");
        assert!(!evidence.successful_post_mutation_failed_check, "{command}");
    }
}

#[test]
fn completion_evidence_gate_async_poll_binds_cumulative_check_evidence() {
    for (command, early, terminal, passed, failed) in [
        (
            "pytest -q; cargo check --bin a",
            "FAILED tests/test_example.py::test_assertion",
            "Finished dev target(s)",
            false,
            true,
        ),
        (
            "pytest -q; cargo check --bin a",
            "",
            "1 failed in 0.01s\nFinished dev target(s)",
            false,
            true,
        ),
        (
            "pytest -q; cargo check --bin a",
            "unrecognized check output",
            "Finished dev target(s)",
            false,
            false,
        ),
        (
            "cargo test --bin a focused 2>&1 | tail -6",
            "test result: ok. 1 passed; 0 failed",
            "",
            true,
            false,
        ),
    ] {
        let mut messages = vec![
            assistant_tool_call_message(test_tool_call(
                "write",
                "write_file",
                serde_json::json!({"file_path": "/tmp/project/lib.rs", "content": "changed"}),
            )),
            tool_result_message("write", "Successfully wrote file"),
            assistant_tool_call_message(test_tool_call(
                "start",
                "execute_command",
                serde_json::json!({"command": command}),
            )),
            tool_result_message(
                "start",
                &format!(
                    "Note: result wrapper\n[session check]\n[command session running]\nstdout:\n{early}\n"
                ),
            ),
        ];
        assert!(!completion_evidence_state(&messages).successful_post_mutation_verification);
        messages.push(assistant_tool_call_message(test_tool_call(
            "poll",
            "command_session",
            serde_json::json!({"action": "poll", "session_id": "check"}),
        )));
        messages.push(tool_result_message(
            "poll",
            &format!(
                "[session check]\n[command session exited: exit code 0]\nstdout:\n{terminal}\n"
            ),
        ));
        let evidence = completion_evidence_state(&messages);
        assert_eq!(
            evidence.successful_post_mutation_verification, passed,
            "{command}, {early:?}, {terminal:?}"
        );
        assert_eq!(
            evidence.successful_post_mutation_failed_check, failed,
            "{command}, {early:?}, {terminal:?}"
        );
    }
}

#[test]
fn completion_evidence_gate_async_old_check_cannot_verify_later_mutation() {
    let messages = vec![
        assistant_tool_call_message(test_tool_call(
            "write",
            "write_file",
            serde_json::json!({"file_path": "/tmp/project/lib.rs", "content": "changed"}),
        )),
        tool_result_message("write", "Successfully wrote file"),
        assistant_tool_call_message(test_tool_call(
            "start",
            "execute_command",
            serde_json::json!({"command": "cargo check --bin a"}),
        )),
        tool_result_message("start", "[session check]\n[command session running]\n"),
        assistant_tool_call_message(test_tool_call(
            "later-write",
            "write_file",
            serde_json::json!({"file_path": "/tmp/project/lib.rs", "content": "changed again"}),
        )),
        tool_result_message("later-write", "Successfully wrote file"),
        assistant_tool_call_message(test_tool_call(
            "poll",
            "command_session",
            serde_json::json!({"action": "poll", "session_id": "check"}),
        )),
        tool_result_message(
            "poll",
            "[session check]\n[command session exited: exit code 0]\n",
        ),
    ];
    assert!(!completion_evidence_state(&messages).successful_post_mutation_verification);
}

#[test]
fn completion_evidence_gate_accepts_piped_check_with_success_sentinel() {
    let command = "cargo test --bin a replayed_content_part_added 2>&1 | tail -6";
    let mutation = test_tool_call(
        "call_write",
        "write_file",
        serde_json::json!({ "file_path": "/tmp/project/lib.rs", "content": "new" }),
    );
    let verification = test_tool_call(
        "call_check",
        "execute_command",
        serde_json::json!({ "command": command }),
    );
    let args = serde_json::json!({ "command": command });
    let effects =
        super::super::super::super::iteration::execute_command_segment_effects_for_args(&args);
    assert!(
        effects.iter().any(|effect| effect.behavior_check),
        "expected behavior check effect for {command:?}: {effects:?}"
    );
    assert!(
        !effects
            .iter()
            .any(|effect| effect.project_mutation && !effect.behavior_check),
        "non-check segment must not reset verification after the check: {effects:?}"
    );
    let turn_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_write", "Successfully wrote to /tmp/project/lib.rs"),
        assistant_tool_call_message(verification),
        tool_result_message(
            "call_check",
            "running 1 test\n\
             test ai::stream::runtime::tests::replayed_content_part_added_does_not_duplicate_visible_text ... ok\n\n\
             test result: ok. 1 passed; 0 failed; 0 ignored; 1748 filtered out; finished in 0.00s",
        ),
    ];
    assert!(behavior_check_output_confirms_success(
        &turn_messages[3].content
    ));
    let evidence = completion_evidence_state(&turn_messages);
    assert!(evidence.successful_mutation);
    assert!(evidence.successful_post_mutation_verification);
    let mut messages = turn_messages.clone();

    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "Implemented and verified.",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Allow
    );
}

#[test]
fn completion_evidence_gate_warns_on_piped_check_without_success_sentinel() {
    // An explicit cargo error survives the presentation-only pipe. Warn for the
    // observed failure rather than reopening to request work already attempted;
    // absence of a success sentinel alone would not establish failure.
    let mutation = test_tool_call(
        "call_write",
        "write_file",
        serde_json::json!({ "file_path": "/tmp/project/lib.rs", "content": "new" }),
    );
    let verification = test_tool_call(
        "call_check",
        "execute_command",
        serde_json::json!({
            "command": "cargo check --bin a 2>&1 | tail -5"
        }),
    );
    let turn_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_write", "Successfully wrote to /tmp/project/lib.rs"),
        assistant_tool_call_message(verification),
        tool_result_message(
            "call_check",
            "error[E0425]: cannot find value `x` in this scope",
        ),
    ];
    let mut messages = turn_messages.clone();

    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "Implemented and verified.",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Warn
    );
}

#[test]
fn completion_evidence_gate_allows_command_level_mutation_with_same_command_check() {
    // Pure command-level mutation + a successful check inside the same command
    // (printf > file && cargo check). Command-level “mutations” are intent
    // classification; the gate only accepts provable tool-level mutations, so this
    // is always Allowed; the successful check is not punished, but it is no longer a
    // basis for the gate to allow either.
    let command = test_tool_call(
        "call_command",
        "execute_command",
        serde_json::json!({
            "command": "printf x > src/generated.txt && cargo check --bin a"
        }),
    );
    let turn_messages = vec![
        assistant_tool_call_message(command),
        tool_result_message("call_command", "Finished dev profile"),
    ];
    let mut messages = turn_messages.clone();

    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "Changes are ready.",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Allow
    );
}

#[test]
fn completion_evidence_gate_allows_recovered_behavior_check_and_later_verification() {
    let mutation = test_tool_call(
        "call_patch",
        "apply_patch",
        serde_json::json!({
            "patch": "*** Begin Patch\n*** Update File: /tmp/project/lib.rs\n@@\n-old\n+new\n*** End Patch"
        }),
    );
    let mut turn_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_patch", "Successfully patched 1 file."),
    ];
    for (id, command, output) in [
        (
            "call_initial_check",
            "cargo check --bin a",
            "Finished `dev` profile target(s)",
        ),
        (
            "call_failed_check",
            "cargo test --bin a first_filter second_filter",
            "Error: execute_command failed: Exit code: 1\n\nerror: unexpected argument 'second_filter' found",
        ),
        (
            "call_recovered_check",
            "cargo test --bin a skill_references",
            "test result: ok. 3 passed; 0 failed; 0 ignored",
        ),
        (
            "call_scope_review",
            "git diff -- src/lib.rs",
            "diff --git a/src/lib.rs b/src/lib.rs",
        ),
    ] {
        turn_messages.push(assistant_tool_call_message(test_tool_call(
            id,
            "execute_command",
            serde_json::json!({ "command": command }),
        )));
        turn_messages.push(tool_result_message(id, output));
    }

    let evidence = completion_evidence_state(&turn_messages);
    assert!(evidence.successful_post_mutation_verification);
    assert!(!evidence.successful_post_mutation_failed_check);

    let (mut app, base) =
        super::outstanding::test_app_with_session_and_tools(&["apply_patch", "execute_command"]);
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = turn_messages.clone();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;
    let mut turn_had_tool_error = false;

    let step = handle_iteration_execution(
        &mut app,
        "fix the bug",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            assistant_text: "Implemented and verified.".to_string(),
            skip_response_drain: true,
            ..Default::default()
        }),
        &mut messages,
        &mut turn_messages,
        false,
        &mut persisted_turn_messages,
        &mut final_assistant_text,
        &mut final_assistant_recorded,
        &mut force_final_response,
        &mut terminal_dedupe_candidate,
        true,
        2,
        16,
        0,
        &mut turn_had_tool_error,
    )
    .unwrap();

    assert!(matches!(step, TurnLoopStep::Break));
    assert!(final_assistant_recorded);
    assert_eq!(final_assistant_text, "Implemented and verified.");
    assert!(!final_assistant_text.contains(COMPLETION_EVIDENCE_WARNING));
    assert!(!messages.iter().any(|message| {
        message.role == ROLE_INTERNAL_NOTE
            && message
                .content
                .as_str()
                .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_REQUIRED_MARKER))
    }));
    assert!(!turn_messages.iter().any(|message| {
        message.role == ROLE_INTERNAL_NOTE
            && message
                .content
                .as_str()
                .is_some_and(|text| text.starts_with(COMPLETION_EVIDENCE_UNVERIFIED_NOTE))
    }));
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn completion_evidence_gate_warns_when_failure_follows_successful_check() {
    let mut turn_messages = vec![
        assistant_tool_call_message(test_tool_call(
            "call_write",
            "write_file",
            serde_json::json!({ "file_path": "/tmp/project/lib.rs", "content": "new" }),
        )),
        tool_result_message("call_write", "Successfully wrote to /tmp/project/lib.rs"),
    ];
    for (id, command, output) in [
        (
            "call_successful_check",
            "cargo test --bin a skill_references",
            "test result: ok. 3 passed; 0 failed; 0 ignored",
        ),
        (
            "call_later_failure",
            "cargo check --bin a",
            "Error: execute_command failed: Exit code: 101\n\nerror: could not compile `rust_tools`",
        ),
    ] {
        turn_messages.push(assistant_tool_call_message(test_tool_call(
            id,
            "execute_command",
            serde_json::json!({ "command": command }),
        )));
        turn_messages.push(tool_result_message(id, output));
    }
    let mut messages = turn_messages.clone();

    let evidence = completion_evidence_state(&turn_messages);
    assert!(evidence.successful_post_mutation_verification);
    assert!(evidence.successful_post_mutation_failed_check);
    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "Implemented and verified.",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Warn
    );
}

#[test]
fn completion_evidence_gate_warns_after_failed_check_even_with_later_activity() {
    // A known failed check followed by a benign command must still Warn:
    // later activity does not erase the failure evidence.
    let mutation = test_tool_call(
        "call_patch",
        "apply_patch",
        serde_json::json!({
            "patch": "*** Begin Patch\n*** Update File: /tmp/project/lib.rs\n@@\n-old\n+new\n*** End Patch"
        }),
    );
    let failed_check = test_tool_call(
        "call_check",
        "execute_command",
        serde_json::json!({ "command": "cargo check --bin a 2>&1 | tail -5" }),
    );
    let benign = test_tool_call(
        "call_ls",
        "execute_command",
        serde_json::json!({ "command": "ls" }),
    );
    let turn_messages = vec![
        assistant_tool_call_message(mutation),
        tool_result_message("call_patch", "Successfully patched 1 file."),
        assistant_tool_call_message(failed_check),
        tool_result_message(
            "call_check",
            "error[E0425]: cannot find value `x` in this scope",
        ),
        assistant_tool_call_message(benign),
        tool_result_message("call_ls", "src  target"),
    ];
    let mut messages = turn_messages.clone();

    let evidence = completion_evidence_state(&turn_messages);
    assert!(evidence.successful_tool_level_mutation);
    assert!(evidence.successful_post_mutation_failed_check);
    assert!(evidence.successful_post_mutation_activity);

    assert_eq!(
        completion_evidence_gate_action(&mut messages, &turn_messages, "已修复。", false, 2, 16,),
        CompletionEvidenceGateAction::Warn
    );
}

#[test]
fn completion_evidence_gate_allows_command_level_mutation_without_tool_evidence() {
    // Pure command-level mutation (sed -i ... ; cargo check): there is no provable
    // tool-level mutation like apply_patch / write_file. Command-level “mutations”
    // are intent classification and may misjudge read-only commands as mutations
    // (the allowlist can never be complete); Reopen based on them would force the
    // model to repeat conclusions. So the gate silently Allows any pure command-level
    // mutation — convergence strength yields to the higher-priority invariant of
    // “never wrongly producing repeated output”.
    let command = test_tool_call(
        "call_command",
        "execute_command",
        serde_json::json!({
            "command": "sed -i '' -e 's/old/new/' missing.rs; cargo check --bin a"
        }),
    );
    let turn_messages = vec![
        assistant_tool_call_message(command),
        tool_result_message("call_command", "Finished dev profile"),
    ];
    let mut messages = turn_messages.clone();

    assert_eq!(
        completion_evidence_gate_action(
            &mut messages,
            &turn_messages,
            "Changes are ready.",
            false,
            2,
            16,
        ),
        CompletionEvidenceGateAction::Allow
    );
}

#[test]
fn completion_evidence_records_direct_nonzero_check_after_mutation() {
    let turn_messages = vec![
        assistant_tool_call_message(test_tool_call(
            "call_patch",
            "apply_patch",
            serde_json::json!({"patch": "*** Begin Patch\n*** End Patch"}),
        )),
        tool_result_message("call_patch", "Successfully patched src/lib.rs"),
        assistant_tool_call_message(test_tool_call(
            "call_check",
            "execute_command",
            serde_json::json!({"command": "cargo check --bin a"}),
        )),
        tool_result_message(
            "call_check",
            "Exit code: 101\n\nerror: could not compile `rust_tools`",
        ),
    ];

    let evidence = completion_evidence_state(&turn_messages);
    assert!(evidence.successful_mutation);
    assert!(evidence.successful_post_mutation_failed_check);
    assert!(!evidence.successful_post_mutation_verification);
}

#[test]
fn completion_evidence_sees_session_poll_failure_after_mutation() {
    let turn_messages = vec![
        assistant_tool_call_message(test_tool_call(
            "call_patch",
            "apply_patch",
            serde_json::json!({"patch": "*** Begin Patch\n*** End Patch"}),
        )),
        tool_result_message("call_patch", "Successfully patched src/lib.rs"),
        assistant_tool_call_message(test_tool_call(
            "call_poll",
            "execute_command",
            serde_json::json!({"session_id": "cmd-1", "pty": false}),
        )),
        tool_result_message(
            "call_poll",
            "Exit code: 101\n[session cmd-1]\ntest result: FAILED. 1 passed; 2 failed",
        ),
    ];

    let evidence = completion_evidence_state(&turn_messages);
    assert!(evidence.successful_mutation);
    assert!(
        evidence.successful_post_mutation_failed_check,
        "a failed session poll must be visible to the completion gate"
    );
    assert!(!evidence.successful_post_mutation_verification);
}
