// Turn-supervisor, checkpoint, and progress-budget tests.

use super::*;

#[test]
fn cmd_alias_raw_checkpoint_and_loop_analysis_matches_canonical() {
    let round = |args| checkpoint_tool_round("alias", "execute_command", args, "contents");
    let mutation = round(serde_json::json!({"cmd": "printf changed > src/alias.txt"}));
    let mutation_call = &mutation[0].tool_calls.as_ref().unwrap()[0];
    assert_eq!(checkpoint_tool_call_effects(mutation_call), (true, false));
    assert!(round_has_mutation(&mutation));
    let verification = round(serde_json::json!({"cmd": "cargo test --bin a focused_test"}));
    let verification_call = &verification[0].tool_calls.as_ref().unwrap()[0];
    assert_eq!(
        checkpoint_tool_call_effects(verification_call),
        (false, true)
    );

    let canonical = round(serde_json::json!({"command": "cat src/alias.txt"}));
    for args in [
        serde_json::json!({"cmd": "cat src/alias.txt"}),
        serde_json::json!({"command": "cat src/alias.txt", "cmd": "touch src/wrong.txt"}),
    ] {
        let alias = round(args.clone());
        assert!(!round_has_mutation(&alias));
        assert_eq!(
            extract_round_tool_signatures(&alias),
            extract_round_tool_signatures(&canonical)
        );
        assert_eq!(
            extract_round_tool_signatures_coarse(&alias),
            extract_round_tool_signatures_coarse(&canonical)
        );
        assert_eq!(
            extract_round_targets(&alias),
            extract_round_targets(&canonical)
        );
        assert_eq!(
            extract_round_evidence_fingerprints(&alias),
            extract_round_evidence_fingerprints(&canonical)
        );
        assert_eq!(
            extract_round_from_top_read_targets(&alias),
            vec!["src/alias.txt"]
        );
        let mut alias_coarse = args;
        let mut canonical_coarse = serde_json::json!({"command": "cat src/alias.txt"});
        normalize_coarse_execute_command_args(&mut alias_coarse);
        normalize_coarse_execute_command_args(&mut canonical_coarse);
        assert_eq!(alias_coarse, canonical_coarse);
    }
}

#[test]
fn stream_error_retry_policy_is_progress_aware_and_bounded() {
    assert!(should_retry_stream_error(1, Duration::from_secs(10), false));
    assert!(should_retry_stream_error(
        MAX_STREAM_ERROR_RETRIES,
        Duration::from_secs(MAX_RETRYABLE_STREAM_ATTEMPT_SECS),
        false,
    ));
    assert!(!should_retry_stream_error(
        MAX_STREAM_ERROR_RETRIES + 1,
        Duration::from_secs(10),
        false,
    ));
    assert!(!should_retry_stream_error(
        1,
        Duration::from_secs(MAX_RETRYABLE_STREAM_ATTEMPT_SECS + 1),
        false,
    ));
    // A long attempt that made meaningful progress stays on the fast ladder.
    assert!(should_retry_stream_error(
        1,
        Duration::from_secs(MAX_RETRYABLE_STREAM_ATTEMPT_SECS + 1),
        true,
    ));
    assert!(should_retry_stream_error(
        MAX_STREAM_ERROR_RETRIES,
        Duration::from_secs(10 * 60),
        true,
    ));
    assert!(!should_retry_stream_error(
        MAX_STREAM_ERROR_RETRIES + 1,
        Duration::from_secs(10),
        true,
    ));
}

#[test]
fn stream_recovery_backoff_is_spaced_and_bounded() {
    assert_eq!(stream_recovery_backoff(1), Duration::from_secs(5));
    assert_eq!(stream_recovery_backoff(2), Duration::from_secs(10));
    assert_eq!(stream_recovery_backoff(3), Duration::from_secs(20));
    assert_eq!(stream_recovery_backoff(4), Duration::from_secs(40));
    assert_eq!(stream_recovery_backoff(5), Duration::from_secs(45));
    assert_eq!(
        stream_recovery_backoff(usize::MAX),
        Duration::from_secs(STREAM_RECOVERY_BACKOFF_MAX_SECS)
    );
}

#[test]
fn normal_iteration_resets_failure_counters_but_keeps_recovery_budget() {
    let mut retry = TurnRetryState {
        consecutive_empty_responses: 2,
        consecutive_truncations: 1,
        consecutive_stream_errors: 2,
        stream_recovery_rounds: MAX_STREAM_RECOVERY_ROUNDS,
        consecutive_provider_control_leaks: 1,
        consecutive_degenerate_repetitions: 2,
        consecutive_corrupted_reasoning: 1,
        saved_effort_override: None,
        saved_thinking_disabled: false,
        saved_max_tokens_override: None,
        max_tokens_downgraded: true,
    };
    retry.note_normal_iteration();
    // A non-truncated iteration alone is not a recovery: an EmptyResponse also reaches
    // `note_normal_iteration`, so the stuck stretch's recovery budget must survive it.
    assert_eq!(retry.stream_recovery_rounds, MAX_STREAM_RECOVERY_ROUNDS);
    assert_eq!(retry.consecutive_stream_errors, 0);
    assert_eq!(retry.consecutive_truncations, 0);
    assert_eq!(retry.consecutive_provider_control_leaks, 0);
    assert_eq!(retry.consecutive_corrupted_reasoning, 0);
    // Counters outside the normal-iteration reset keep their values.
    assert_eq!(retry.consecutive_empty_responses, 2);
    assert_eq!(retry.consecutive_degenerate_repetitions, 2);
    assert!(retry.max_tokens_downgraded);
}

#[test]
fn delivered_response_resets_stream_recovery_budget() {
    let mut retry = TurnRetryState {
        consecutive_empty_responses: 0,
        consecutive_truncations: 0,
        consecutive_stream_errors: 0,
        stream_recovery_rounds: MAX_STREAM_RECOVERY_ROUNDS,
        consecutive_provider_control_leaks: 0,
        consecutive_degenerate_repetitions: 0,
        consecutive_corrupted_reasoning: 0,
        saved_effort_override: None,
        saved_thinking_disabled: false,
        saved_max_tokens_override: None,
        max_tokens_downgraded: false,
    };
    // Failed/partial executions do not deliver a response and keep the stretch's budget.
    for execution in [
        IterationExecution::EmptyResponse,
        IterationExecution::WrapUpFinal,
        IterationExecution::Truncated(Default::default()),
    ] {
        retry.stream_recovery_rounds = MAX_STREAM_RECOVERY_ROUNDS;
        retry.note_iteration_execution(&execution);
        assert_eq!(retry.stream_recovery_rounds, MAX_STREAM_RECOVERY_ROUNDS);
    }
    // A delivered final answer or tool call closes the stuck stretch and restores the budget.
    retry.note_iteration_execution(&IterationExecution::FinalResponse(Default::default()));
    assert_eq!(retry.stream_recovery_rounds, 0);
    retry.stream_recovery_rounds = MAX_STREAM_RECOVERY_ROUNDS;
    retry.note_iteration_execution(&IterationExecution::ToolCall(
        super::super::types::ToolCallExecution {
            stream_result: Default::default(),
            allowed_tool_names: Default::default(),
        },
    ));
    assert_eq!(retry.stream_recovery_rounds, 0);
}

#[test]
fn record_turn_tool_uses_only_reads_the_current_turn() {
    let user = crate::ai::history::Message {
        role: "user".to_string(),
        content: serde_json::Value::String("new question".to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    let mut turn_messages = vec![user];
    let mut used = rust_tools::cw::SkipSet::default();

    record_turn_tool_uses(&turn_messages, &mut used);
    assert!(
        used.is_empty(),
        "a failed first request has no current-turn tool calls"
    );

    turn_messages.push(crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: "call-1".to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "task_wait".to_string(),
                arguments: "{}".to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    });
    record_turn_tool_uses(&turn_messages, &mut used);
    assert!(used.iter().any(|name| name == "task_wait"));
}

#[test]
fn subagent_pre_timeout_wrap_up_note_requires_immediate_final_answer() {
    let mut messages = Vec::new();
    inject_subagent_pre_timeout_wrap_up_note(&mut messages);

    let note = messages
        .last()
        .and_then(|message| message.content.as_str())
        .expect("wrap-up note should be textual");
    assert!(note.contains("no-tool wrap-up mode"));
    assert!(note.contains("final answer"));
    assert!(note.contains("<audit_report>"));
    assert!(!note.contains("`/audit`"));
}

#[test]
fn subagent_request_budget_wrap_up_note_requires_partial_conclusions() {
    let mut messages = Vec::new();
    inject_subagent_request_budget_wrap_up_note(&mut messages);

    let note = messages
        .last()
        .and_then(|message| message.content.as_str())
        .expect("request-budget note should be textual");
    assert!(note.contains("cut off by the runtime"));
    assert!(note.contains("no-tool wrap-up mode"));
    assert!(note.contains("verified conclusions"));
    assert!(note.contains("<audit_report>"));
}

#[test]
fn force_final_reason_persists_first_cause_without_replaying_control() {
    use crate::ai::history::{Message, ROLE_INTERNAL_NOTE, build_context_history};
    use crate::ai::ports::DefaultHistoryStore;

    let mut messages = Vec::new();
    let mut turn = vec![Message::text("user", "Inspect the session groups.")];
    record_force_final_reason(&mut messages, &mut turn, "iteration_limit", 24, Some("a/b"));
    record_force_final_reason(&mut messages, &mut turn, "tool_loop_exact", 25, None);

    assert_eq!(messages.len(), 1);
    let note = messages[0].content.as_str().unwrap();
    assert!(note.starts_with(TOOL_STOP_REASON_PREFIX));
    assert!(note.contains("reason=iteration_limit"));
    assert!(note.contains("iteration=24"));
    assert!(note.contains("action=no_tool_handoff, target=a/b"));
    // Losing the live note during compression must not let another guard replace the first cause.
    messages.clear();
    record_force_final_reason(&mut messages, &mut turn, "tool_loop_exact", 25, None);
    assert_eq!(turn.len(), 2);
    assert_eq!(
        turn[1],
        Message::text(
            ROLE_INTERNAL_NOTE,
            "[runtime-tool-stop recorded reason=iteration_limit iteration=24]"
        )
    );
    turn.push(Message::text("assistant", "The investigation stopped."));

    let path = std::env::temp_dir().join(format!("a-stop-record-{}.sqlite", uuid::Uuid::new_v4()));
    assert!(
        super::super::persistence::persist_pending_turn_messages_with_store(
            &path,
            "test",
            false,
            false,
            &turn,
            &mut 0,
            &DefaultHistoryStore,
        )
    );
    let mut next_request = build_context_history(16, &path, 0, 16, 0, None, None).unwrap();
    assert_eq!(next_request, turn);
    std::fs::remove_file(path).unwrap();

    let mut next_turn = vec![Message::text("user", "Continue.")];
    next_request.extend(next_turn.clone());
    record_force_final_reason(
        &mut next_request,
        &mut next_turn,
        "read_only_breadth",
        29,
        None,
    );
    assert_eq!(
        next_turn[1],
        Message::text(
            ROLE_INTERNAL_NOTE,
            "[runtime-tool-stop recorded reason=read_only_breadth iteration=29]"
        )
    );
    assert!(
        next_request
            .last()
            .unwrap()
            .content
            .as_str()
            .unwrap()
            .starts_with(TOOL_STOP_REASON_PREFIX)
    );
}

#[test]
fn detect_tool_loop_triggers_after_window_of_identical_signatures() {
    let sig = vec!["read_file::{\"path\":\"a.rs\"}".to_string()];
    // Below the window size
    let history = vec![sig.clone(); TOOL_LOOP_SOFT_WINDOW - 1];
    assert!(!detect_tool_loop(&history, TOOL_LOOP_SOFT_WINDOW));
    // Fills the soft window but not yet the hard window
    let history = vec![sig.clone(); TOOL_LOOP_SOFT_WINDOW];
    assert!(detect_tool_loop(&history, TOOL_LOOP_SOFT_WINDOW));
    assert!(!detect_tool_loop(&history, TOOL_LOOP_HARD_WINDOW));
    // Fills the hard window and is fully identical
    let history = vec![sig.clone(); TOOL_LOOP_HARD_WINDOW];
    assert!(detect_tool_loop(&history, TOOL_LOOP_HARD_WINDOW));
    // Fills the window but with one differing round
    let mut history = vec![sig.clone(); TOOL_LOOP_HARD_WINDOW];
    history[1] = vec!["read_file::{\"path\":\"b.rs\"}".to_string()];
    assert!(!detect_tool_loop(&history, TOOL_LOOP_HARD_WINDOW));
}

#[test]
fn scoped_preflight_grace_has_separate_bounded_budget() {
    let mut supervisor = TurnSupervisor::default();
    assert_eq!(supervisor.effective_max_iterations(1), 1);
    for expected_rounds in 1..=MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS {
        let target = std::path::PathBuf::from(format!("target-{expected_rounds}.rs"));
        assert!(supervisor.grant_scoped_preflight_grace(&[target]));
        assert_eq!(supervisor.effective_max_iterations(1), 1 + expected_rounds);
    }
    assert!(
        !supervisor
            .grant_scoped_preflight_grace(&[std::path::PathBuf::from("target-over-budget.rs")])
    );
    assert_eq!(
        supervisor.effective_max_iterations(1),
        1 + MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS
    );
}

#[test]
fn repeated_scoped_preflight_target_does_not_consume_new_budget() {
    let mut supervisor = TurnSupervisor::default();
    let repeated = std::path::PathBuf::from("src/bin/ai/tools/AGENTS.md");

    // First pause of a target consumes one new-target budget round; the repeat is a
    // retry of the same scope, so it must not consume another new-target round.
    // Both are real model rounds, so both extend the effective iteration budget.
    assert!(supervisor.grant_scoped_preflight_grace(std::slice::from_ref(&repeated)));
    assert!(supervisor.grant_scoped_preflight_grace(std::slice::from_ref(&repeated)));
    assert_eq!(supervisor.effective_max_iterations(1), 3);

    // Fill the remaining new-target budget.
    for index in 1..MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS {
        let target = std::path::PathBuf::from(format!("new-target-{index}.rs"));
        assert!(supervisor.grant_scoped_preflight_grace(&[target]));
    }
    assert_eq!(
        supervisor.effective_max_iterations(1),
        2 + MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS
    );

    // A repeated target remains recoverable without consuming a new-target round...
    assert!(supervisor.grant_scoped_preflight_grace(std::slice::from_ref(&repeated)));
    assert_eq!(
        supervisor.effective_max_iterations(1),
        3 + MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS
    );

    // ...while a new target beyond the budget is denied.
    assert!(
        !supervisor
            .grant_scoped_preflight_grace(&[std::path::PathBuf::from("new-target-over-budget.rs")])
    );
}

#[test]
fn repeated_scoped_preflight_pauses_have_total_backstop() {
    let mut supervisor = TurnSupervisor::default();
    let repeated = std::path::PathBuf::from("src/bin/ai/tools/AGENTS.md");

    // Repeats bypass the new-target budget, but pause rounds return before the
    // iteration-limit branch, so the total-grant cap is the hard bound.
    for _ in 0..MAX_SCOPED_PREFLIGHT_TOTAL_GRACE_ROUNDS {
        assert!(supervisor.grant_scoped_preflight_grace(std::slice::from_ref(&repeated)));
    }
    assert_eq!(
        supervisor.effective_max_iterations(1),
        1 + MAX_SCOPED_PREFLIGHT_TOTAL_GRACE_ROUNDS
    );
    assert!(!supervisor.grant_scoped_preflight_grace(std::slice::from_ref(&repeated)));
}

#[test]
fn scoped_preflight_targets_survive_intervening_prompt_rebuilds() {
    let target = std::path::PathBuf::from("src/bin/ai/driver/turn_runtime/orchestrator.rs");
    let mut targets = ScopedPreflightTargets::default();
    targets.record_pause(vec![target.clone()]);

    assert_eq!(targets.required(), [target.as_path()]);
    assert_eq!(targets.required(), [target.as_path()]);
}

#[test]
fn detect_tool_loop_triggers_for_short_periodic_cycles() {
    let a = vec!["tree::{\"path\":\"src\"}".to_string()];
    let b = vec!["read_file::{\"path\":\"src/bin/a.rs\"}".to_string()];
    let c = vec!["tree::{\"path\":\"src/bin\"}".to_string()];

    assert!(detect_tool_loop(
        &[a.clone(), b.clone(), a.clone(), b.clone()],
        TOOL_LOOP_SOFT_WINDOW
    ));
    assert!(detect_tool_loop(
        &[a.clone(), b.clone(), c.clone(), a, b, c],
        TOOL_LOOP_HARD_WINDOW
    ));
}

#[test]
fn detect_tool_loop_ignores_empty_signatures() {
    let history = vec![Vec::<String>::new(); TOOL_LOOP_HARD_WINDOW];
    assert!(!detect_tool_loop(&history, TOOL_LOOP_SOFT_WINDOW));
    assert!(!detect_tool_loop(&history, TOOL_LOOP_HARD_WINDOW));
}

#[test]
fn detect_execute_command_coarse_loop_requires_execute_command_only_signatures() {
    let execute_sig = vec!["execute_command::{\"command\":\"ls:/tmp\"}".to_string()];
    let read_sig = vec!["read_file::{\"path\":\"src/main.rs\"}".to_string()];
    let history = vec![execute_sig.clone(); TOOL_LOOP_COARSE_HARD_WINDOW];
    assert!(detect_execute_command_coarse_loop(
        &history,
        TOOL_LOOP_COARSE_HARD_WINDOW
    ));

    let mut mixed = vec![execute_sig; TOOL_LOOP_COARSE_HARD_WINDOW];
    mixed[0] = read_sig;
    assert!(!detect_execute_command_coarse_loop(
        &mixed,
        TOOL_LOOP_COARSE_HARD_WINDOW
    ));
}

#[test]
fn detect_tool_loop_matches_cycle_prefix_when_window_not_divisible_by_period() {
    // A soft window ending partway through a three-round cycle must still
    // detect repetition before the larger hard window does.
    let a = vec!["tree::{\"path\":\"src\"}".to_string()];
    let b = vec!["read_file::{\"path\":\"src/bin/a.rs\"}".to_string()];
    let c = vec!["tree::{\"path\":\"src/bin\"}".to_string()];

    // Below the window: no false positive.
    assert!(!detect_tool_loop(
        &[a.clone(), b.clone(), c.clone()],
        TOOL_LOOP_SOFT_WINDOW
    ));
    // One complete three-round cycle plus its first round fills the soft window.
    assert!(detect_tool_loop(
        &[a.clone(), b.clone(), c.clone(), a.clone()],
        TOOL_LOOP_SOFT_WINDOW
    ));
    // A full hard window (6 rounds of whole cycles) still triggers, and the
    // divisible path is unaffected.
    assert!(detect_tool_loop(
        &[
            a.clone(),
            b.clone(),
            c.clone(),
            a.clone(),
            b.clone(),
            c.clone()
        ],
        TOOL_LOOP_HARD_WINDOW
    ));
    // A non-matching prefix (round 4 unrelated to the cycle) must not misfire.
    assert!(!detect_tool_loop(
        &[a.clone(), b.clone(), c.clone(), b.clone()],
        TOOL_LOOP_SOFT_WINDOW
    ));
}

#[test]
fn execute_command_is_read_only_skips_nav_segments_and_requires_all_substantive_read_only() {
    // Navigation and environment segments are ignored by the progress heuristic.
    assert!(execute_command_is_read_only(
        "cd /tmp && git status --short"
    ));
    assert!(execute_command_is_read_only(
        "cd /tmp && export FOO=1 && ls -la"
    ));
    // A mutating substantive segment makes the whole command a mutation candidate.
    assert!(!execute_command_is_read_only("ls /tmp && rm -rf build"));
    assert!(!execute_command_is_read_only(
        "cd /tmp && git checkout master"
    ));
    // Purely read-only commands still hold.
    assert!(execute_command_is_read_only("git log --oneline -5"));
    assert!(execute_command_is_read_only("ls -la /tmp"));
    // Cargo verification is read-only for progress accounting even when it
    // writes build artifacts.
    assert!(execute_command_is_read_only("cargo check --bin a"));
    assert!(execute_command_is_read_only(
        "cd /Users/bytedance/rust_tools && cargo test --bin a focused_test"
    ));
    assert!(execute_command_is_read_only("cargo build --release"));
    assert!(execute_command_is_read_only("cargo clippy"));
    assert!(execute_command_is_read_only("cargo fmt --check"));
    // Rewrites source / executes arbitrary programs → not read-only.
    assert!(!execute_command_is_read_only("cargo add serde"));
    assert!(!execute_command_is_read_only("cargo fmt"));
    assert!(!execute_command_is_read_only("cargo clippy --fix"));
    assert!(!execute_command_is_read_only("cargo run --bin a"));
}

fn command_evidence_fingerprints(command: &str, result: &str) -> Vec<u64> {
    extract_round_evidence_fingerprints(&checkpoint_tool_round(
        "probe",
        "execute_command",
        serde_json::json!({"cmd": command}),
        result,
    ))
}

#[test]
fn command_evidence_fingerprints_successful_payload_not_program_or_session() {
    for command in ["customctl report", "cat groups.json", "brew install jq"] {
        let fingerprints = |text| command_evidence_fingerprints(command, text);
        let expected = [content_fingerprint("execute_command\0count=7")];
        assert_eq!(fingerprints("count=7"), expected, "{command}");
        assert_ne!(fingerprints("count=8"), expected, "{command}");
        for same in [
            "[session a]\n[command session exited: exit code 0]\nstdout:\ncount=7\n\n[session closed; start a new command to continue]\n",
            "[reference: session-history - historical data]\nNote: guidance\n[session b]\n[command session exited: exit code 0]\nstderr:\ncount=7\n\n[session exited; more buffered output pending; poll again]\n",
        ] {
            assert_eq!(fingerprints(same), expected, "{command}: {same}");
        }
        for no_evidence in [
            "",
            " \n\t",
            "Note: command guidance only",
            "[session a]",
            "[reference: session-history - historical data]\n",
            "Exit code: 1\nerror",
            "Error: execute_command failed: Exit code: 7\n[session a]\n[command session exited: exit code 7]\nstdout:\npartial",
            "[session a]\n[command session running]\nstdout:\npartial",
            "[reference: session-history - historical data]\n[session b]\n[command session running]\nstdout:\npartial",
            "[reference: session-history - historical data]\nExit code: 1\nerror",
            "[session a]\n[command session exited: exit code 0]\n\n[session closed; start a new command to continue]\n",
            "[session b]\n[command session exited: exit code 0]\nstdout:\n   \n",
            "[session c]\n[command session exited: exit code 0]\nstdout:\n\nstderr:\n\n\n[session closed; start a new command to continue]",
            "(command succeeded with exit code 0 and produced no output)",
        ] {
            assert!(
                fingerprints(no_evidence).is_empty(),
                "{command}: {no_evidence}"
            );
        }
    }
}

#[test]
fn command_output_does_not_grant_read_only_or_replay_status() {
    let jq = "cat groups.json | jq -rc --arg id abc '.groups[] | select(.id == $id)'";
    assert!(execute_command_is_read_only(jq));
    assert!(!execute_command_is_replayable_read(jq));
    assert_eq!(
        command_evidence_fingerprints(jq, "count=7"),
        [content_fingerprint("execute_command\0count=7")]
    );
    for command in [
        "gh pr view",
        "kubectl get pods",
        "sqlite3 db .schema",
        "plutil -p info.plist",
        "defaults read",
        "customctl report",
        "brew list",
        "brew install jq",
        "python probe.py",
        "cd /tmp && python3 'my probes/probe_sessions.py' db.sqlite",
        "ruby probe.rb | jq 'select(.count > 0)'",
        "brew list | sort -o out",
        "python3 update.py",
        "python3 unknown.py",
        "python3 -c 'print(42)'",
        "python3 -m pip install x",
        "python3 probe.py --write",
        "python3 probe.py > report",
        "env python3 -c 'print(42)'",
        "jq --in-place '.key' db.json",
        "jq '.key' --unknown",
        "jq -f query.jq db.json",
        "jq -n 'now'",
        "jq '.key' db.json >out",
        "jq '.key' db.json | sort -o out",
        "jq '.key' \"$(touch side-effect)\"",
        "jq '.key' db.json\npython3 update.py",
        "jq '.key' db.json && unknown_command",
        "sed -n 'w report' db.json",
    ] {
        assert!(!execute_command_is_read_only(command), "{command}");
        assert!(!execute_command_is_replayable_read(command), "{command}");
        let round = checkpoint_tool_round(
            "probe",
            "execute_command",
            serde_json::json!({"command": command}),
            "some output",
        );
        assert!(round_has_mutation(&round), "{command}");
        assert_eq!(
            extract_round_evidence_fingerprints(&round),
            [content_fingerprint("execute_command\0some output")],
            "{command}"
        );
    }
}

#[test]
fn low_information_probe_only_matches_pure_echo_commands() {
    use super::checkpoint::command_is_low_information_probe;
    // A pure echo probe (with cd/export leads) carries no information → must
    // not refresh the no-progress budget.
    assert!(command_is_low_information_probe("echo \"integrate\""));
    assert!(command_is_low_information_probe("echo x"));
    assert!(command_is_low_information_probe("cd /tmp && echo done"));
    assert!(command_is_low_information_probe("echo a && echo b"));
    assert!(command_is_low_information_probe("'echo' done 2>&1"));
    assert!(!command_is_low_information_probe(
        "echo status\ncustomctl report"
    ));
    // Contains any real read-only segment → not a pure probe; still accounted
    // for normally (legitimate exploration is not penalized).
    assert!(!command_is_low_information_probe("cat version.txt"));
    assert!(!command_is_low_information_probe(
        "echo hi && cargo check --bin a"
    ));
    assert!(!command_is_low_information_probe(
        "echo start && grep foo src.rs"
    ));
    assert!(!command_is_low_information_probe("ls -la"));
    // Empty command / leading segments only → no substantive echo segment, not
    // a probe.
    assert!(!command_is_low_information_probe(""));
    assert!(!command_is_low_information_probe("cd /tmp"));
}

#[test]
fn distinct_echo_probes_do_not_each_count_as_new_evidence() {
    use super::progress::extract_round_evidence_fingerprints;
    let echo_round = |call_id: &str, cmd: &str, out: &str| {
        vec![
            crate::ai::history::Message {
                role: "assistant".to_string(),
                content: serde_json::Value::String(String::new()),
                tool_calls: Some(vec![crate::ai::types::ToolCall {
                    id: call_id.to_string(),
                    tool_type: "function".to_string(),
                    function: crate::ai::types::FunctionCall {
                        name: "execute_command".to_string(),
                        arguments: format!("{{\"command\":\"{cmd}\"}}"),
                    },
                }]),
                tool_call_id: None,
                reasoning_content: None,
            },
            crate::ai::history::Message {
                role: "tool".to_string(),
                content: serde_json::Value::String(out.to_string()),
                tool_calls: None,
                tool_call_id: Some(call_id.to_string()),
                reasoning_content: None,
            },
        ]
    };

    // Changing an echo literal must not manufacture new evidence.
    assert!(
        extract_round_evidence_fingerprints(&echo_round(
            "c1",
            "echo \\\"integrate\\\"",
            "integrate"
        ))
        .is_empty(),
        "echo probe must not count as new evidence"
    );
    assert!(
        extract_round_evidence_fingerprints(&echo_round("c2", "echo \\\"x\\\"", "x")).is_empty()
    );
    // The read-only command control still contributes an evidence fingerprint.
    assert!(
        !extract_round_evidence_fingerprints(&echo_round("c3", "cat version.txt", "1.2.3"))
            .is_empty(),
        "genuine read-only inspection must still register as evidence"
    );
}

#[test]
fn cargo_verify_evidence_normalizes_volatile_output() {
    // The same verification result (differing only in duration/compile
    // progress) → identical after normalization → same fingerprint.
    let a = normalize_verify_output(
        "   Compiling rust_tools v0.1.0 (/Users/bytedance/rust_tools)\n    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.05s\n     Running unittests src/lib.rs (target/debug/deps/rust_tools-0123abc)\nrunning 2 tests\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s",
    );
    let b = normalize_verify_output(
        "    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.09s\nrunning 2 tests\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s",
    );
    assert_eq!(a, b);
    assert!(a.contains("2 passed"));
    // A different verification result (failure) → still different after
    // normalization.
    let c = normalize_verify_output(
        "running 2 tests\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s",
    );
    assert_ne!(a, c);
    // Classifier: cargo verification subcommand (possibly with cd leads) →
    // true; non-cargo / non-verification → false.
    assert!(command_is_cargo_verify("cargo test --bin a focused_test"));
    assert!(command_is_cargo_verify("cd /tmp && cargo check --bin a"));
    assert!(!command_is_cargo_verify("git status"));
    assert!(!command_is_cargo_verify("cargo run --bin a"));
    assert!(!command_is_cargo_verify("cargo clippy --fix"));
    assert!(!command_is_cargo_verify("cargo fmt"));

    let command = "cargo test --bin a focused_test";
    let result = "test result: ok. 2 passed; 0 failed";
    assert_eq!(
        command_evidence_fingerprints(
            command,
            &format!(
                "[session test]\n[command session exited: exit code 0]\nstdout:\n    Compiling example\n{result}; finished in 0.01s\n\n[session closed; start a new command to continue]"
            )
        ),
        command_evidence_fingerprints(command, &format!("{result}; finished in 0.09s")),
    );
    assert_eq!(
        command_evidence_fingerprints(command, result),
        [content_fingerprint(&format!("execute_command\0{result}"))]
    );
    assert!(
        command_evidence_fingerprints(
            command,
            "[session check]\n[command session exited: exit code 0]\nstderr:\n    Finished in 0.05s"
        )
        .is_empty()
    );
}

#[test]
fn turn_supervisor_emits_soft_then_hard_loop_signal() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let assistant_with_same_read = |id: &str| crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "read_file".to_string(),
                arguments: "{\"path\":\"src/main.rs\",\"offset\":140,\"limit\":80}".to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    };

    // Collect the signal for each round: no trigger for the first
    // SOFT_WINDOW-1 rounds; Soft fires on round SOFT_WINDOW. Soft clears the
    // old samples, so HARD_WINDOW more repeats after the notice are required
    // before Hard fires.
    let mut signals = Vec::new();
    for i in 0..(TOOL_LOOP_SOFT_WINDOW + TOOL_LOOP_HARD_WINDOW) {
        messages.push(assistant_with_same_read(&format!("tc-{i}")));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        signals[..TOOL_LOOP_SOFT_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None)),
        "should stay quiet before the soft window fills"
    );
    assert!(matches!(
        signals[TOOL_LOOP_SOFT_WINDOW - 1],
        ToolLoopSignal::Soft
    ));
    assert!(matches!(
        signals[TOOL_LOOP_SOFT_WINDOW + TOOL_LOOP_HARD_WINDOW - 1],
        ToolLoopSignal::Hard
    ));
}

#[test]
fn task_progress_after_loop_soft_restarts_tool_loop_ladder() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();

    // Repeat the same read-only call until the soft threshold.
    for i in 0..TOOL_LOOP_SOFT_WINDOW {
        messages.push(pb_read_msg("src/main.rs", &format!("read-{i}")));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i == TOOL_LOOP_SOFT_WINDOW - 1 {
            assert!(matches!(signal, ToolLoopSignal::Soft));
        }
    }
    assert!(supervisor.loop_breaker_injected);

    // A mutation candidate after the soft notice resets the loop state.
    messages.push(pb_apply_patch_msg("patch-1"));
    assert!(matches!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS,),
        ToolLoopSignal::None
    ));
    assert!(!supervisor.loop_breaker_injected);
    assert!(supervisor.tool_signature_history.is_empty());

    // A new round of repetition must earn soft again first, not inherit the
    // old state and jump straight to hard-stop.
    for i in 0..TOOL_LOOP_SOFT_WINDOW {
        pb_successful_read_round(
            &mut messages,
            "src/other.rs",
            5,
            &format!("retry-{i}"),
            "body",
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i == TOOL_LOOP_SOFT_WINDOW - 1 {
            assert!(matches!(signal, ToolLoopSignal::Soft));
        } else {
            assert!(matches!(signal, ToolLoopSignal::None));
        }
    }
}

#[test]
fn soft_rearms_coarse_and_target_gates_so_post_soft_page_cycling_is_still_caught() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();

    // Phase 1: repeat the same read-only call until soft fires.
    for i in 0..TOOL_LOOP_SOFT_WINDOW {
        messages.push(pb_read_msg("src/main.rs", &format!("read-{i}")));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i == TOOL_LOOP_SOFT_WINDOW - 1 {
            assert!(matches!(signal, ToolLoopSignal::Soft));
        }
    }
    assert!(supervisor.loop_breaker_injected);
    // The soft handler cleared the coarse/target history and re-armed their
    // gates.
    assert!(supervisor.tool_signature_history_coarse.is_empty());
    assert!(supervisor.tool_target_history.is_empty());
    assert!(!supervisor.coarse_loop_note_injected);
    assert!(!supervisor.target_repeat_note_injected);

    // After soft, distinct `ls` commands over one directory share a coarse target.
    // The first listing adds a new target and resets loop escalation, so a full
    // coarse window must accumulate after that reset.
    let ls_variants = [
        "ls -lt /data01/logs | head -20",
        "ls -la /data01/logs | head -30",
        "ls /data01/logs 2>/dev/null",
        "ls -l /data01/logs | tail -5",
        "ls -lt /data01/logs | head -10",
        "ls -la /data01/logs | head -50",
    ];
    for (i, cmd) in ls_variants.iter().enumerate() {
        messages.push(pb_execute_command_msg(cmd, &format!("ls-{i}")));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        // Count the coarse window from the reset caused by the first listing.
        if i == TOOL_LOOP_COARSE_WINDOW {
            assert!(
                matches!(signal, ToolLoopSignal::Coarse),
                "post-soft coarse page cycling should be caught at window size"
            );
        }
    }
    assert!(supervisor.coarse_loop_note_injected);
}

#[test]
fn mark_truncation_skip_resets_full_loop_detection_ladder() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let assistant_with_read = |id: &str| crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "read_file".to_string(),
                arguments: "{\"path\":\"src/main.rs\",\"offset\":5}".to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    };

    // Round 1: accumulate until soft fires.
    for i in 0..TOOL_LOOP_SOFT_WINDOW {
        messages.push(assistant_with_read(&format!("tc-{i}")));
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }
    // Verify soft fired and the flag is set.
    assert!(supervisor.loop_breaker_injected);
    assert!(!supervisor.hard_loop_stop_injected);

    // Truncation-triggered marker: history cleared, skip +1, all flags reset.
    supervisor.mark_truncation_skip();
    assert!(supervisor.tool_signature_history.is_empty());
    assert!(supervisor.tool_signature_history_coarse.is_empty());
    assert_eq!(supervisor.skip_tool_signature_rounds, 1);
    // Key check: every one-shot flag is reset.
    assert!(!supervisor.hard_loop_stop_injected);
    assert!(!supervisor.loop_breaker_injected);
    assert!(!supervisor.coarse_loop_note_injected);

    // Truncated iteration: signature recording is skipped.
    messages.push(assistant_with_read("tc-skip"));
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::None));
    assert!(supervisor.tool_signature_history.is_empty());
    assert_eq!(supervisor.skip_tool_signature_rounds, 0);

    // Round 2: accumulate again after recovery; verify soft can fire a second
    // time.
    for i in 0..TOOL_LOOP_SOFT_WINDOW {
        messages.push(assistant_with_read(&format!("tc2-{i}")));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i == TOOL_LOOP_SOFT_WINDOW - 1 {
            assert!(matches!(signal, ToolLoopSignal::Soft));
            assert!(supervisor.loop_breaker_injected);
        } else {
            assert!(matches!(signal, ToolLoopSignal::None));
        }
    }

    // After soft a full hard window must be re-accumulated, verifying the full
    // escalation ladder is restored.
    for i in 0..TOOL_LOOP_HARD_WINDOW {
        messages.push(assistant_with_read(&format!("tc3-{i}")));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i == TOOL_LOOP_HARD_WINDOW - 1 {
            assert!(matches!(signal, ToolLoopSignal::Hard));
            assert!(supervisor.hard_loop_stop_injected);
        }
    }
}

#[test]
fn task_anchor_note_truncates_goal_text() {
    let mut messages = Vec::new();
    let long_q = "x".repeat(TASK_ANCHOR_MAX_QUESTION_CHARS + 30);
    inject_task_anchor_note(&mut messages, long_q.as_str(), 5, "test");
    let text = messages[0].content.as_str().unwrap_or_default().to_string();
    assert!(text.contains("[task-anchor]"));
    assert!(text.contains("iteration=5"));
    assert!(text.contains("…"));
}

#[test]
fn strip_volatile_args_removes_paging_keys() {
    let mut v = serde_json::json!({
        "path": "src/main.rs",
        "offset": 100,
        "limit": 80,
        "page": 2,
        "cursor": "abc",
        "max_results": 50,
        "keep": "yes"
    });
    strip_volatile_args(&mut v);
    let obj = v.as_object().unwrap();
    assert!(obj.contains_key("path"));
    assert!(obj.contains_key("keep"));
    for key in VOLATILE_ARG_KEYS {
        assert!(
            !obj.contains_key(*key),
            "volatile key {key} should be stripped"
        );
    }
}

#[test]
fn coarse_execute_command_signature_collapses_log_listing_window_variants() {
    let a = coarse_execute_command_signature("ls -lt /data01/dataagent_be/logs/ | head -20");
    let b = coarse_execute_command_signature("ls -la /data01/dataagent_be/logs/ | head -30");
    let c = coarse_execute_command_signature("ls /data01/dataagent_be/logs/ 2>/dev/null");
    assert_eq!(a, "ls:/data01/dataagent_be/logs");
    assert_eq!(a, b);
    assert_eq!(b, c);
}

#[test]
fn coarse_execute_command_signature_collapses_middle_paging_offsets() {
    // Window offsets do not identify a different resource. Strip them from
    // coarse signatures so paging one file remains recognizable as repetition,
    // while different file paths still stay distinct.
    let a = coarse_execute_command_signature("tail -c +2401 src/all_desc.txt | head -c 2400");
    let b = coarse_execute_command_signature("tail -c +4801 src/all_desc.txt | head -c 2400");
    let c = coarse_execute_command_signature("tail -c +1 src/all_desc.txt | head -c 1400");
    assert_eq!(a, "tail:src/all_desc.txt");
    assert_eq!(a, b);
    assert_eq!(b, c);
    let d = coarse_execute_command_signature("sed -n '40,80p' src/all_desc.txt");
    let e = coarse_execute_command_signature("sed -n '1,40p' src/all_desc.txt");
    assert_eq!(d, "sed:src/all_desc.txt");
    assert_eq!(d, e);
    // Different target files remain distinguished to avoid false merges.
    assert_ne!(
        a,
        coarse_execute_command_signature("tail -c +2401 other.txt")
    );
}

#[test]
fn coarse_catches_middle_paging_loop_never_from_top() {
    // Middle-file paging avoids the from-top rescan detector and changes exact
    // signatures. Coarse signatures must still recognize the shared file and
    // escalate through the coarse soft and hard windows.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let file = "src/all_desc.txt";
    let mut signals = Vec::new();
    for i in 0..TOOL_LOOP_COARSE_HARD_WINDOW {
        let offset = 2401 + i * 2400; // Mid-file offset, never 1 (from-top).
        pb_execute_command_round(
            &mut messages,
            &format!("tail -c +{offset} {file} | head -c 2400"),
            &format!("p{i}"),
        );
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        matches!(signals[TOOL_LOOP_COARSE_WINDOW - 1], ToolLoopSignal::Coarse),
        "5th middle-paging round should hit Coarse, got {:?}",
        signals[TOOL_LOOP_COARSE_WINDOW - 1]
    );
    assert!(
        matches!(
            signals[TOOL_LOOP_COARSE_HARD_WINDOW - 1],
            ToolLoopSignal::CoarseHard
        ),
        "8th middle-paging round should hit CoarseHard, got {:?}",
        signals[TOOL_LOOP_COARSE_HARD_WINDOW - 1]
    );
}

#[test]
fn coarse_execute_command_signature_keeps_search_pattern_and_path() {
    let sig = coarse_execute_command_signature(
        "grep -rl \"24394294\" /data01/dataagent_be/logs/ 2>/dev/null | head -10",
    );
    assert_eq!(sig, "grep:/data01/dataagent_be/logs#24394294");
}

#[test]
fn coarse_execute_command_signature_collapses_git_forensics_variants() {
    let log_and_status =
        coarse_execute_command_signature("git log --oneline --decorate -5 && git status --short");
    let show_pair = coarse_execute_command_signature(
        "git show --stat --oneline 5dfc5676f && git show --stat --oneline 76530274f",
    );
    let diff_pair = coarse_execute_command_signature(
        "git diff --stat 5dfc5676f^ 76530274f && git diff --stat 5dfc5676f 76530274f",
    );
    assert_eq!(log_and_status, "git:inspect");
    assert_eq!(log_and_status, show_pair);
    assert_eq!(show_pair, diff_pair);
}

#[test]
fn coarse_execute_command_signature_keeps_git_global_option_before_subcommand() {
    let with_global = coarse_execute_command_signature("git -C /tmp/worktree status --short");
    let plain = coarse_execute_command_signature("git status --short");
    assert_eq!(with_global, "git:inspect");
    assert_eq!(with_global, plain);
}

#[test]
fn coarse_execute_command_signature_keeps_git_inspection_pathspecs() {
    let first =
        coarse_execute_command_signature("git diff --stat -- src/conciliator/services/aeolus.py");
    let same_target = coarse_execute_command_signature(
        "git status --short -- src/conciliator/services/aeolus.py",
    );
    let second = coarse_execute_command_signature(
        "git diff --stat -- src/conciliator/services/meego_bot.py",
    );
    let bare_path = coarse_execute_command_signature("git diff -- README.md");

    assert_eq!(first, "git:inspect:src/conciliator/services/aeolus.py");
    assert_eq!(first, same_target);
    assert_ne!(first, second);
    assert_eq!(bare_path, "git:inspect:README.md");
}

#[test]
fn distinct_git_diff_pathspecs_do_not_trigger_coarse_loop() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();

    for i in 0..TOOL_LOOP_COARSE_HARD_WINDOW {
        let command = format!("git diff -- src/conciliator/services/service_{i}.py");
        pb_execute_command_round(&mut messages, &command, &format!("git-distinct-{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            matches!(signal, ToolLoopSignal::None),
            "distinct Git pathspec at round {} must not look like a loop: {signal:?}",
            i + 1
        );
    }
}

#[test]
fn repeated_git_inspection_of_same_path_still_triggers_coarse_hard_stop() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let path = "src/conciliator/services/aeolus.py";

    for i in 0..TOOL_LOOP_COARSE_HARD_WINDOW {
        let command = format!("git diff --unified={i} -- {path}");
        pb_execute_command_round(&mut messages, &command, &format!("git-repeat-{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i + 1 == TOOL_LOOP_COARSE_WINDOW {
            assert!(matches!(signal, ToolLoopSignal::Coarse));
        } else if i + 1 == TOOL_LOOP_COARSE_HARD_WINDOW {
            assert!(matches!(signal, ToolLoopSignal::CoarseHard));
        } else {
            assert!(matches!(signal, ToolLoopSignal::None));
        }
    }
}

#[test]
fn turn_supervisor_emits_coarse_signal_for_same_file_paging() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let assistant_paging_read = |id: &str, offset: usize| crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "read_file".to_string(),
                arguments: format!("{{\"path\":\"src/main.rs\",\"offset\":{offset},\"limit\":80}}"),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    };

    // Offsets increase every round: byte-exact signatures all differ → no
    // soft/hard; with offset/limit stripped the coarse signatures match →
    // Coarse fires once COARSE_WINDOW fills.
    let mut signals = Vec::new();
    for i in 0..TOOL_LOOP_COARSE_WINDOW {
        messages.push(assistant_paging_read(&format!("tc-{i}"), i * 80));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        signals[..TOOL_LOOP_COARSE_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None)),
        "exact paging must not trip soft/hard before coarse window fills"
    );
    assert!(matches!(signals.last().unwrap(), ToolLoopSignal::Coarse));
    assert!(supervisor.coarse_loop_note_injected);

    // Coarse notices only once: continuing the same paging returns no further
    // Coarse.
    messages.push(assistant_paging_read(
        "tc-extra",
        TOOL_LOOP_COARSE_WINDOW * 80,
    ));
    assert!(matches!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    ));
}

#[test]
fn turn_supervisor_emits_coarse_signal_for_execute_command_log_listing_variants() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let commands = [
        "ls -la /data01/dataagent_be/logs/ | head -30",
        "ls -lt /data01/dataagent_be/logs/ | head -20",
        "ls /data01/dataagent_be/logs/ | head -30",
        "ls -lt /data01/dataagent_be/logs/ 2>/dev/null | head -40",
        "ls -la /data01/dataagent_be/logs/ | head -50",
    ];
    for (i, command) in commands.iter().enumerate() {
        messages.push(crate::ai::history::Message {
            role: "assistant".to_string(),
            content: serde_json::Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: format!("tc-{i}"),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "execute_command".to_string(),
                    arguments: serde_json::json!({ "command": command }).to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        });
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i < TOOL_LOOP_COARSE_WINDOW - 1 {
            assert!(matches!(signal, ToolLoopSignal::None));
        } else {
            assert!(matches!(signal, ToolLoopSignal::Coarse));
        }
    }
    assert!(supervisor.coarse_loop_note_injected);
}

#[test]
fn turn_supervisor_emits_coarse_signal_for_execute_command_git_forensics_variants() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let commands = [
        "git log --oneline --decorate -5 && git status --short",
        "git show --stat --oneline 5dfc5676f && git show --stat --oneline 76530274f",
        "git diff --stat 5dfc5676f^ 76530274f && git diff --stat 5dfc5676f 76530274f",
        "git show --format=fuller --name-status 5dfc5676f && git show --format=fuller --name-status 76530274f",
        "git reflog -8 --date=iso --format='%h %gd %gs %cd' && git status --short --branch",
    ];
    for (i, command) in commands.iter().enumerate() {
        messages.push(crate::ai::history::Message {
            role: "assistant".to_string(),
            content: serde_json::Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: format!("git-tc-{i}"),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "execute_command".to_string(),
                    arguments: serde_json::json!({ "command": command }).to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        });
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i < TOOL_LOOP_COARSE_WINDOW - 1 {
            assert!(matches!(signal, ToolLoopSignal::None));
        } else {
            assert!(matches!(signal, ToolLoopSignal::Coarse));
        }
    }
    assert!(supervisor.coarse_loop_note_injected);
}

#[test]
fn turn_supervisor_escalates_execute_command_git_forensics_to_hard_stop() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let commands = [
        "git log --oneline --decorate -5 && git status --short",
        "git show --stat --oneline 5dfc5676f && git show --stat --oneline 76530274f",
        "git diff --stat 5dfc5676f^ 76530274f && git diff --stat 5dfc5676f 76530274f",
        "git show --format=fuller --name-status 5dfc5676f && git show --format=fuller --name-status 76530274f",
        "git reflog -8 --date=iso --format='%h %gd %gs %cd' && git status --short --branch",
        "git diff-tree --no-commit-id --name-status -r 5dfc5676f && git diff-tree --no-commit-id --name-status -r 76530274f",
        "git show --format=fuller --name-status 76530274f -- && git status --short",
        "git log --graph --decorate --oneline -10 && git reflog -5 --date=iso",
    ];
    let mut signals = Vec::new();
    for (i, command) in commands.iter().enumerate() {
        messages.push(crate::ai::history::Message {
            role: "assistant".to_string(),
            content: serde_json::Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: format!("git-hard-{i}"),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "execute_command".to_string(),
                    arguments: serde_json::json!({ "command": command }).to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        });
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        signals[..TOOL_LOOP_COARSE_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None))
    );
    assert!(matches!(
        signals[TOOL_LOOP_COARSE_WINDOW - 1],
        ToolLoopSignal::Coarse
    ));
    assert!(
        signals[TOOL_LOOP_COARSE_WINDOW..TOOL_LOOP_COARSE_HARD_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None))
    );
    assert!(matches!(
        signals[TOOL_LOOP_COARSE_HARD_WINDOW - 1],
        ToolLoopSignal::CoarseHard
    ));
    assert!(supervisor.hard_loop_stop_injected);
}

#[test]
fn turn_supervisor_escalates_execute_command_coarse_loop_to_hard_stop() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let commands = [
        "ls -la /data01/dataagent_be/logs/ | head -30",
        "ls -lt /data01/dataagent_be/logs/ | head -20",
        "ls /data01/dataagent_be/logs/ | head -30",
        "ls -lt /data01/dataagent_be/logs/ 2>/dev/null | head -40",
        "ls -la /data01/dataagent_be/logs/ | head -50",
        "ls -lt /data01/dataagent_be/logs/ | head -10",
        "ls -la /data01/dataagent_be/logs/ 2>/dev/null | head -25",
        "ls -lt /data01/dataagent_be/logs/ | head -60",
    ];
    let mut signals = Vec::new();
    for (i, command) in commands.iter().enumerate() {
        messages.push(crate::ai::history::Message {
            role: "assistant".to_string(),
            content: serde_json::Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: format!("tc-hard-{i}"),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "execute_command".to_string(),
                    arguments: serde_json::json!({ "command": command }).to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        });
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        signals[..TOOL_LOOP_COARSE_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None))
    );
    assert!(matches!(
        signals[TOOL_LOOP_COARSE_WINDOW - 1],
        ToolLoopSignal::Coarse
    ));
    assert!(
        signals[TOOL_LOOP_COARSE_WINDOW..TOOL_LOOP_COARSE_HARD_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None))
    );
    assert!(matches!(
        signals[TOOL_LOOP_COARSE_HARD_WINDOW - 1],
        ToolLoopSignal::CoarseHard
    ));
    assert!(supervisor.hard_loop_stop_injected);
}

#[test]
fn coarse_loop_note_allows_distinct_sub_questions() {
    let mut messages = Vec::new();
    inject_coarse_loop_note(&mut messages);
    let text = messages[0].content.as_str().unwrap_or_default().to_string();
    assert!(text.contains("[low-yield-repetition]"));
    assert!(text.contains("distinct and well-defined sub-questions"));
    assert!(text.contains("not necessarily an error"));
}

#[test]
fn tool_round_checkpoints_scale_and_stop_before_hard_limit() {
    assert_eq!(TOOL_ROUND_CHECKPOINT, 16);
    assert_eq!(initial_tool_round_checkpoint(0), 1);
    assert_eq!(initial_tool_round_checkpoint(1), 1);
    assert_eq!(initial_tool_round_checkpoint(10), 5);
    assert_eq!(initial_tool_round_checkpoint(4096), TOOL_ROUND_CHECKPOINT);
    assert_eq!(tool_round_checkpoint_threshold(4096, 0), Some(16));
    assert_eq!(tool_round_checkpoint_threshold(4096, 1), Some(32));
    assert_eq!(tool_round_checkpoint_threshold(4096, 2), Some(64));
    assert_eq!(tool_round_checkpoint_threshold(10, 0), Some(5));
    assert_eq!(tool_round_checkpoint_threshold(10, 1), None);
}

#[test]
fn tool_round_checkpoints_are_staged() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    supervisor.iteration = 15;
    assert!(
        supervisor
            .maybe_inject_tool_round_checkpoint(
                &mut messages,
                4096,
                ToolRoundCheckpointPhase::Explore,
            )
            .is_none()
    );
    for (iteration, expected_level) in [(16, "review"), (32, "restrict"), (64, "finalize")] {
        supervisor.iteration = iteration;
        let checkpoint = supervisor
            .maybe_inject_tool_round_checkpoint(
                &mut messages,
                4096,
                ToolRoundCheckpointPhase::Explore,
            )
            .expect("checkpoint should fire");
        assert_eq!(checkpoint.threshold, iteration);
        assert!(
            messages
                .last()
                .and_then(|message| message.content.as_str())
                .is_some_and(|text| text.contains(&format!("level={expected_level}")))
        );
    }
    supervisor.iteration = 65;
    assert!(
        supervisor
            .maybe_inject_tool_round_checkpoint(
                &mut messages,
                4096,
                ToolRoundCheckpointPhase::Explore,
            )
            .is_none()
    );
    assert_eq!(messages.len(), 3);
}

#[test]
fn tool_round_checkpoint_never_forbids_tool_calls_at_any_level() {
    let phases = [
        ToolRoundCheckpointPhase::Explore,
        ToolRoundCheckpointPhase::ImplementedNeedsVerification,
        ToolRoundCheckpointPhase::VerifiedNeedsFinalization,
        ToolRoundCheckpointPhase::RecoveringFromError,
    ];
    for level_index in 0..3 {
        for phase in phases {
            let checkpoint = ToolRoundCheckpoint {
                level: ToolRoundCheckpointLevel::from_index(level_index),
                phase,
                threshold: 16,
            };
            let mut messages = Vec::new();
            inject_tool_round_checkpoint_note(&mut messages, 16, checkpoint);
            let text = messages[0].content.as_str().unwrap_or_default().to_string();
            assert!(
                text.contains("Checkpoints are advisory pacing only")
                    && text.contains("no checkpoint forbids tool calls"),
                "level {level_index} phase {phase:?} must carry the advisory-only guarantee"
            );
            assert!(
                text.contains("Precedence:"),
                "level {level_index} phase {phase:?} must carry the level-over-phase precedence rule"
            );
            for forbidden in [
                "do not call any more tools",
                "do not call further tools",
                "wrap up immediately",
                "complete the answer",
            ] {
                assert!(
                    !text.contains(forbidden),
                    "level {level_index} phase {phase:?} must not force a stop, found: {forbidden}"
                );
            }
        }
    }
}

#[test]
fn tool_round_checkpoint_record_is_a_persistable_one_line_marker() {
    let checkpoint = ToolRoundCheckpoint {
        level: ToolRoundCheckpointLevel::from_index(2),
        phase: ToolRoundCheckpointPhase::VerifiedNeedsFinalization,
        threshold: 64,
    };
    let record = tool_round_checkpoint_record(64, checkpoint);
    assert_eq!(record.role, crate::ai::history::ROLE_INTERNAL_NOTE);
    let text = record.content.as_str().unwrap_or_default().to_string();
    assert!(
        text.starts_with("[tool-round-checkpoint recorded "),
        "marker must be past-tense observation, got: {text}"
    );
    assert!(!text.contains('\n'), "marker must stay one line");
    for part in [
        "level=finalize",
        "phase=verification-success",
        "round=64",
        "threshold=64",
        "action=checkpoint-and-continue",
    ] {
        assert!(
            text.contains(part),
            "marker must contain {part}, got: {text}"
        );
    }
    for instruction in ["do not", "Do not", "must", "should"] {
        assert!(
            !text.contains(instruction),
            "marker must not read as an instruction, found: {instruction}"
        );
    }
}

fn checkpoint_tool_round(
    call_id: &str,
    name: &str,
    arguments: serde_json::Value,
    result: &str,
) -> Vec<crate::ai::history::Message> {
    vec![
        crate::ai::history::Message {
            role: "assistant".to_string(),
            content: serde_json::Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: call_id.to_string(),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: name.to_string(),
                    arguments: arguments.to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        },
        crate::ai::history::Message {
            role: "tool".to_string(),
            content: serde_json::Value::String(result.to_string()),
            tool_calls: None,
            tool_call_id: Some(call_id.to_string()),
            reasoning_content: None,
        },
    ]
}

#[test]
fn tool_round_checkpoint_phase_tracks_mutation_verification_and_failure() {
    let read_round = checkpoint_tool_round(
        "read",
        "read_file",
        serde_json::json!({"file_path": "/tmp/demo"}),
        "contents",
    );
    assert_eq!(
        tool_round_checkpoint_phase(&read_round, &read_round),
        ToolRoundCheckpointPhase::Explore
    );

    let mutation_round = checkpoint_tool_round(
        "patch",
        "apply_patch",
        serde_json::json!({"patch": "demo", "dry_run": false}),
        "Done!",
    );
    assert_eq!(
        tool_round_checkpoint_phase(&mutation_round, &mutation_round),
        ToolRoundCheckpointPhase::ImplementedNeedsVerification
    );

    let verification_round = checkpoint_tool_round(
        "check",
        "execute_command",
        serde_json::json!({"command": "cargo check --bin a"}),
        "Finished dev profile",
    );
    assert_eq!(
        tool_round_checkpoint_phase(&verification_round, &verification_round),
        ToolRoundCheckpointPhase::Explore
    );
    let mut verified_turn = mutation_round.clone();
    verified_turn.extend(verification_round.clone());
    assert_eq!(
        tool_round_checkpoint_phase(&verification_round, &verified_turn),
        ToolRoundCheckpointPhase::VerifiedNeedsFinalization
    );

    let failed_round = checkpoint_tool_round(
        "test",
        "execute_command",
        serde_json::json!({"command": "cargo test --bin a focused_test"}),
        "Exit code: 101\nfailed",
    );
    let mut failed_turn = mutation_round;
    failed_turn.extend(failed_round.clone());
    assert_eq!(
        tool_round_checkpoint_phase(&failed_round, &failed_turn),
        ToolRoundCheckpointPhase::RecoveringFromError
    );

    let mut verification_before_mutation = checkpoint_tool_round(
        "check-first",
        "execute_command",
        serde_json::json!({"command": "cargo check --bin a"}),
        "Finished dev profile",
    );
    verification_before_mutation.extend(checkpoint_tool_round(
        "patch-last",
        "apply_patch",
        serde_json::json!({"patch": "demo", "dry_run": false}),
        "Done!",
    ));
    assert_eq!(
        tool_round_checkpoint_phase(&verification_before_mutation, &verification_before_mutation,),
        ToolRoundCheckpointPhase::ImplementedNeedsVerification
    );

    let failed_check = checkpoint_tool_round(
        "failed-check",
        "execute_command",
        serde_json::json!({"command": "cargo test --bin a focused_test"}),
        "Exit code: 101\nfailed",
    );
    let repair = checkpoint_tool_round(
        "repair",
        "apply_patch",
        serde_json::json!({"patch": "demo", "dry_run": false}),
        "Done!",
    );
    let passing_check = checkpoint_tool_round(
        "passing-check",
        "execute_command",
        serde_json::json!({"command": "cargo test --bin a focused_test"}),
        "test result: ok",
    );
    let mut repaired_after_failure = vec![failed_check[0].clone()];
    repaired_after_failure[0]
        .tool_calls
        .as_mut()
        .expect("assistant batch")
        .extend(repair[0].tool_calls.clone().expect("repair call"));
    repaired_after_failure[0]
        .tool_calls
        .as_mut()
        .expect("assistant batch")
        .extend(passing_check[0].tool_calls.clone().expect("passing call"));
    repaired_after_failure.extend([
        failed_check[1].clone(),
        repair[1].clone(),
        passing_check[1].clone(),
    ]);
    assert_eq!(
        tool_round_checkpoint_phase(&repaired_after_failure, &repaired_after_failure),
        ToolRoundCheckpointPhase::VerifiedNeedsFinalization
    );
}

#[test]
fn agent_team_temp_write_does_not_disable_read_only_progress_guard() {
    let temp_write_round = checkpoint_tool_round(
        "temp-write",
        "write_file",
        serde_json::json!({
            "file_path": "probe.py",
            "content": "print('ok')\n",
            "temp": true,
        }),
        "File written successfully",
    );

    assert!(!round_has_mutation(&temp_write_round));
}

#[test]
fn session_poll_is_not_a_workspace_mutation() {
    // Session control moved to `command_session`; `execute_command` rejects a
    // bare `session_id`, and an unknown command intent counts as a mutation.
    let poll_round = checkpoint_tool_round(
        "poll-1",
        "command_session",
        serde_json::json!({"action": "poll", "session_id": "cmd-1"}),
        "Exit code: 101\n[session cmd-1]\ntest result: FAILED",
    );
    assert!(
        !round_has_mutation(&poll_round),
        "polling an existing session must not refresh the mutation/progress budget"
    );
}

#[test]
fn agent_team_delegation_does_not_disable_read_only_progress_guard() {
    let mut messages = checkpoint_tool_round(
        "spawn-1",
        "task_spawn",
        serde_json::json!({
            "tasks": [{
                "description": "inspect independent branch",
                "prompt": "Inspect one independent branch and report evidence.",
            }],
        }),
        r#"{"task_id":"child-1"}"#,
    );
    assert!(round_has_mutation(&messages));
    assert!(!round_has_project_mutation(&messages));

    let mut supervisor = TurnSupervisor::default();
    supervisor.next_iteration();
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::None));
    assert!(!supervisor.progress.observed_project_mutation_this_turn);

    let mut hard_stopped = false;
    for i in 1..=(READ_ONLY_BREADTH_HARD_STOP_TARGETS + 4) {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/after_delegation_{i}.rs"),
            0,
            &format!("read-{i}"),
            &format!("independent evidence {i}"),
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
            "delegation starts a broad investigation whose new evidence must not be cut off (round {i})"
        );
    }
    for i in 1..=READ_ONLY_BREADTH_HARD_STALL_ROUNDS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/after_delegation_stalled_{i}.rs"),
            0,
            &format!("stalled-{i}"),
            "independent evidence 1",
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard) {
            hard_stopped = true;
            break;
        }
    }
    assert!(
        hard_stopped,
        "delegation is progress, but must not permanently disable the read-only breadth ceiling once evidence stalls"
    );
}

#[test]
fn agent_team_read_only_breadth_note_redirects_to_delegation() {
    let mut team_messages = Vec::new();
    inject_read_only_breadth_note(&mut team_messages, true);
    let team_note = team_messages[0]
        .content
        .as_str()
        .expect("breadth note should be text");
    assert!(team_note.contains("an active skill requires delegation"));
    assert!(team_note.contains("delegate any remaining branches now"));

    let mut ordinary_messages = Vec::new();
    inject_read_only_breadth_note(&mut ordinary_messages, false);
    let ordinary_note = ordinary_messages[0]
        .content
        .as_str()
        .expect("breadth note should be text");
    assert!(!ordinary_note.contains("an active skill requires delegation"));
}

#[test]
fn required_delegation_advisory_fires_once_on_first_parent_mutation() {
    let mut progress = ProgressLedger {
        delegation_required: true,
        ..ProgressLedger::default()
    };
    let read = crate::ai::types::ToolCall {
        id: "read".to_string(),
        tool_type: "function".to_string(),
        function: crate::ai::types::FunctionCall {
            name: "read_file".to_string(),
            arguments: "{}".to_string(),
        },
    };
    let mutation = crate::ai::types::ToolCall {
        id: "patch".to_string(),
        tool_type: "function".to_string(),
        function: crate::ai::types::FunctionCall {
            name: "apply_patch".to_string(),
            arguments: "{}".to_string(),
        },
    };

    let mut messages = Vec::new();
    assert!(!progress.observe_delegation_calls(&[read]));
    if progress.observe_delegation_calls(std::slice::from_ref(&mutation)) {
        inject_delegation_required_advisory(&mut messages);
    }
    if progress.observe_delegation_calls(&[mutation]) {
        inject_delegation_required_advisory(&mut messages);
    }
    assert_eq!(messages.len(), 1);
    assert!(
        messages[0]
            .content
            .as_str()
            .is_some_and(|text| text.contains("Hand the edit to a subagent"))
    );
}

#[test]
fn delegation_tracking_is_noop_without_required_declaration() {
    let mut progress = ProgressLedger::default();
    let mutation = crate::ai::types::ToolCall {
        id: "write".to_string(),
        tool_type: "function".to_string(),
        function: crate::ai::types::FunctionCall {
            name: "write_file".to_string(),
            arguments: "{}".to_string(),
        },
    };

    assert!(!progress.observe_delegation_calls(&[mutation]));
    assert_eq!(progress.delegation_calls_this_turn, 0);
    assert!(!progress.delegation_advisory.injected);
}

#[test]
fn required_delegation_without_tool_calls_stays_idle() {
    let progress = ProgressLedger {
        delegation_required: true,
        ..ProgressLedger::default()
    };

    assert_eq!(progress.delegation_calls_this_turn, 0);
    assert_eq!(progress.work_rounds_before_delegation, 0);
    assert!(!progress.delegation_advisory.injected);
}

#[test]
fn required_delegation_advisory_fires_on_third_read_only_round() {
    for required in [true, false] {
        let mut supervisor = TurnSupervisor::default();
        supervisor.progress.delegation_required = required;
        let mut messages = Vec::new();
        let mut advisory_count = 0;
        for (round, required_signal) in [
            (1, ToolLoopSignal::None),
            (2, ToolLoopSignal::None),
            (3, ToolLoopSignal::DelegationRequired),
            (4, ToolLoopSignal::None),
            (5, ToolLoopSignal::None),
        ] {
            supervisor.next_iteration();
            pb_successful_read_round(
                &mut messages,
                &format!("src/discovery_{round}.rs"),
                0,
                &format!("read-{round}"),
                &format!("new evidence {round}"),
            );
            let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
            let expected = if required {
                required_signal
            } else {
                ToolLoopSignal::None
            };
            assert_eq!(signal, expected, "required={required}, round={round}");
            if signal == ToolLoopSignal::DelegationRequired {
                advisory_count += 1;
                assert_eq!(
                    signal.intervention(),
                    Some(("delegation_required", SignalKind::Advisory))
                );
                inject_delegation_exploration_advisory(&mut messages);
            }
            assert_eq!(
                advisory_count,
                usize::from(required && round >= 3),
                "required={required}, round={round}"
            );
            assert_eq!(supervisor.progress.consecutive_no_progress, 0);
        }
        assert_eq!(advisory_count, usize::from(required));
        assert_eq!(supervisor.progress.delegation_advisory.injected, required);
        assert_eq!(
            supervisor.progress.work_rounds_before_delegation,
            if required { 5 } else { 0 }
        );
        if required {
            let note = messages
                .iter()
                .find(|message| message.role == crate::ai::history::ROLE_INTERNAL_NOTE)
                .and_then(|message| message.content.as_str())
                .expect("the scheduling advisory should be injected");
            assert!(
                note.contains(
                    "Acceptance-only review under the active acceptance rules does not require a fresh discovery spawn, including across turns"
                ),
                "{note}"
            );
            assert!(
                note.contains(
                    "the parent may only read a worker's already-returned exact final artifact/version and matching evidence"
                ),
                "{note}"
            );
            assert!(
                note.contains(
                    "This exception does not cover new searches, additional fact-finding, edits, command execution, or verification of artifacts the worker has not returned"
                ),
                "{note}"
            );
            assert!(
                note.contains(
                    "For new discovery or implementation work: Delegate a bounded discovery task now"
                ),
                "{note}"
            );
            assert!(note.contains("does not require the parent to finish discovery first"));
            assert!(note.contains("Tools remain available"));
            supervisor.progress.reset_after_truncation();
            assert!(supervisor.progress.delegation_advisory.injected);
            let mutation = pb_apply_patch_msg("later-patch");
            assert!(
                !supervisor
                    .progress
                    .observe_delegation_calls(mutation.tool_calls.as_deref().unwrap())
            );
        }
    }
}

#[test]
fn required_delegation_advisory_fires_on_unclassified_command_round() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.progress.delegation_required = true;
    let command = "bytedcli --json insearch get https://example.com";
    let mut messages = Vec::new();
    pb_execute_command_round(&mut messages, command, "insearch");

    assert!(!execute_command_is_read_only(command));
    assert!(round_has_mutation(&messages));
    assert!(
        !supervisor
            .progress
            .observe_delegation_calls(messages[0].tool_calls.as_deref().unwrap())
    );
    assert_eq!(supervisor.progress.delegation_calls_this_turn, 0);

    for round in 1..=REQUIRED_DELEGATION_WORK_ROUNDS {
        if round > 1 {
            pb_execute_command_round(&mut messages, command, &format!("insearch-{round}"));
        }
        supervisor.next_iteration();
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert_eq!(
            signal,
            if round == REQUIRED_DELEGATION_WORK_ROUNDS {
                ToolLoopSignal::DelegationRequired
            } else {
                ToolLoopSignal::None
            },
            "round={round}"
        );
        assert_eq!(supervisor.progress.work_rounds_before_delegation, round);
        assert_eq!(supervisor.progress.consecutive_no_progress, 0);
    }
    assert!(supervisor.progress.delegation_advisory.injected);
    assert_eq!(
        supervisor.progress.work_rounds_before_delegation,
        REQUIRED_DELEGATION_WORK_ROUNDS
    );
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);

    inject_delegation_exploration_advisory(&mut messages);
    assert!(
        messages
            .last()
            .and_then(|message| message.content.as_str())
            .is_some_and(|text| text.contains("Delegate a bounded discovery task now"))
    );
}

#[test]
fn required_delegation_advisory_skips_coordination_only_rounds() {
    for name in [
        "task_spawn",
        "task_wait",
        "task_status",
        "task_cancel",
        "task_audit",
        "task_evidence_read",
        "task_integrate",
        "plan",
        "plan_update",
    ] {
        let mut supervisor = TurnSupervisor::default();
        supervisor.progress.delegation_required = true;
        let mut messages = Vec::new();
        pb_task_round(
            &mut messages,
            name,
            serde_json::json!({}),
            "coordination",
            "No tasks running.",
        );

        // Do not let prior delegation-call tracking mask the round classifier's exemption.
        supervisor.next_iteration();
        assert_eq!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None,
            "coordination tool: {name}"
        );
        assert!(!supervisor.progress.delegation_advisory.injected, "{name}");
        assert_eq!(supervisor.progress.work_rounds_before_delegation, 0);
    }
}

#[test]
fn required_delegation_tracks_work_rounds_until_delegation() {
    for name in ["task_spawn"] {
        let mut supervisor = TurnSupervisor::default();
        supervisor.progress.delegation_required = true;
        let mut messages = Vec::new();
        supervisor.next_iteration();
        pb_successful_read_round(&mut messages, "src/discovery.rs", 0, "read", "new evidence");
        assert_eq!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None,
        );
        assert_eq!(supervisor.progress.delegation_calls_this_turn, 0);

        let mut delegation = pb_read_msg("unused", "delegate");
        let calls = delegation.tool_calls.as_mut().unwrap();
        calls[0].function.name = name.to_string();
        assert!(!supervisor.progress.observe_delegation_calls(calls));
        assert_eq!(supervisor.progress.delegation_calls_this_turn, 1);
        assert_eq!(supervisor.progress.work_rounds_before_delegation, 1);
        assert!(!supervisor.progress.delegation_advisory.injected);
    }
}

#[test]
fn required_delegation_advisory_checks_broad_batches_and_repeated_targets() {
    let mut batch_supervisor = TurnSupervisor::default();
    batch_supervisor.progress.delegation_required = true;
    let calls = (0..12)
        .flat_map(|target| {
            pb_read_msg(&format!("src/batch_{target}.rs"), &format!("read-{target}"))
                .tool_calls
                .unwrap()
        })
        .collect();
    let mut batch = pb_read_msg("unused", "unused");
    batch.tool_calls = Some(calls);
    batch_supervisor.next_iteration();
    assert_eq!(
        batch_supervisor.record_tool_signatures(&[batch], PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
    );
    assert_eq!(batch_supervisor.progress.work_rounds_before_delegation, 1);
    assert_eq!(batch_supervisor.progress.seen_targets.len(), 12);
    assert!(!batch_supervisor.progress.delegation_advisory.injected);

    let mut supervisor = TurnSupervisor::default();
    supervisor.progress.delegation_required = true;
    let mut messages = Vec::new();
    let rounds = REQUIRED_DELEGATION_WORK_ROUNDS + 2;
    for round in 1..=rounds {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            "src/one_target.rs",
            round,
            &format!("read-{round}"),
            &format!("new page {round}"),
        );
        // Isolate progress sampling from the separate same-target loop detectors.
        let signal = supervisor.assess_progress(&messages, &messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert_eq!(
            signal,
            if round == REQUIRED_DELEGATION_WORK_ROUNDS {
                ToolLoopSignal::DelegationRequired
            } else {
                ToolLoopSignal::None
            }
        );
        if round == REQUIRED_DELEGATION_WORK_ROUNDS + 1 {
            supervisor.progress.reset_after_truncation();
            assert!(supervisor.progress.delegation_advisory.injected);
        }
    }
    assert_eq!(supervisor.progress.seen_targets.len(), 1);
    assert_eq!(supervisor.progress.work_rounds_before_delegation, rounds);
}

#[test]
fn required_delegation_exploration_advisory_skips_mutation_round() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.progress.delegation_required = true;
    let mut mutation = pb_apply_patch_msg("patch");
    mutation.tool_calls.as_mut().unwrap().extend(
        pb_read_msg("src/discovery.rs", "mixed-read")
            .tool_calls
            .unwrap(),
    );
    supervisor.next_iteration();
    // Keep the separate mutation advisory out of this test so its one-shot flag cannot mask the guard.
    assert_eq!(
        supervisor.record_tool_signatures(&[mutation], PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
    );
    assert!(!supervisor.progress.delegation_advisory.injected);
    assert_eq!(supervisor.progress.work_rounds_before_delegation, 0);

    let mut messages = Vec::new();
    for round in 1..=REQUIRED_DELEGATION_WORK_ROUNDS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/after_patch_discovery_{round}.rs"),
            0,
            &format!("read-after-patch-{round}"),
            "new evidence",
        );
        assert_eq!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            if round == REQUIRED_DELEGATION_WORK_ROUNDS {
                ToolLoopSignal::DelegationRequired
            } else {
                ToolLoopSignal::None
            },
        );
        assert_eq!(supervisor.progress.work_rounds_before_delegation, round);
    }
}

fn delegation_test_message(role: &str, content: serde_json::Value) -> history::Message {
    history::Message {
        role: role.to_string(),
        content,
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }
}

#[test]
fn required_delegation_skip_matches_only_assistant_line_prefixes() {
    for text in [
        "Delegation skip: unsafe dependency",
        "Context\n \t dElEgAtIoN sKiP: shared state \r\nNext step",
        "Delegation skip:",
    ] {
        for content in [
            serde_json::json!(text),
            serde_json::json!([{"type": "text", "text": text}]),
        ] {
            let mut state = DelegationAdvisoryState::default();
            state.observe_current_turn_messages(&[delegation_test_message("assistant", content)]);
            assert!(state.skipped, "{text}");
            assert!(!state.try_inject());
            assert!(!state.injected);
        }
    }
    for (role, text) in [
        ("user", "Delegation skip: user quoting policy"),
        ("tool", "Delegation skip: file content"),
        (history::ROLE_INTERNAL_NOTE, "Delegation skip: runtime note"),
        ("assistant", "Quoted Delegation skip: unsafe"),
        ("assistant", "Delegation skip without a colon"),
        ("assistant", "委派 skip: dependency"),
    ] {
        let mut state = DelegationAdvisoryState::default();
        state.observe_current_turn_messages(&[delegation_test_message(
            role,
            serde_json::json!(text),
        )]);
        assert!(!state.skipped, "role={role}, text={text}");
    }
}

#[test]
fn required_delegation_skip_silences_current_turn_and_rearms_next_turn() {
    let mut canonical = vec![
        delegation_test_message("user", serde_json::json!("first task")),
        delegation_test_message(
            "assistant",
            serde_json::json!("Delegation skip: the next step needs exclusive state"),
        ),
        history::runtime_synthetic_user_message(serde_json::json!("child result")),
    ];
    let mut supervisor = TurnSupervisor::default();
    supervisor.progress.delegation_required = true;
    supervisor
        .progress
        .delegation_advisory
        .observe_current_turn_messages(&canonical);
    assert!(supervisor.progress.delegation_advisory.skipped);
    let mut messages = Vec::new();
    for round in 1..=5 {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/skipped_{round}.rs"),
            0,
            &format!("read-{round}"),
            "evidence",
        );
        assert_eq!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
        assert!(!supervisor.progress.delegation_advisory.injected);
        assert_eq!(supervisor.progress.work_rounds_before_delegation, round);
    }
    supervisor.progress.reset_after_truncation();
    assert_eq!(supervisor.progress.work_rounds_before_delegation, 5);
    let mutation = pb_apply_patch_msg("skipped-patch");
    assert!(
        !supervisor
            .progress
            .observe_delegation_calls(mutation.tool_calls.as_deref().unwrap())
    );
    assert!(!supervisor.progress.delegation_advisory.injected);

    canonical.push(delegation_test_message(
        "user",
        serde_json::json!("second task"),
    ));
    canonical.push(delegation_test_message(
        "assistant",
        serde_json::json!("Working on it."),
    ));
    let mut next_turn = TurnSupervisor::default();
    next_turn.progress.delegation_required = true;
    next_turn
        .progress
        .delegation_advisory
        .observe_current_turn_messages(&canonical);
    assert!(!next_turn.progress.delegation_advisory.skipped);
    for round in 1..=3 {
        next_turn.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/rearmed_{round}.rs"),
            0,
            &format!("next-read-{round}"),
            "evidence",
        );
        assert_eq!(
            next_turn.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            if round == 3 {
                ToolLoopSignal::DelegationRequired
            } else {
                ToolLoopSignal::None
            }
        );
    }
}

#[test]
fn required_delegation_skip_reads_execution_before_narration_truncation() {
    let text = format!(
        "{}\nDelegation skip: exclusive state",
        "narration ".repeat(100)
    );
    let mut state = DelegationAdvisoryState::default();
    let execution =
        IterationExecution::ToolCall(crate::ai::driver::turn_runtime::types::ToolCallExecution {
            stream_result: crate::ai::types::StreamResult {
                assistant_text: text,
                ..crate::ai::types::StreamResult::default()
            },
            allowed_tool_names: FastSet::default(),
        });
    state.observe_execution(&execution);
    assert!(state.skipped);
    let mut progress = ProgressLedger {
        delegation_required: true,
        delegation_advisory: state,
        ..ProgressLedger::default()
    };
    let mutation = pb_apply_patch_msg("same-response-patch");
    assert!(!progress.observe_delegation_calls(mutation.tool_calls.as_deref().unwrap()));
    assert!(!progress.delegation_advisory.injected);
}

#[test]
fn required_delegation_advisory_state_survives_recursive_body() {
    for skip in [false, true] {
        let mut first_body = TurnSupervisor::default();
        first_body.progress.delegation_required = true;
        if skip {
            first_body
                .progress
                .delegation_advisory
                .observe_assistant_text("Delegation skip: exclusive state");
        }
        let mut messages = Vec::new();
        let mut advisory_count = 0;
        for round in 1..=REQUIRED_DELEGATION_WORK_ROUNDS {
            first_body.next_iteration();
            pb_successful_read_round(
                &mut messages,
                &format!("src/first_body_{round}.rs"),
                0,
                &format!("first-read-{round}"),
                "evidence",
            );
            if first_body.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS)
                == ToolLoopSignal::DelegationRequired
            {
                advisory_count += 1;
                inject_delegation_exploration_advisory(&mut messages);
            }
        }
        // Mirror run_turn_body: rebuild the supervisor while passing its advisory state.
        let mut recursive_body = TurnSupervisor::default();
        recursive_body.progress.delegation_required = true;
        recursive_body.progress.delegation_advisory = first_body.progress.delegation_advisory;
        for round in 1..=(REQUIRED_DELEGATION_WORK_ROUNDS + 2) {
            recursive_body.next_iteration();
            pb_successful_read_round(
                &mut messages,
                &format!("src/recursive_body_{round}.rs"),
                0,
                &format!("recursive-read-{round}"),
                "evidence",
            );
            assert_eq!(
                recursive_body.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
                ToolLoopSignal::None
            );
        }
        let mutation = pb_apply_patch_msg("recursive-patch");
        assert!(
            !recursive_body
                .progress
                .observe_delegation_calls(mutation.tool_calls.as_deref().unwrap())
        );
        assert_eq!(advisory_count, usize::from(!skip));
        assert_eq!(
            messages
                .iter()
                .filter(|message| message.content.as_str().is_some_and(|text| {
                    text.starts_with("[delegation-required-exploration-advisory]")
                }))
                .count(),
            usize::from(!skip)
        );
        assert_eq!(recursive_body.progress.delegation_advisory.skipped, skip);
        assert_eq!(recursive_body.progress.delegation_advisory.injected, !skip);
    }
}

#[test]
fn required_delegation_advisory_stands_down_after_delegation() {
    for name in ["task_spawn"] {
        for read_first in [None, Some(false), Some(true)] {
            let mut supervisor = TurnSupervisor::default();
            supervisor.progress.delegation_required = true;
            let mut spawn = pb_read_msg("unused", "spawn");
            let calls = spawn.tool_calls.as_mut().unwrap();
            calls[0].function.name = name.to_string();
            if let Some(read_first) = read_first {
                calls.extend(
                    pb_read_msg("src/parent_discovery.rs", "mixed-read")
                        .tool_calls
                        .unwrap(),
                );
                if read_first {
                    calls.reverse();
                }
            }
            assert!(!supervisor.progress.observe_delegation_calls(calls));
            supervisor.next_iteration();
            assert_eq!(
                supervisor.record_tool_signatures(&[spawn], PROGRESS_FREE_EXPLORE_ROUNDS),
                ToolLoopSignal::None,
            );

            let mut messages = Vec::new();
            for round in 1..=(REQUIRED_DELEGATION_WORK_ROUNDS + 2) {
                supervisor.next_iteration();
                pb_successful_read_round(
                    &mut messages,
                    &format!("src/worker_owned_{round}.rs"),
                    0,
                    &format!("read-{round}"),
                    &format!("evidence {round}"),
                );
                assert_eq!(
                    supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
                    ToolLoopSignal::None,
                );
            }
            assert!(!supervisor.progress.delegation_advisory.injected);
            assert_eq!(supervisor.progress.work_rounds_before_delegation, 0);
            assert_eq!(supervisor.progress.delegation_calls_this_turn, 1);
        }
    }
}

// Progress-budget tests cover new targets, repeated evidence, failures, and mutations.

fn pb_read_msg(path: &str, id: &str) -> crate::ai::history::Message {
    crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "read_file".to_string(),
                arguments: format!("{{\"path\":\"{path}\"}}"),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn pb_successful_read_round(
    messages: &mut Vec<crate::ai::history::Message>,
    path: &str,
    offset: usize,
    id: &str,
    result: &str,
) {
    messages.push(crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "read_file".to_string(),
                arguments: format!("{{\"path\":\"{path}\",\"offset\":{offset}}}"),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    });
    messages.push(pb_tool_result(id, result));
}

fn pb_apply_patch_msg(id: &str) -> crate::ai::history::Message {
    crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "apply_patch".to_string(),
                arguments: "{\"file_path\":\"src/foo.rs\",\"patch\":\"@@\\n-old\\n+new\"}"
                    .to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn pb_write_file_msg_with_content(
    path: &str,
    id: &str,
    content: &str,
) -> crate::ai::history::Message {
    crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "write_file".to_string(),
                arguments: serde_json::json!({
                    "file_path": path,
                    "content": content,
                })
                .to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn pb_write_file_msg(path: &str, id: &str) -> crate::ai::history::Message {
    pb_write_file_msg_with_content(path, id, &format!("updated {id}\n"))
}

fn pb_execute_command_msg(command: &str, id: &str) -> crate::ai::history::Message {
    crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "execute_command".to_string(),
                arguments: serde_json::json!({ "command": command }).to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn pb_execute_command_round(
    messages: &mut Vec<crate::ai::history::Message>,
    command: &str,
    id: &str,
) {
    messages.push(pb_execute_command_msg(command, id));
    messages.push(pb_tool_result(id, &format!("output of {command}")));
}

fn pb_read_round(messages: &mut Vec<crate::ai::history::Message>, path: &str, id: &str) {
    messages.push(pb_read_msg(path, id));
    messages.push(pb_tool_result(id, &format!("body of {path}")));
}

fn pb_window_read_round(
    messages: &mut Vec<crate::ai::history::Message>,
    path: &str,
    offset: usize,
    limit: usize,
    id: &str,
) {
    messages.push(pb_task_tool_msg(
        "read_file",
        serde_json::json!({"path": path, "offset": offset, "limit": limit}),
        id,
    ));
    messages.push(pb_tool_result(id, &"line\n".repeat(limit)));
}

fn pb_task_tool_msg(
    tool_name: &str,
    args: serde_json::Value,
    id: &str,
) -> crate::ai::history::Message {
    crate::ai::history::Message {
        role: "assistant".to_string(),
        content: serde_json::Value::String(String::new()),
        tool_calls: Some(vec![crate::ai::types::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: tool_name.to_string(),
                arguments: args.to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    }
}

fn pb_tool_result(id: &str, text: &str) -> crate::ai::history::Message {
    crate::ai::history::Message {
        role: "tool".to_string(),
        content: serde_json::Value::String(text.to_string()),
        tool_calls: None,
        tool_call_id: Some(id.to_string()),
        reasoning_content: None,
    }
}

fn pb_task_round(
    messages: &mut Vec<crate::ai::history::Message>,
    tool_name: &str,
    args: serde_json::Value,
    id: &str,
    result: &str,
) {
    messages.push(pb_task_tool_msg(tool_name, args, id));
    messages.push(pb_tool_result(id, result));
}

/// Failed read fixture with no target or evidence gain. Distinct paths let
/// tests isolate progress-budget escalation from signature-loop detection.
fn pb_failed_read_round(messages: &mut Vec<crate::ai::history::Message>, path: &str, id: &str) {
    pb_failed_read_round_reasoning(messages, path, id, None);
}

/// Variant of `pb_failed_read_round` with reasoning: the failed read round
/// carries a reasoning snippet, used to verify grace extension (a changed
/// reasoning fingerprint after the soft notice buys one grace round).
fn pb_failed_read_round_reasoning(
    messages: &mut Vec<crate::ai::history::Message>,
    path: &str,
    id: &str,
    reasoning: Option<&str>,
) {
    let mut assistant = pb_read_msg(path, id);
    assistant.reasoning_content = reasoning.map(str::to_string);
    messages.push(assistant);
    messages.push(crate::ai::history::Message {
        role: "tool".to_string(),
        content: serde_json::Value::String("Error: File not found".to_string()),
        tool_calls: None,
        tool_call_id: Some(id.to_string()),
        reasoning_content: None,
    });
}

fn pb_dedup_read_round(messages: &mut Vec<crate::ai::history::Message>, path: &str, id: &str) {
    messages.push(pb_read_msg(path, id));
    messages.push(crate::ai::history::Message {
        role: "tool".to_string(),
        content: serde_json::Value::String(
            "[deduped: byte-identical `read_file` result already present verbatim earlier in this conversation; content unchanged since then.]\n- original_tool_call_id: later\n- canonical_tool_call_id: earlier\n- preview: fn main() {}".to_string(),
        ),
        tool_calls: None,
        tool_call_id: Some(id.to_string()),
        reasoning_content: None,
    });
}

fn pb_blocked_outside_workspace_round(
    messages: &mut Vec<crate::ai::history::Message>,
    command: &str,
    id: &str,
) {
    messages.push(pb_execute_command_msg(command, id));
    messages.push(crate::ai::history::Message {
        role: "tool".to_string(),
        content: serde_json::Value::String(
            "Error: execute_command failed: Command blocked: command references path ~/.config/mcp.json (resolves to /Users/bytedance/.config/mcp.json) which is outside the current workspace\nSuggestion: inspect files inside the current project instead.".to_string(),
        ),
        tool_calls: None,
        tool_call_id: Some(id.to_string()),
        reasoning_content: None,
    });
}

#[test]
fn progress_budget_no_gain_reading_triggers_soft_after_free_rounds() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let mut signals = Vec::new();
    // Failed reads of distinct targets isolate the no-progress counter from
    // repetition detectors; the free-exploration window delays the soft notice.
    for i in 1..=25 {
        supervisor.next_iteration();
        pb_failed_read_round(&mut messages, &format!("src/f{i}.rs"), &format!("tc-{i}"));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        signals[..24]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None)),
        "should stay silent through free-explore + sub-threshold rounds"
    );
    assert!(matches!(signals[24], ToolLoopSignal::LowProgressSoft));
    assert!(supervisor.progress.soft_injected);
}

#[test]
fn progress_budget_same_target_paging_is_progress_but_coarse_brake_still_fires() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();

    for i in 0..12 {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            "src/large.rs",
            i * 100,
            &format!("page-{i}"),
            &format!("lines {}..{}: unique-{i}", i * 100, i * 100 + 99),
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i == TOOL_LOOP_COARSE_WINDOW - 1 {
            // Distinct offsets keep exact signatures different, while the shared
            // file still fills the coarse window. Fresh page contents must not
            // disable this independent repetition check.
            assert!(
                matches!(signal, ToolLoopSignal::Coarse),
                "round {i}: same-file paging must still trip the coarse brake: {signal:?}"
            );
        } else {
            assert!(
                matches!(signal, ToolLoopSignal::None),
                "round {i}: {signal:?}"
            );
        }
        // New evidence always counts as progress: Progress Budget never
        // escalates to soft/ledger/hard because of efficient paging.
        assert_eq!(supervisor.progress.consecutive_no_progress, 0);
    }

    // Coarse notices once, and new evidence must not clear the signature
    // history (otherwise the window never fills and the brake fails).
    assert!(
        supervisor.coarse_loop_note_injected,
        "coarse paging brake must have fired exactly once"
    );
    assert_eq!(supervisor.progress.seen_targets.len(), 1);
    // Across the 12 paging rounds, the coarse-hit round (i=COARSE_WINDOW-1)
    // early-returns before entering assess_progress and its evidence is not
    // recorded; the other 11 rounds each record one distinct fingerprint.
    assert_eq!(supervisor.progress.seen_evidence_fingerprints.len(), 11);
}

#[test]
fn progress_budget_readonly_novel_targets_warn_once_after_breadth_threshold() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let rounds = READ_ONLY_BREADTH_CHECK_TARGETS.max(PROGRESS_FREE_EXPLORE_ROUNDS) + 2;
    let mut breadth_warnings = 0;
    for i in 1..=rounds {
        supervisor.next_iteration();
        messages.push(pb_read_msg(&format!("src/f{i}.rs"), &format!("tc-{i}")));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        match signal {
            ToolLoopSignal::ReadOnlyBreadth => {
                breadth_warnings += 1;
                assert!(i > PROGRESS_FREE_EXPLORE_ROUNDS);
                assert!(i >= READ_ONLY_BREADTH_CHECK_TARGETS);
            }
            ToolLoopSignal::None => {}
            _ => panic!("fresh read-only targets must not trigger no-progress signal"),
        }
    }
    assert_eq!(breadth_warnings, 1);
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);
}

/// Productive broad exploration is not divergence: when every round adds new
/// evidence, crossing the resource ceiling must not force a wrap-up.
#[test]
fn progress_budget_readonly_breadth_ceiling_waits_for_stalled_evidence() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    for i in 1..=(READ_ONLY_BREADTH_HARD_STOP_TARGETS + 4) {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/probe_{i}.rs"),
            0,
            &format!("tc-{i}"),
            &format!("unique content for probe {i}"),
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
            "new evidence each round is exploration, not divergence (round {i})"
        );
    }
    assert!(supervisor.progress.seen_targets.len() >= READ_ONLY_BREADTH_HARD_STOP_TARGETS);
    assert_eq!(supervisor.progress.evidence_stalled_rounds, 0);
    assert!(!supervisor.progress.read_only_breadth_hard_injected);
}

#[test]
fn progress_budget_readonly_breadth_tracks_command_payloads_not_session_ids() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = PROGRESS_FREE_EXPLORE_ROUNDS;
    supervisor
        .progress
        .seen_targets
        .extend((0..READ_ONLY_BREADTH_HARD_STOP_TARGETS).map(|n| format!("read_file:path:f{n}")));
    supervisor.progress.evidence_stalled_rounds = READ_ONLY_BREADTH_HARD_STALL_ROUNDS - 1;
    let observe = |supervisor: &mut TurnSupervisor, command: &str, output: &str| {
        let id = supervisor.next_iteration().to_string();
        let round = checkpoint_tool_round(
            &id,
            "execute_command",
            serde_json::json!({"command": command}),
            &format!(
                "[session cmd-{id}]\n[command session exited: exit code 0]\nstdout:\n{output}"
            ),
        );
        supervisor.record_tool_signatures(&round, PROGRESS_FREE_EXPLORE_ROUNDS)
    };
    for (command, first, changed) in [
        ("gh pr view", "state: open", "state: merged"),
        ("kubectl get pods", "pod-1 Pending", "pod-1 Running"),
        (
            "sqlite3 db .schema",
            "CREATE TABLE a(i)",
            "CREATE TABLE a(i,j)",
        ),
        ("customctl report", "workers=2", "workers=3"),
        ("brew list", "jq", "jq\nyq"),
        ("python probe.py", "rows=7", "rows=8"),
        ("jq -r '.groups[].id' groups.json", "group-1", "group-2"),
    ] {
        for (output, stalled) in [(first, 0), (first, 1), (changed, 0)] {
            let signal = observe(&mut supervisor, command, output);
            assert!(
                !matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
                "{command}: {output}"
            );
            assert_eq!(
                supervisor.progress.evidence_stalled_rounds, stalled,
                "{command}: {output}"
            );
            assert!(!supervisor.progress.observed_project_mutation_this_turn);
        }
    }
    for n in 1..=READ_ONLY_BREADTH_HARD_STALL_ROUNDS {
        let signal = observe(&mut supervisor, &format!("customctl group {n}"), "group-2");
        assert_eq!(supervisor.progress.evidence_stalled_rounds, n);
        assert_eq!(
            matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
            n == READ_ONLY_BREADTH_HARD_STALL_ROUNDS
        );
    }
}

/// After the breadth ceiling is reached, the hard stop fires only after
/// consecutive rounds yield no new evidence; a productive round resets the
/// stall window.
#[test]
fn progress_budget_readonly_breadth_hard_stop_requires_stalled_evidence() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    for i in 1..=READ_ONLY_BREADTH_HARD_STOP_TARGETS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/probe_{i}.rs"),
            0,
            &format!("tc-{i}"),
            &format!("unique content for probe {i}"),
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
            "breadth ceiling alone must not stop a productive round (round {i})"
        );
    }
    assert!(supervisor.progress.seen_targets.len() >= READ_ONLY_BREADTH_HARD_STOP_TARGETS);

    // A new resource whose content was already seen adds a target but no
    // evidence, so it advances the stall counter without resetting it.
    for i in 1..READ_ONLY_BREADTH_HARD_STALL_ROUNDS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/stalled_before_reset_{i}.rs"),
            0,
            &format!("stalled-before-reset-{i}"),
            "unique content for probe 1",
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(!matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard));
        assert_eq!(supervisor.progress.evidence_stalled_rounds, i);
    }
    supervisor.next_iteration();
    pb_successful_read_round(
        &mut messages,
        "src/fresh_evidence.rs",
        0,
        "fresh-evidence",
        "previously unseen evidence after breadth",
    );
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(!matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard));
    assert_eq!(supervisor.progress.evidence_stalled_rounds, 0);

    let mut hard_stop_round = None;
    for i in 1..=READ_ONLY_BREADTH_HARD_STALL_ROUNDS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/stalled_{i}.rs"),
            0,
            &format!("stalled-{i}"),
            "unique content for probe 1",
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard) {
            hard_stop_round = Some(i);
            break;
        }
    }
    assert_eq!(
        hard_stop_round,
        Some(READ_ONLY_BREADTH_HARD_STALL_ROUNDS),
        "breadth ceiling must force convergence after evidence stalls"
    );
    assert_eq!(
        supervisor.progress.evidence_stalled_rounds,
        READ_ONLY_BREADTH_HARD_STALL_ROUNDS
    );
}

/// Plan coordination rounds count as task progress but must not reset the
/// evidence-stall gate and let a broad read-only investigation bypass the
/// breadth hard stop.
#[test]
fn progress_budget_plan_coordination_does_not_bypass_breadth_stall_gate() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    for i in 1..=READ_ONLY_BREADTH_HARD_STOP_TARGETS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/probe_{i}.rs"),
            0,
            &format!("tc-{i}"),
            &format!("unique content for probe {i}"),
        );
        let _ = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }

    let mut hard_stopped_on_plan_round = false;
    for cycle in 1..=2 {
        for step in 1..=2 {
            supervisor.next_iteration();
            pb_successful_read_round(
                &mut messages,
                &format!("src/plan_stalled_{cycle}_{step}.rs"),
                0,
                &format!("plan-stalled-{cycle}-{step}"),
                "unique content for probe 1",
            );
            let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
            assert!(!matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard));
        }
        supervisor.next_iteration();
        let plan_id = format!("plan-update-{cycle}");
        messages.push(pb_task_tool_msg(
            "plan_update",
            serde_json::json!({ "updates": [] }),
            &plan_id,
        ));
        messages.push(pb_tool_result(&plan_id, "plan updated"));
        let plan_round = messages[messages.len() - 2..].to_vec();
        assert!(round_has_mutation(&plan_round));
        assert!(!round_has_project_mutation(&plan_round));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard) {
            hard_stopped_on_plan_round = true;
            break;
        }
        assert_eq!(
            supervisor.progress.evidence_stalled_rounds, 0,
            "a plan round must not reset the evidence-stall counter"
        );
    }
    assert!(
        hard_stopped_on_plan_round,
        "plan coordination cannot mask three consecutive no-evidence rounds"
    );
}

/// Delivered subagent output is task progress and ends an evidence stall even
/// without new read-only evidence or a project mutation.
#[test]
fn progress_budget_delivered_task_output_resets_breadth_evidence_stall() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    for i in 1..=READ_ONLY_BREADTH_HARD_STOP_TARGETS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/probe_{i}.rs"),
            0,
            &format!("tc-{i}"),
            &format!("unique content for probe {i}"),
        );
        let _ = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }
    for i in 1..READ_ONLY_BREADTH_HARD_STALL_ROUNDS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/task_stall_{i}.rs"),
            0,
            &format!("task-stall-{i}"),
            "unique content for probe 1",
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(!matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard));
    }
    assert_eq!(
        supervisor.progress.evidence_stalled_rounds,
        READ_ONLY_BREADTH_HARD_STALL_ROUNDS - 1
    );

    supervisor.next_iteration();
    pb_task_round(
        &mut messages,
        "task_status",
        serde_json::json!({ "task_ids": ["child-1"] }),
        "task-delivery-1",
        "[Task: child-1] SUCCESS after 0.1s\nConfirmed result.",
    );
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(!matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard));
    assert_eq!(
        supervisor.progress.evidence_stalled_rounds, 0,
        "delivered subagent output must clear the breadth evidence stall"
    );

    let mut hard_stopped = false;
    for i in 1..=READ_ONLY_BREADTH_HARD_STALL_ROUNDS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/task_stall_after_{i}.rs"),
            0,
            &format!("task-stall-after-{i}"),
            "unique content for probe 1",
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard) {
            hard_stopped = true;
            break;
        }
    }
    assert!(
        hard_stopped,
        "breadth guard must still fire after a fresh stall window"
    );
}

/// Truncation clears active context, so re-reading previously seen content
/// must count as rebuilding evidence rather than tripping the breadth stall.
#[test]
fn progress_budget_truncation_recovery_rereads_are_not_breadth_divergence() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    for i in 1..=READ_ONLY_BREADTH_HARD_STOP_TARGETS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/probe_{i}.rs"),
            0,
            &format!("tc-{i}"),
            &format!("unique content for probe {i}"),
        );
        let _ = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }
    supervisor.progress.reset_after_truncation();
    for i in 1..=(READ_ONLY_BREADTH_HARD_STALL_ROUNDS + 2) {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/probe_{i}.rs"),
            0,
            &format!("reread-{i}"),
            &format!("unique content for probe {i}"),
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
            "post-truncation re-read {i} must count as context rebuilding, not divergence"
        );
    }
    assert_eq!(supervisor.progress.evidence_stalled_rounds, 0);
}

/// Many grep patterns over one large file are repeated probes of one resource,
/// not growing resource breadth; they must not trip the breadth notices or hard
/// stop.
#[test]
fn progress_budget_same_file_search_patterns_do_not_inflate_readonly_breadth() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    for i in 1..=(READ_ONLY_BREADTH_HARD_STOP_TARGETS + 8) {
        supervisor.next_iteration();
        let command = if i % 2 == 0 {
            format!("grep -n -A 3 '^/api/{i}' src/bin/ai/serve/app.html | head -50")
        } else {
            format!("grep -n 'path/{i}/field' src/bin/ai/serve/app.html | head -50")
        };
        pb_execute_command_round(&mut messages, &command, &format!("grep-{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(
                signal,
                ToolLoopSignal::ReadOnlyBreadth | ToolLoopSignal::ReadOnlyBreadthHard
            ),
            "re-querying one file with different patterns is not resource breadth (round {i})"
        );
    }
    assert_eq!(supervisor.progress.seen_targets.len(), 1);
    assert!(
        supervisor
            .progress
            .seen_targets
            .contains("execute_command:grep:src/bin/ai/serve/app.html")
    );
    assert!(!supervisor.progress.read_only_breadth_hard_injected);
}

#[test]
fn search_resource_targets_drop_slash_patterns_and_option_values() {
    let mut messages = Vec::new();
    pb_execute_command_round(
        &mut messages,
        "rg -n -A 3 'regex_path/part' src/bin/ai/serve/app.html | head -20",
        "cmd-slash-1",
    );
    assert_eq!(
        extract_round_resource_targets(&messages),
        vec!["execute_command:rg:src/bin/ai/serve/app.html".to_string()]
    );
    assert_eq!(
        coarse_execute_command_signature("rg -n -A 3 'regex_path/part' src/bin/ai/serve/app.html"),
        "rg:src/bin/ai/serve/app.html#regex_path/part",
        "exact signatures keep the slash-containing pattern and real path"
    );
}

#[test]
fn search_resource_targets_handle_program_specific_options_and_files_mode() {
    for (command, expected_signature, expected_resource) in [
        (
            "rg --max-depth 2 'api/v1' src/lib.rs",
            "rg:src/lib.rs#api/v1",
            "execute_command:rg:src/lib.rs",
        ),
        (
            "rg --color never 'api/v1' src/lib.rs",
            "rg:src/lib.rs#api/v1",
            "execute_command:rg:src/lib.rs",
        ),
        (
            "rg -r X 'api/v1' src/lib.rs",
            "rg:src/lib.rs#api/v1",
            "execute_command:rg:src/lib.rs",
        ),
        (
            "rg --hidden 'api/v1' src/lib.rs",
            "rg:src/lib.rs#api/v1",
            "execute_command:rg:src/lib.rs",
        ),
        (
            "grep -r 'api/v1' src/lib.rs",
            "grep:src/lib.rs#api/v1",
            "execute_command:grep:src/lib.rs",
        ),
        (
            "rg --files src/bin src/lib.rs",
            "rg:src/bin,src/lib.rs",
            "execute_command:rg:src/bin,src/lib.rs",
        ),
    ] {
        let mut messages = Vec::new();
        pb_execute_command_round(&mut messages, command, "cmd-resource-options");
        assert_eq!(
            coarse_execute_command_signature(command),
            expected_signature,
            "exact signature: {command}"
        );
        assert_eq!(
            extract_round_resource_targets(&messages),
            vec![expected_resource.to_string()],
            "resource targets: {command}"
        );
    }
}

#[test]
fn resource_targets_split_compound_commands_into_distinct_resources() {
    let mut messages = Vec::new();
    pb_execute_command_round(
        &mut messages,
        "grep -n 'alpha' src/bin/ai/serve/app.html; echo ---; sed -n '1,40p' src/bin/ai/serve/app.html",
        "cmd-compound-1",
    );
    let targets = extract_round_resource_targets(&messages);
    assert!(targets.contains(&"execute_command:grep:src/bin/ai/serve/app.html".to_string()));
    assert!(targets.contains(&"execute_command:sed:src/bin/ai/serve/app.html".to_string()));
    assert!(
        !targets.iter().any(|target| target.contains("alpha")),
        "search patterns must not appear in resource targets: {targets:?}"
    );
}

#[test]
fn resource_targets_drop_query_values_but_keep_resource_identity() {
    let mut search_messages = Vec::new();
    pb_task_round(
        &mut search_messages,
        "session_search",
        serde_json::json!({ "query": "history rendering", "max_results": 5 }),
        "search-1",
        "result",
    );
    assert_eq!(
        extract_round_targets(&search_messages),
        vec!["session_search:query:history rendering".to_string()],
        "exact probe targets keep query identity for loop detection"
    );
    assert!(
        extract_round_resource_targets(&search_messages).is_empty(),
        "query values describe a probe, not resource breadth"
    );

    let mut browser_messages = Vec::new();
    pb_task_round(
        &mut browser_messages,
        "mcp_browser_navigate",
        serde_json::json!({ "url": "https://example.com/page" }),
        "nav-1",
        "ok",
    );
    assert_eq!(
        extract_round_resource_targets(&browser_messages),
        vec!["mcp_browser_navigate:url:https://example.com/page".to_string()]
    );
}

/// The breadth hard stop stands down after project-mutation progress;
/// plan/task lifecycle actions alone do not disable it.
#[test]
fn progress_budget_breadth_hard_stop_never_fires_after_mutation() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    // Perform one successful project mutation in round 1 to set
    // observed_project_mutation_this_turn.
    supervisor.next_iteration();
    messages.push(pb_apply_patch_msg("patch-1"));
    messages.push(pb_tool_result(
        "patch-1",
        "Successfully patched src/lib.rs; +3 -1 (2 lines)",
    ));
    let _ = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(supervisor.progress.observed_project_mutation_this_turn);

    // Subsequent read-only exploration far exceeds the hard-stop threshold yet
    // must never trigger ReadOnlyBreadthHard.
    for i in 1..=(READ_ONLY_BREADTH_HARD_STOP_TARGETS + 8) {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/after_mut_{i}.rs"),
            0,
            &format!("rc-{i}"),
            &format!("post-mutation probe {i}"),
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
            "breadth hard-stop must never fire once a mutation happened this turn (round {i})"
        );
    }
    for i in 1..=READ_ONLY_BREADTH_HARD_STALL_ROUNDS {
        supervisor.next_iteration();
        pb_successful_read_round(
            &mut messages,
            &format!("src/after_mut_stalled_{i}.rs"),
            0,
            &format!("rms-{i}"),
            "post-mutation probe 1",
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(signal, ToolLoopSignal::ReadOnlyBreadthHard),
            "project mutation must block the breadth hard-stop even after evidence stalls (round {i})"
        );
    }
    assert!(!supervisor.progress.read_only_breadth_hard_injected);
}

#[test]
fn progress_budget_does_not_inject_readonly_breadth_after_mutation() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();

    // First accumulate to one step below the breadth threshold, simulating a
    // state where much evidence has been read but ReadOnlyBreadth has not yet
    // fired.
    for i in 1..READ_ONLY_BREADTH_CHECK_TARGETS {
        supervisor.next_iteration();
        messages.push(pb_read_msg(&format!("src/f{i}.rs"), &format!("tc-{i}")));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            matches!(signal, ToolLoopSignal::None),
            "pre-threshold read-only exploration should stay silent: {signal:?}"
        );
    }

    supervisor.next_iteration();
    messages.push(pb_apply_patch_msg("patch-after-breadth"));
    messages.push(pb_tool_result(
        "patch-after-breadth",
        "Patch applied successfully.",
    ));
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);

    assert!(
        matches!(signal, ToolLoopSignal::None),
        "mutation progress must not inject read-only breadth convergence prompt: {signal:?}"
    );
    assert!(!supervisor.progress.read_only_breadth_injected);
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);
}

#[test]
fn progress_budget_ignores_failed_readonly_targets() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();
    let mut last = ToolLoopSignal::None;

    for i in 0..5 {
        pb_failed_read_round(
            &mut messages,
            &format!("src/missing-{i}.rs"),
            &format!("failed-{i}"),
        );
        last = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }

    assert!(matches!(last, ToolLoopSignal::LowProgressSoft));
    assert!(supervisor.progress.seen_targets.is_empty());
}

#[test]
fn progress_budget_ignores_dedup_only_read_targets() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();
    let mut last = ToolLoopSignal::None;

    for i in 0..5 {
        pb_dedup_read_round(
            &mut messages,
            &format!("src/repeated-{i}.rs"),
            &format!("dedup-{i}"),
        );
        last = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }

    assert!(matches!(last, ToolLoopSignal::LowProgressSoft));
    assert!(
        supervisor.progress.seen_targets.is_empty(),
        "dedup-only stubs should not count as fresh evidence targets"
    );
}

#[test]
fn blocked_outside_workspace_command_normalizes_to_stable_target() {
    let mut messages = Vec::new();
    pb_blocked_outside_workspace_round(&mut messages, "cat ~/.config/mcp.json", "blocked-1");

    assert_eq!(
        extract_round_targets(&messages),
        vec![
            "execute_command:blocked-outside-workspace:/Users/bytedance/.config/mcp.json"
                .to_string()
        ]
    );
}

#[test]
fn browser_navigation_and_read_count_as_progress_targets() {
    // Browser targets use URL/selector arguments, so target tracking must cover
    // these alongside filesystem paths and search queries.
    let mut messages = Vec::new();
    pb_task_round(
        &mut messages,
        "mcp_browser_navigate",
        serde_json::json!({ "url": "https://example.com/page" }),
        "nav-1",
        "ok",
    );
    assert_eq!(
        extract_round_targets(&messages),
        vec!["mcp_browser_navigate:url:https://example.com/page".to_string()]
    );

    let mut read_messages = Vec::new();
    pb_task_round(
        &mut read_messages,
        "mcp_browser_get_text",
        serde_json::json!({ "selector": "#main" }),
        "read-1",
        "hello",
    );
    assert_eq!(
        extract_round_targets(&read_messages),
        vec!["mcp_browser_get_text:selector:#main".to_string()]
    );
}

#[test]
fn target_repeat_catches_repeated_blocked_outside_workspace_commands() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let commands = [
        "cat ~/.config/mcp.json",
        "grep api ~/.config/mcp.json",
        "head -20 ~/.config/mcp.json",
        "tail -20 ~/.config/mcp.json",
        "wc -l ~/.config/mcp.json",
    ];
    let mut signals = Vec::new();
    for (i, command) in commands.iter().enumerate() {
        pb_blocked_outside_workspace_round(&mut messages, command, &format!("blocked-{i}"));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }

    assert!(
        signals[..TOOL_LOOP_COARSE_WINDOW - 1]
            .iter()
            .all(|signal| matches!(signal, ToolLoopSignal::None)),
        "blocked command variants should not trigger earlier exact/coarse loops: {signals:?}"
    );
    assert!(matches!(
        signals[TOOL_LOOP_COARSE_WINDOW - 1],
        ToolLoopSignal::TargetRepeat
    ));
    assert!(supervisor.target_repeat_note_injected);
}

/// Repeated evidence gathering on the same target across mixed tool rounds:
/// every round reads the same file A, interleaved with a tree that differs
/// every round, so whole-round exact/coarse signatures never match and
/// detect_tool_loop is bypassed; the target-intersection check should catch
/// "A present every round" and emit one TargetRepeat.
#[test]
fn turn_supervisor_emits_target_repeat_for_mixed_tool_rounds_on_same_file() {
    fn mixed_round(i: usize) -> crate::ai::history::Message {
        crate::ai::history::Message {
            role: "assistant".to_string(),
            content: serde_json::Value::String(String::new()),
            tool_calls: Some(vec![
                // Constant every round: re-read the same file A.
                crate::ai::types::ToolCall {
                    id: format!("read-A-{i}"),
                    tool_type: "function".to_string(),
                    function: crate::ai::types::FunctionCall {
                        name: "read_file".to_string(),
                        arguments: "{\"path\":\"src/bin/ai/mod.rs\",\"offset\":100}".to_string(),
                    },
                },
                // A different filler directory read each round: keeps
                // whole-round signatures unequal, escaping whole-round equality
                // checks.
                crate::ai::types::ToolCall {
                    id: format!("search-{i}"),
                    tool_type: "function".to_string(),
                    function: crate::ai::types::FunctionCall {
                        name: "tree".to_string(),
                        arguments: format!("{{\"path\":\"src/probe_{i}\"}}"),
                    },
                },
            ]),
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let mut signals = Vec::new();
    for i in 0..TOOL_LOOP_COARSE_WINDOW {
        messages.push(mixed_round(i));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }

    // Whole-round signatures differ every round: exact / coarse whole-round
    // equality never hits.
    assert!(
        signals[..TOOL_LOOP_COARSE_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None)),
        "whole-round signatures differ every round; nothing should fire early: {signals:?}"
    );
    // When the coarse window fills, the target intersection (file A) hits and
    // emits one TargetRepeat.
    assert!(
        matches!(
            signals[TOOL_LOOP_COARSE_WINDOW - 1],
            ToolLoopSignal::TargetRepeat
        ),
        "same-file across mixed rounds must trigger TargetRepeat: {signals:?}"
    );
    assert!(supervisor.target_repeat_note_injected);
}

/// Counter-case guard: every round reads a different file (no common target),
/// the target intersection is empty, and TargetRepeat must not be reported.
#[test]
fn target_repeat_ignores_distinct_targets_each_round() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let mut signals = Vec::new();
    for i in 0..TOOL_LOOP_COARSE_WINDOW {
        messages.push(pb_read_msg(&format!("src/f{i}.rs"), &format!("tc-{i}")));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        signals
            .iter()
            .all(|s| !matches!(s, ToolLoopSignal::TargetRepeat)),
        "distinct targets each round must not trigger TargetRepeat: {signals:?}"
    );
    assert!(!supervisor.target_repeat_note_injected);
}

#[test]
fn target_repeat_does_not_fire_on_write_file_progress() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let target = "main-test/zi_ping.txt";

    for i in 0..TOOL_LOOP_COARSE_WINDOW {
        let id = format!("write-{i}");
        messages.push(pb_write_file_msg(target, &id));
        messages.push(pb_tool_result(&id, "Successfully wrote file."));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            matches!(signal, ToolLoopSignal::None),
            "successful write_file progress must not trigger TargetRepeat: {signal:?}"
        );
    }

    assert!(!supervisor.target_repeat_note_injected);
    assert!(supervisor.tool_target_history.iter().all(Vec::is_empty));
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);
}

#[test]
fn target_rescan_catches_pagination_loop_with_mixed_rounds() {
    // Mixed page widths and interleaved archive reads exercise per-target
    // from-top rescan tracking alongside coarse-cycle detection.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let file = "src/all_desc.txt";

    // 1st from-top read (tail -c +1) plus subsequent paging.
    pb_execute_command_round(
        &mut messages,
        &format!("tail -c +1 {file} | head -c 2400"),
        "t0",
    );
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    for i in 1..3 {
        let offset = i * 2400 + 1;
        pb_execute_command_round(
            &mut messages,
            &format!("tail -c +{offset} {file} | head -c 2400"),
            &format!("t0p{i}"),
        );
        assert_eq!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
    }
    // Interleave new archive-path reads that differ every round (the key to
    // escaping the previous three detectors).
    pb_read_round(&mut messages, &format!("{file}.archive-1"), "a1");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    // 2nd from-top read: page width switched to 1400 bytes → soft notice (soft
    // threshold=2).
    pb_execute_command_round(
        &mut messages,
        &format!("tail -c +1 {file} | head -c 1400"),
        "t1",
    );
    assert!(
        matches!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::TargetRescan(..)
        ),
        "round t1 应软提示：第 2 次从头读"
    );
    pb_execute_command_round(
        &mut messages,
        &format!("tail -c +1401 {file} | head -c 1400"),
        "t1p1",
    );
    // Removing window literals exposes the three-round pattern
    // [tail, tail, archive] even while paging offsets vary.
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(
        matches!(signal, ToolLoopSignal::Coarse),
        "paging+archive mixed window should now hit Coarse, got {signal:?}"
    );
    pb_read_round(&mut messages, &format!("{file}.archive-2"), "a2");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    // 3rd from-top read (read_file offset omitted) → no new signal (the soft
    // notice was already injected in this episode).
    pb_read_round(&mut messages, file, "r3");
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert_eq!(
        signal,
        ToolLoopSignal::None,
        "3rd from-top read: soft already injected this episode (fires once), got {signal:?}"
    );
    // 4th from-top read (offset=0) → hard stop.
    pb_successful_read_round(&mut messages, file, 0, "r4", "content page");
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(
        matches!(signal, ToolLoopSignal::TargetRescanHard(..)),
        "expected TargetRescanHard at 4th from-top read, got {signal:?}"
    );
}

#[test]
fn target_rescan_resets_on_write_file_edit() {
    // Re-reading from the top after editing is legitimate verification:
    // write_file modifying the target resets the rescan counter to zero, and a
    // read→edit→read cycle must not trigger any rescan signal.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let target = "src/config.toml";
    for i in 0..3 {
        pb_read_round(&mut messages, target, &format!("r{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert_eq!(signal, ToolLoopSignal::None, "round r{i} must not signal");
        let id = format!("w{i}");
        messages.push(pb_write_file_msg(target, &id));
        messages.push(pb_tool_result(&id, "Successfully wrote file."));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert_eq!(signal, ToolLoopSignal::None, "round w{i} must not signal");
    }
    assert!(
        !supervisor.progress.from_top_reads.contains_key(target),
        "write_file must reset the from-top counter"
    );
}

#[test]
fn target_rescan_ignores_monotonic_pagination() {
    // Monotonically forward paging (offsets increase, never revisits) is not a
    // rescan: only 1 from-top read counted.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let file = "src/big-file.rs";
    for i in 0..8 {
        let offset = i * 100;
        pb_successful_read_round(
            &mut messages,
            file,
            offset,
            &format!("p{i}"),
            &format!("page-{i}"),
        );
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(
                signal,
                ToolLoopSignal::TargetRescan(..) | ToolLoopSignal::TargetRescanHard(..)
            ),
            "monotonic pagination must not trigger rescan at round {i}: {signal:?}"
        );
    }
}

#[test]
fn redundant_window_reread_soft_prompt_and_hard_stop() {
    // Covered sub-windows return the same line bytes. Fresh files between reads
    // keep signature and target windows from aligning, isolating redundant-read
    // escalation.
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();
    let file = "src/redundant.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "w0");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    let mut soft_seen = false;
    let mut hard_seen = false;
    for i in 1..=6 {
        // Each redundant window is fully inside the first read's [100, 150).
        let offset = 100 + i;
        let limit = 50 - i;
        pb_window_read_round(&mut messages, file, offset, limit, &format!("r{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        match signal {
            ToolLoopSignal::RedundantRead(target, reads) => {
                assert_eq!(target, file);
                assert_eq!(reads, REDUNDANT_READ_SOFT_THRESHOLD);
                soft_seen = true;
            }
            ToolLoopSignal::RedundantReadHard(target, reads) => {
                assert_eq!(target, file);
                assert_eq!(reads, REDUNDANT_READ_HARD_THRESHOLD);
                hard_seen = true;
            }
            ToolLoopSignal::None => {}
            other => panic!("round r{i} hit an unrelated detector: {other:?}"),
        }
        // A fresh file between redundant reads keeps whole-round windows from aligning.
        pb_window_read_round(
            &mut messages,
            &format!("src/other-{i}.rs"),
            1,
            5,
            &format!("n{i}"),
        );
        let gap = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert_eq!(gap, ToolLoopSignal::None, "gap round {i}: {gap:?}");
    }
    assert!(soft_seen, "3rd redundant read must inject the soft notice");
    assert!(hard_seen, "6th redundant read must hard-stop");
}

#[test]
fn monotonic_windows_are_not_redundant_reads() {
    // Forward paging advances the window; every read returns new lines and must stay free.
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();
    let file = "src/big-paged.rs";
    for i in 0..8 {
        let offset = 1 + i * 100;
        pb_window_read_round(&mut messages, file, offset, 100, &format!("m{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(
            !matches!(
                signal,
                ToolLoopSignal::RedundantRead(..) | ToolLoopSignal::RedundantReadHard(..)
            ),
            "paging round {i} must not be judged a redundant re-read: {signal:?}"
        );
    }
    assert!(supervisor.progress.redundant_read_counts.is_empty());
}

#[test]
fn redundant_read_counts_reset_on_edit() {
    // After an edit the file may genuinely differ, so coverage and counts must restart.
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();
    let file = "src/edited.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "e0");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    pb_window_read_round(&mut messages, file, 110, 20, "e1");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(
        supervisor.progress.redundant_read_counts.get(file),
        Some(&(1, 30))
    );
    messages.push(pb_write_file_msg(file, "edit"));
    messages.push(pb_tool_result("edit", "Successfully wrote file."));
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert!(
        supervisor.progress.redundant_read_counts.is_empty(),
        "an edit must clear redundant-read counts"
    );
    assert!(!supervisor.progress.read_coverage.contains_key(file));
    // The first read after the edit re-establishes coverage instead of counting as redundant.
    pb_window_read_round(&mut messages, file, 101, 49, "e2");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert!(supervisor.progress.redundant_read_counts.is_empty());
}

#[test]
fn redundant_read_counts_reset_on_truncation_retry() {
    // A truncation retry may rebuild the request projection, so reset coverage
    // and counts before treating repeated reads as redundant.
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();
    let file = "src/truncated.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "t0");
    supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    pb_window_read_round(&mut messages, file, 110, 20, "t1");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(
        supervisor.progress.redundant_read_counts.get(file),
        Some(&(1, 30))
    );
    supervisor.progress.reset_after_truncation();
    assert!(supervisor.progress.redundant_read_counts.is_empty());
    assert!(!supervisor.progress.read_coverage.contains_key(file));
    // The first post-truncation re-read re-establishes coverage instead of counting.
    pb_window_read_round(&mut messages, file, 110, 20, "t2");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert!(supervisor.progress.redundant_read_counts.is_empty());
}

#[test]
fn redundant_reads_cleared_by_pathless_apply_patch() {
    // `apply_patch` accepts patch text without a `file_path` argument; detection must be by tool
    // name, otherwise the edit leaves coverage describing pre-edit bytes and the first verifying
    // re-read is misjudged as redundant.
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();
    let file = "src/patched.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "p0");
    supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    pb_window_read_round(&mut messages, file, 110, 20, "p1");
    supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert_eq!(
        supervisor.progress.redundant_read_counts.get(file),
        Some(&(1, 30))
    );
    messages.push(pb_task_tool_msg(
        "apply_patch",
        serde_json::json!({"patch": "*** Begin Patch\n*** Update File: src/patched.rs\n*** End Patch"}),
        "edit",
    ));
    messages.push(pb_tool_result("edit", "Applied patch."));
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert!(
        supervisor.progress.redundant_read_counts.is_empty(),
        "a pathless apply_patch must clear redundant-read counts"
    );
    pb_window_read_round(&mut messages, file, 110, 20, "p2");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert!(supervisor.progress.redundant_read_counts.is_empty());
}

#[test]
fn redundant_read_window_expires_stale_counts() {
    let mut ledger = ProgressLedger::default();
    let mut messages = Vec::new();
    let file = "src/windowed-redundant.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "initial");
    assert_eq!(
        ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    for (iteration, id) in [(31, "reread-1"), (32, "reread-2")] {
        pb_window_read_round(&mut messages, file, 110, 20, id);
        assert_eq!(
            ledger.observe_round_reads(&messages, iteration, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
    }
    assert_eq!(ledger.redundant_read_counts.get(file), Some(&(2, 32)));
    let coverage_before = ledger.read_coverage.get(file).cloned().unwrap();

    let expired_iteration = 32 + REDUNDANT_READ_WINDOW_ROUNDS + 1;
    pb_window_read_round(&mut messages, file, 110, 20, "expired-reread");
    assert_eq!(
        ledger.observe_round_reads(&messages, expired_iteration, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(
        ledger.redundant_read_counts.get(file),
        Some(&(1, expired_iteration))
    );
    assert_eq!(ledger.read_coverage.get(file), Some(&coverage_before));
}

#[test]
fn redundant_read_window_decay_rearms_soft_notice() {
    let mut ledger = ProgressLedger::default();
    let mut messages = Vec::new();
    let file = "src/redundant-episode.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "initial");
    assert_eq!(
        ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    for reads in 1..=REDUNDANT_READ_SOFT_THRESHOLD {
        pb_window_read_round(&mut messages, file, 110, 20, &format!("episode-1-{reads}"));
        let signal = ledger.observe_round_reads(
            &messages,
            30 + reads as usize,
            PROGRESS_FREE_EXPLORE_ROUNDS,
        );
        if reads == REDUNDANT_READ_SOFT_THRESHOLD {
            assert_eq!(signal, ToolLoopSignal::RedundantRead(file.into(), reads));
        } else {
            assert_eq!(signal, ToolLoopSignal::None);
        }
    }
    assert!(ledger.redundant_read_note_targets.contains(file));

    let expired_iteration = 33 + REDUNDANT_READ_WINDOW_ROUNDS + 1;
    pb_window_read_round(&mut messages, file, 110, 20, "episode-2-first");
    assert_eq!(
        ledger.observe_round_reads(&messages, expired_iteration, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
        "the first read in a fresh episode must not inherit the old hard-stop ladder"
    );
    assert_eq!(
        ledger.redundant_read_counts.get(file),
        Some(&(1, expired_iteration))
    );
    assert!(!ledger.redundant_read_note_targets.contains(file));

    for reads in 2..=REDUNDANT_READ_SOFT_THRESHOLD {
        pb_window_read_round(&mut messages, file, 110, 20, &format!("episode-2-{reads}"));
        let signal = ledger.observe_round_reads(
            &messages,
            expired_iteration + reads as usize,
            PROGRESS_FREE_EXPLORE_ROUNDS,
        );
        if reads == REDUNDANT_READ_SOFT_THRESHOLD {
            assert_eq!(
                signal,
                ToolLoopSignal::RedundantRead(file.into(), reads),
                "the fresh episode must emit its own soft notice"
            );
        } else {
            assert_eq!(signal, ToolLoopSignal::None);
        }
    }
}

#[test]
fn redundant_read_counts_within_window_ignore_unrelated_progress() {
    let mut ledger = ProgressLedger::default();
    let mut messages = Vec::new();
    let file = "src/progress-independent.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "initial");
    assert_eq!(
        ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    pb_window_read_round(&mut messages, file, 110, 20, "redundant-1");
    assert_eq!(
        ledger.observe_round_reads(&messages, 31, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(ledger.redundant_read_counts.get(file), Some(&(1, 31)));

    pb_window_read_round(&mut messages, "src/new-target.rs", 1, 5, "new-target");
    assert_eq!(
        ledger.observe_round_reads(&messages, 32, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(ledger.redundant_read_counts.get(file), Some(&(1, 31)));

    // A fresh, non-overlapping window adds evidence without invalidating the old coverage or count.
    pb_window_read_round(&mut messages, file, 200, 5, "new-evidence");
    assert_eq!(
        ledger.observe_round_reads(&messages, 33, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(ledger.redundant_read_counts.get(file), Some(&(1, 31)));

    pb_window_read_round(&mut messages, file, 120, 10, "redundant-2");
    assert_eq!(
        ledger.observe_round_reads(&messages, 34, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(ledger.redundant_read_counts.get(file), Some(&(2, 34)));
}

#[test]
fn redundant_read_bills_each_target_once_per_round() {
    let mut ledger = ProgressLedger::default();
    let mut messages = Vec::new();
    let file = "src/batched-redundant.rs";
    pb_window_read_round(&mut messages, file, 100, 50, "initial");
    assert_eq!(
        ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    for (iteration, id) in [(31, "before-batch-1"), (32, "before-batch-2")] {
        pb_window_read_round(&mut messages, file, 110, 20, id);
        assert_eq!(
            ledger.observe_round_reads(&messages, iteration, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
    }
    assert_eq!(ledger.redundant_read_counts.get(file), Some(&(2, 32)));

    let windows = [(101, 40), (105, 30), (110, 20), (120, 10)];
    let mut round = pb_task_tool_msg(
        "read_file",
        serde_json::json!({"path": file, "offset": windows[0].0, "limit": windows[0].1}),
        "batch-0",
    );
    for (index, (offset, limit)) in windows.iter().enumerate().skip(1) {
        let extra = pb_task_tool_msg(
            "read_file",
            serde_json::json!({"path": file, "offset": offset, "limit": limit}),
            &format!("batch-{index}"),
        );
        round
            .tool_calls
            .as_mut()
            .unwrap()
            .extend(extra.tool_calls.unwrap());
    }
    messages.push(round);
    for (index, (_, limit)) in windows.iter().enumerate() {
        messages.push(pb_tool_result(
            &format!("batch-{index}"),
            &"line\n".repeat(*limit),
        ));
    }
    let round_messages = current_tool_round_messages(&messages);
    assert_eq!(round_messages.len(), windows.len() + 1);
    assert_eq!(
        round_messages[0].tool_calls.as_ref().unwrap().len(),
        windows.len()
    );

    // Without per-round billing, four windows would advance count 2 -> 6 and hard-stop. Only the
    // first window may bill, so this round emits the soft notice and stops at count 3.
    assert_eq!(
        ledger.observe_round_reads(&round_messages, 33, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::RedundantRead(file.into(), REDUNDANT_READ_SOFT_THRESHOLD)
    );
    assert_eq!(ledger.redundant_read_counts.get(file), Some(&(3, 33)));
}

struct ReadCoverageFixture(PathBuf);

impl ReadCoverageFixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("read-coverage-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("window.rs"), Self::content(0)).unwrap();
        Self(dir)
    }

    fn content(version: usize) -> String {
        (1..=120)
            .map(|line| format!("version-{version} line-{line}\n"))
            .collect()
    }
}

impl Drop for ReadCoverageFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Signal tests close the process's standard input (`handle_sigint` in test builds
/// does not exit), and a later fork+exec spawn then hands a piped-input child a
/// closed stdin. Reopen a closed fd 0 on `/dev/null` so children inherit a valid
/// descriptor. Callers hold `ENV_LOCK`, so no signal test can close it again.
fn reopen_closed_stdin() {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `fcntl` only queries fd 0, and `dup2` runs only when that descriptor
    // is closed, so no open descriptor is ever replaced.
    unsafe {
        if libc::fcntl(libc::STDIN_FILENO, libc::F_GETFD) != -1 {
            return;
        }
        if let Ok(null) = std::fs::File::open("/dev/null") {
            let _ = libc::dup2(null.as_raw_fd(), libc::STDIN_FILENO);
        }
    }
}

fn pb_driver_cached_window_read_round(
    messages: &mut Vec<crate::ai::history::Message>,
    path: &std::path::Path,
    numbered: bool,
    id: &str,
) -> (String, bool) {
    let args = serde_json::json!({
        // Raw windows reach EOF so no ambiguous paging suffix masks complete-line coverage.
        "file_path": path, "offset": 100, "limit": if numbered { 5 } else { 21 },
        "use_line_numbers": numbered,
    });
    let mut call = pb_task_tool_msg("read_file", args, id);
    let mcp = crate::ai::mcp::McpClient::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let result = crate::ai::driver::tools::execute_tool_calls(
        "read-coverage-cache",
        &mcp,
        &shared_mcp,
        call.tool_calls.as_ref().unwrap(),
        None,
        None,
    )
    .unwrap();
    assert!(!result.had_error, "{:?}", result.tool_results);
    assert_eq!(result.tool_results.len(), 1);
    let text = result.tool_results[0].content.clone();
    call.tool_calls = Some(result.executed_tool_calls);
    messages.push(call);
    messages.push(pb_tool_result(id, &text));
    (text, result.cached_hits[0])
}

fn with_driver_read_cache_fixture(check: impl FnOnce(&ReadCoverageFixture)) {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let fixture = ReadCoverageFixture::new();
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.0.clone(), || {
        crate::ai::driver::runtime_ctx::SUBAGENT_MEMORY_PATH.sync_scope(
            fixture.0.join("memory.jsonl"),
            || {
                crate::ai::driver::runtime_ctx::SUPPRESS_TERMINAL_OUTPUT
                    .sync_scope(true, || check(&fixture));
            },
        );
    });
}

fn assert_driver_cache_changed_content_resets_redundant_reads(restore_mtime: bool) {
    with_driver_read_cache_fixture(|fixture| {
        // Exercise both raw and numbered output through the actual driver dispatch/cache boundary.
        for numbered in [false, true] {
            let path = fixture
                .0
                .join(if numbered { "numbered.rs" } else { "raw.rs" });
            std::fs::write(&path, ReadCoverageFixture::content(0)).unwrap();
            let original_mtime =
                std::time::UNIX_EPOCH + std::time::Duration::new(1_700_000_000, 123_000_000);
            let file = std::fs::File::options().write(true).open(&path).unwrap();
            file.set_times(std::fs::FileTimes::new().set_modified(original_mtime))
                .unwrap();
            let original_meta = std::fs::metadata(&path).unwrap();
            let target = path.to_string_lossy().into_owned();
            let mut supervisor = TurnSupervisor::default();
            supervisor.iteration = 30;
            let mut messages = Vec::new();
            let (_, cached) =
                pb_driver_cached_window_read_round(&mut messages, &path, numbered, "initial");
            assert!(!cached);
            assert_eq!(
                supervisor.progress.observe_round_reads(
                    &messages,
                    supervisor.iteration,
                    PROGRESS_FREE_EXPLORE_ROUNDS
                ),
                ToolLoopSignal::None
            );
            for reread in 1..=REDUNDANT_READ_SOFT_THRESHOLD {
                let (_, cached) = pb_driver_cached_window_read_round(
                    &mut messages,
                    &path,
                    numbered,
                    &format!("cached-{reread}"),
                );
                assert!(cached, "unchanged source must retain driver cache reuse");
                let signal = supervisor.progress.observe_round_reads(
                    &messages,
                    supervisor.iteration,
                    PROGRESS_FREE_EXPLORE_ROUNDS,
                );
                if reread == REDUNDANT_READ_SOFT_THRESHOLD {
                    assert_eq!(
                        signal,
                        ToolLoopSignal::RedundantRead(target.clone(), reread)
                    );
                } else {
                    assert_eq!(signal, ToolLoopSignal::None);
                }
            }
            assert_eq!(
                supervisor.progress.redundant_read_counts.get(&target),
                Some(&(3, 30))
            );
            for version in 1..=8 {
                std::fs::write(&path, ReadCoverageFixture::content(version)).unwrap();
                let mtime = if restore_mtime {
                    original_meta.modified().unwrap()
                } else {
                    original_mtime + std::time::Duration::from_nanos(version as u64 * 100)
                };
                file.set_times(std::fs::FileTimes::new().set_modified(mtime))
                    .unwrap();
                let current_meta = std::fs::metadata(&path).unwrap();
                assert_eq!(current_meta.len(), original_meta.len());
                assert_eq!(
                    current_meta
                        .modified()
                        .unwrap()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_millis(),
                    original_meta
                        .modified()
                        .unwrap()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_millis(),
                    "the metadata cache key must collide"
                );
                if restore_mtime {
                    assert_eq!(
                        current_meta.modified().unwrap(),
                        original_meta.modified().unwrap()
                    );
                }
                let (text, cached) = pb_driver_cached_window_read_round(
                    &mut messages,
                    &path,
                    numbered,
                    &format!("version-{version}"),
                );
                assert!(
                    text.contains(&format!("version-{version} line-100")),
                    "{text}"
                );
                assert!(!cached, "changed content must invalidate the driver cache");
                let signal = supervisor.progress.observe_round_reads(
                    &messages,
                    supervisor.iteration,
                    PROGRESS_FREE_EXPLORE_ROUNDS,
                );
                assert!(!matches!(signal, ToolLoopSignal::RedundantReadHard(..)));
                assert!(!matches!(
                    signal.intervention(),
                    Some((_, SignalKind::HardStop))
                ));
                assert_eq!(signal, ToolLoopSignal::None);
                assert!(
                    !supervisor
                        .progress
                        .redundant_read_counts
                        .contains_key(&target)
                );
                assert!(
                    !supervisor
                        .progress
                        .redundant_read_note_targets
                        .contains(&target)
                );
                supervisor.next_iteration();
            }
        }
    });
}

#[test]
fn redundant_reads_driver_cache_refreshes_same_millisecond_updates() {
    assert_driver_cache_changed_content_resets_redundant_reads(false);
}

#[test]
fn redundant_reads_driver_cache_refreshes_restored_mtime_updates() {
    assert_driver_cache_changed_content_resets_redundant_reads(true);
}

#[test]
fn redundant_reads_driver_cache_unchanged_content_hard_stops_at_six() {
    with_driver_read_cache_fixture(|fixture| {
        let path = fixture.0.join("window.rs");
        let target = path.to_string_lossy().into_owned();
        let mut supervisor = TurnSupervisor::default();
        supervisor.iteration = 30;
        let mut messages = Vec::new();
        for reread in 0..=REDUNDANT_READ_HARD_THRESHOLD {
            let (text, cached) = pb_driver_cached_window_read_round(
                &mut messages,
                &path,
                true,
                &format!("reread-{reread}"),
            );
            assert!(text.contains("version-0 line-100"));
            assert_eq!(cached, reread > 0);
            let signal = supervisor.progress.observe_round_reads(
                &messages,
                supervisor.iteration,
                PROGRESS_FREE_EXPLORE_ROUNDS,
            );
            if reread == REDUNDANT_READ_HARD_THRESHOLD {
                assert_eq!(signal, ToolLoopSignal::RedundantReadHard(target.clone(), 6));
                assert!(matches!(
                    signal.intervention(),
                    Some((_, SignalKind::HardStop))
                ));
            }
        }
    });
}

fn pb_executed_window_read_round(
    messages: &mut Vec<crate::ai::history::Message>,
    offset: usize,
    limit: usize,
    id: &str,
) -> String {
    let args = serde_json::json!({"path": "window.rs", "offset": offset, "limit": limit});
    // Execute the service on every call, including identical arguments: a replayed result
    // would not exercise the changed-content regression.
    let text = crate::ai::tools::service::file::execute_read_file(&args).unwrap();
    assert_eq!(
        classify_tool_result_progress(&text),
        ToolResultProgressStatus::Success
    );
    messages.push(pb_task_tool_msg("read_file", args, id));
    messages.push(pb_tool_result(id, &text));
    text
}

fn pb_seed_redundant_middle_reads(
    supervisor: &mut TurnSupervisor,
    messages: &mut Vec<crate::ai::history::Message>,
) {
    supervisor.iteration = 30;
    pb_executed_window_read_round(messages, 90, 20, "initial-window");
    assert_eq!(
        supervisor.record_tool_signatures(messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    for i in 1..=REDUNDANT_READ_SOFT_THRESHOLD {
        pb_executed_window_read_round(messages, 100, 5, &format!("unchanged-{i}"));
        let signal = supervisor.record_tool_signatures(messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if i == REDUNDANT_READ_SOFT_THRESHOLD {
            assert_eq!(signal, ToolLoopSignal::RedundantRead("window.rs".into(), i));
        } else {
            assert_eq!(signal, ToolLoopSignal::None);
        }
        // Keep unrelated signature detectors quiet without clearing this target's count.
        pb_window_read_round(
            messages,
            &format!("src/gap-{i}.rs"),
            1,
            5,
            &format!("gap-{i}"),
        );
        assert_eq!(
            supervisor.record_tool_signatures(messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
    }
    assert_eq!(
        supervisor.progress.redundant_read_counts.get("window.rs"),
        Some(&(3, 30))
    );
    assert!(
        supervisor
            .progress
            .redundant_read_note_targets
            .contains("window.rs")
    );
}

fn pb_read_coverage_gap_rounds(
    supervisor: &mut TurnSupervisor,
    messages: &mut Vec<crate::ai::history::Message>,
    episode: &str,
) {
    for i in 0..2 {
        let id = format!("coverage-gap-{episode}-{i}");
        pb_window_read_round(messages, &format!("src/{id}.rs"), 1, 5, &id);
        assert_eq!(
            supervisor.record_tool_signatures(messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
    }
}

#[test]
fn redundant_reads_reset_after_command_updates_same_middle_window() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let fixture = ReadCoverageFixture::new();
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.0.clone(), || {
        let mut supervisor = TurnSupervisor::default();
        let mut messages = Vec::new();
        pb_seed_redundant_middle_reads(&mut supervisor, &mut messages);

        let args = serde_json::json!({"command": "tee window.rs", "cwd": fixture.0, "input": ReadCoverageFixture::content(1)});
        let text = crate::ai::tools::service::command::execute_command(&args).unwrap();
        messages.push(pb_task_tool_msg("execute_command", args, "command-update"));
        messages.push(pb_tool_result("command-update", &text));
        assert_eq!(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS), ToolLoopSignal::None);
        // A command name alone cannot prove a file changed; only the returned read can.
        assert_eq!(
            supervisor.progress.redundant_read_counts.get("window.rs"),
            Some(&(3, 30))
        );
        pb_read_coverage_gap_rounds(&mut supervisor, &mut messages, "command");

        let text = pb_executed_window_read_round(&mut messages, 100, 5, "updated-window");
        assert!(text.contains("version-1 line-100"));
        assert_eq!(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS), ToolLoopSignal::None);
        assert!(!supervisor.progress.redundant_read_counts.contains_key("window.rs"));
        assert!(!supervisor.progress.redundant_read_note_targets.contains("window.rs"));
        assert!(supervisor.progress.read_coverage.contains_key("src/gap-1.rs"));
        // The changed overlap discarded the old coverage outside the new window as well.
        assert_eq!(supervisor.progress.read_coverage.get("window.rs").unwrap().len(), 5);
    });
}

#[test]
fn redundant_reads_reset_after_yielded_background_update_without_direct_edit() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let _session_guard = crate::ai::tools::storage::command_session::tests::TEST_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let fixture = ReadCoverageFixture::new();
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.0.clone(), || {
        let mut supervisor = TurnSupervisor::default();
        let mut messages = Vec::new();
        pb_seed_redundant_middle_reads(&mut supervisor, &mut messages);

        // The process waits for a pipe input, so it cannot race the initial yielded result.
        let command = format!("read gate; printf '%s' '{}' > window.rs", ReadCoverageFixture::content(1));
        let args = serde_json::json!({"command": command, "cwd": fixture.0, "yield_time_ms": 5000, "pty": false});
        let started = crate::ai::tools::service::command::execute_command(&args).unwrap();
        let (session_id, status) = command_session_result(&started).unwrap();
        assert_eq!(status, ToolResultProgressStatus::Running);
        let session_id = session_id.unwrap().to_string();
        messages.push(pb_task_tool_msg("execute_command", args, "background-start"));
        messages.push(pb_tool_result("background-start", &started));
        assert_eq!(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS), ToolLoopSignal::None);

        let args = serde_json::json!({"action": "write", "session_id": session_id, "write_stdin": "continue\n", "yield_time_ms": 5000});
        let completed = crate::ai::tools::service::command_session::execute_command_session(&args).unwrap();
        // Completed, drained sessions are already removed; close only cleans up a still-live one.
        let _ = crate::ai::tools::storage::command_session::close(&session_id);
        assert_eq!(command_session_result(&completed).unwrap().1, ToolResultProgressStatus::Success);
        messages.push(pb_task_tool_msg("command_session", args, "background-completed"));
        messages.push(pb_tool_result("background-completed", &completed));
        assert!(!round_has_direct_mutation_tool(&messages));
        assert_eq!(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS), ToolLoopSignal::None);
        assert_eq!(
            supervisor.progress.redundant_read_counts.get("window.rs"),
            Some(&(3, 30))
        );

        let text = pb_executed_window_read_round(&mut messages, 100, 5, "background-updated-window");
        assert!(text.contains("version-1 line-100"));
        assert_eq!(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS), ToolLoopSignal::None);
        assert!(!supervisor.progress.redundant_read_counts.contains_key("window.rs"));
        assert!(!supervisor.progress.redundant_read_note_targets.contains("window.rs"));
        assert!(messages.iter().filter_map(|m| m.tool_calls.as_ref()).flatten()
            .all(|call| !is_direct_file_mutation_tool(&call.function.name)));
    });
}

#[test]
fn redundant_reads_continuously_changing_content_never_requests_no_tool_handoff() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    // `tee` reads the piped input below; a closed fd 0 would fail the spawn.
    reopen_closed_stdin();
    let fixture = ReadCoverageFixture::new();
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.0.clone(), || {
        let mut supervisor = TurnSupervisor::default();
        supervisor.iteration = 30;
        let mut messages = Vec::new();
        pb_executed_window_read_round(&mut messages, 100, 5, "version-0");
        assert_eq!(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS), ToolLoopSignal::None);
        for version in 1..=8 {
            let args = serde_json::json!({"command": "tee window.rs", "cwd": fixture.0, "input": ReadCoverageFixture::content(version)});
            let text = crate::ai::tools::service::command::execute_command(&args).unwrap();
            let id = format!("update-{version}");
            messages.push(pb_task_tool_msg("execute_command", args, &id));
            messages.push(pb_tool_result(&id, &text));
            assert_eq!(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS), ToolLoopSignal::None);
            pb_read_coverage_gap_rounds(&mut supervisor, &mut messages, &id);
            let text = pb_executed_window_read_round(&mut messages, 100, 5, &format!("version-{version}"));
            assert!(text.contains(&format!("version-{version} line-100")));
            let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
            // HardStop is the runtime decision that schedules the next request without tools.
            assert!(!matches!(signal.intervention(), Some((_, SignalKind::HardStop))),
                "new content at version {version} requested no-tool handoff: {signal:?}");
            supervisor.next_iteration();
        }
        assert!(!supervisor.progress.redundant_read_counts.contains_key("window.rs"));
        assert!(!supervisor.progress.redundant_read_note_targets.contains("window.rs"));
    });
}

#[test]
fn redundant_reads_raw_notice_like_source_tracks_changes_after_ellipsis() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let fixture = ReadCoverageFixture::new();
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.0.clone(), || {
        let mut ledger = ProgressLedger::default();
        let mut messages = Vec::new();
        for version in 0..=8 {
            let content = format!("stable\n... [source text]\nversion-{version}\n");
            std::fs::write(fixture.0.join("raw.txt"), &content).unwrap();
            let args = serde_json::json!({
                "path": "raw.txt", "offset": 1, "limit": 3, "use_line_numbers": false,
            });
            // Execute the real renderer each time so every snapshot contains the current version.
            let text = crate::ai::tools::service::file::execute_read_file(&args).unwrap();
            assert_eq!(text, content.trim_end_matches('\n'));
            let id = format!("raw-version-{version}");
            messages.push(pb_task_tool_msg("read_file", args, &id));
            messages.push(pb_tool_result(&id, &text));
            let signal =
                ledger.observe_round_reads(&messages, 30 + version, PROGRESS_FREE_EXPLORE_ROUNDS);
            assert_eq!(
                signal,
                ToolLoopSignal::None,
                "changed raw content at version {version} must not count as redundant"
            );
        }
        let windows = extract_round_read_windows(&messages);
        assert_eq!(windows[0].line_fingerprints.len(), 3);
        assert!(!windows[0].has_partial_line);
        assert_eq!(ledger.read_coverage["raw.txt"].len(), 3);
        assert!(!ledger.redundant_read_counts.contains_key("raw.txt"));
        assert!(!ledger.redundant_read_note_targets.contains("raw.txt"));
    });
}

#[test]
fn read_coverage_normalizes_display_but_preserves_content_whitespace() {
    let mut ledger = ProgressLedger::default();
    let mut messages = Vec::new();
    for (id, numbered, text) in [
        ("numbered", true, "   100\t  alpha \n   101\tbeta"),
        ("raw", false, "  alpha \nbeta"),
        ("changed-indent", false, " alpha \nbeta"),
    ] {
        messages.push(pb_task_tool_msg(
            "read_file",
            serde_json::json!({
                "path": "whitespace.rs", "offset": 100, "limit": 2, "use_line_numbers": numbered,
            }),
            id,
        ));
        messages.push(pb_tool_result(id, text));
        assert_eq!(
            ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
        if id == "raw" {
            assert_eq!(
                ledger.redundant_read_counts.get("whitespace.rs"),
                Some(&(1, 30))
            );
        } else {
            assert!(!ledger.redundant_read_counts.contains_key("whitespace.rs"));
        }
    }
}

#[test]
fn read_coverage_excludes_partial_lines_without_shifting_line_positions() {
    let mut ledger = ProgressLedger::default();
    let mut messages = Vec::new();
    messages.push(pb_task_tool_msg(
        "read_file",
        serde_json::json!({
            "path": "clipped.rs", "offset": 100, "limit": 2,
        }),
        "clipped",
    ));
    messages.push(pb_tool_result("clipped", "   100\tcomplete\n   101\tpartial…\n... [truncated: capped at 16 chars; line 101 truncated mid-line. Continue same line: offset=101, char_offset=7, limit=1.]"));
    assert_eq!(
        ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert_eq!(ledger.read_coverage.get("clipped.rs").unwrap().len(), 1);

    messages.push(pb_task_tool_msg(
        "read_file",
        serde_json::json!({
            "path": "clipped.rs", "offset": 101, "limit": 1,
        }),
        "full-line",
    ));
    messages.push(pb_tool_result(
        "full-line",
        "   101\tpartial line now returned in full",
    ));
    assert_eq!(
        ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert!(ledger.redundant_read_counts.is_empty());
    assert_eq!(ledger.read_coverage.get("clipped.rs").unwrap().len(), 2);

    messages.push(pb_task_tool_msg(
        "read_file",
        serde_json::json!({
            "path": "clipped.rs", "offset": 100, "limit": 2,
        }),
        "changed-partial-line",
    ));
    messages.push(pb_tool_result("changed-partial-line", "   100\tcomplete\n   101\tchanged partial…\n... [truncated: capped at 16 chars; line 101 truncated mid-line. Continue same line: offset=101, char_offset=15, limit=1.]"));
    assert_eq!(
        ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    assert!(
        ledger.redundant_read_counts.is_empty(),
        "an unverified partial line must not bill an otherwise covered read"
    );

    // A raw source line resembling a tool notice cannot shift subsequent content onto its number.
    messages.push(pb_task_tool_msg(
        "read_file",
        serde_json::json!({
            "path": "notice.rs", "offset": 100, "limit": 3, "use_line_numbers": false,
        }),
        "notice-like-source",
    ));
    messages.push(pb_tool_result(
        "notice-like-source",
        "complete\n... [source text]\nafter notice",
    ));
    let windows = extract_round_read_windows(&messages);
    assert_eq!(windows[0].line_fingerprints.len(), 3);
    assert!(!windows[0].has_partial_line);
}

#[test]
fn read_coverage_notice_detection_preserves_source_and_rejects_ambiguous_suffixes() {
    for (id, numbered, text, line_count, partial) in [
        (
            "source-mid-line-words",
            false,
            "complete\n... [source text truncated mid-line.]\nafter notice",
            3,
            false,
        ),
        (
            "source-full-notice-in-middle",
            false,
            "complete\n... [truncated: lines 100-100 of 102; 2 more not shown. Continue: offset=101]\nafter notice",
            3,
            false,
        ),
        (
            "source-mid-line-notice-in-middle",
            false,
            "complete\n... [truncated: capped at 16 chars; line 100 truncated mid-line. Continue same line: offset=100, char_offset=7, limit=1.]\nafter notice",
            3,
            false,
        ),
        (
            "numbered-paging-notice",
            true,
            "   100\tcomplete\n... [truncated: lines 100-100 of 102; 2 more not shown. Continue: offset=101]",
            1,
            false,
        ),
        (
            "raw-ambiguous-notice",
            false,
            "complete\n... [truncated: lines 100-100 of 102; 2 more not shown. Continue: offset=101]",
            1,
            true,
        ),
    ] {
        let mut ledger = ProgressLedger::default();
        let mut messages = Vec::new();
        for reread in 0..=8 {
            let call_id = format!("{id}-{reread}");
            messages.push(pb_task_tool_msg(
                "read_file",
                serde_json::json!({
                    "path": id, "offset": 100, "limit": 3, "use_line_numbers": numbered,
                }),
                &call_id,
            ));
            messages.push(pb_tool_result(&call_id, text));
            let windows = extract_round_read_windows(&messages);
            assert_eq!(windows[0].line_fingerprints.len(), line_count, "{id}");
            assert_eq!(windows[0].has_partial_line, partial, "{id}");
            let signal =
                ledger.observe_round_reads(&messages, 30 + reread, PROGRESS_FREE_EXPLORE_ROUNDS);
            if partial {
                assert_eq!(signal, ToolLoopSignal::None, "{id}");
                assert!(!ledger.redundant_read_counts.contains_key(id));
            } else if reread == 6 {
                assert_eq!(signal, ToolLoopSignal::RedundantReadHard(id.into(), 6));
            }
        }
    }
}

#[test]
fn read_coverage_uses_returned_snapshot_when_file_changes_before_observation() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let fixture = ReadCoverageFixture::new();
    crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.0.clone(), || {
        let mut ledger = ProgressLedger::default();
        let mut messages = Vec::new();
        pb_executed_window_read_round(&mut messages, 100, 5, "snapshot-0");
        assert_eq!(
            ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );

        // This second read actually executed and returned the old content. A write after its
        // return must not retroactively label its unchanged output as fresh evidence.
        let text = pb_executed_window_read_round(&mut messages, 100, 5, "snapshot-0-again");
        assert!(text.contains("version-0 line-100"));
        std::fs::write(fixture.0.join("window.rs"), ReadCoverageFixture::content(1)).unwrap();
        assert_eq!(
            ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
        assert_eq!(
            ledger.redundant_read_counts.get("window.rs"),
            Some(&(1, 30))
        );

        let text = pb_executed_window_read_round(&mut messages, 100, 5, "snapshot-1");
        assert!(text.contains("version-1 line-100"));
        assert_eq!(
            ledger.observe_round_reads(&messages, 30, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        );
        assert!(!ledger.redundant_read_counts.contains_key("window.rs"));
    });
}

#[test]
fn target_rescan_window_decays_stale_counts() {
    // Legitimate re-reads spanning many rounds after context compression must
    // not accumulate: when more than TARGET_RESCAN_WINDOW_ROUNDS=8 rounds have
    // passed since the last from-top read, the counter expires and restarts
    // from 1.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let target = "src/spaced-file.rs";
    // 1st from-top read at iteration=1 → count 1.
    supervisor.iteration = 1;
    pb_execute_command_round(
        &mut messages,
        &format!("tail -c +1 {target} | head -c 2400"),
        "r1",
    );
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    // Another from-top read after 10 rounds (gap=10 > 8) → the counter
    // expired, restarts from 1, nothing fires.
    supervisor.iteration = 11;
    pb_execute_command_round(&mut messages, &format!("cat {target}"), "r11");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None
    );
    // Consecutive re-reads inside the window: commands differ every round
    // (tail/cat/sed/nl/head) to avoid tripping exact/coarse loop detection.
    // The 2nd (cumulative 2) soft notice, the 3rd no new signal (soft already
    // injected), the 4th hard stop.
    supervisor.iteration = 12;
    pb_execute_command_round(&mut messages, &format!("sed -n 1,40p {target}"), "r12");
    assert!(
        matches!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::TargetRescan(..)
        ),
        "round r12: 第 2 次（累计 2）软提示"
    );
    supervisor.iteration = 13;
    pb_execute_command_round(&mut messages, &format!("nl -ba {target}"), "r13");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
        "round r13: 第 3 次（累计 3）软提示已在本 episode 注入，不再重复"
    );
    supervisor.iteration = 14;
    pb_execute_command_round(&mut messages, &format!("head -n 200 {target}"), "r14");
    assert!(
        matches!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::TargetRescanHard(..)
        ),
        "round r14 should hard-stop"
    );
}

#[test]
fn target_rescan_window_decay_grants_fresh_soft_warning_per_episode() {
    // Expiring a rescan episode must also re-arm its soft notice so the next
    // episode starts with a warning before it can reach the hard stop.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let target = "src/episode-file.rs";
    // Episode 1: 1st no trigger, 2nd soft notice with rescan_note_injected
    // recorded, 3rd no new signal.
    for (iter, cmd) in [
        (1, format!("tail -c +1 {target} | head -c 2400")),
        (2, format!("cat {target}")),
        (3, format!("sed -n 1,40p {target}")),
    ] {
        supervisor.iteration = iter;
        pb_execute_command_round(&mut messages, &cmd, &format!("r{iter}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if iter == 2 {
            assert!(
                matches!(signal, ToolLoopSignal::TargetRescan(..)),
                "episode1 round r2 should soft-signal (soft threshold=2)"
            );
        } else if iter == 3 {
            assert_eq!(
                signal,
                ToolLoopSignal::None,
                "episode1 round r3: soft injected once"
            );
        } else {
            assert_eq!(signal, ToolLoopSignal::None, "episode1 round r{iter}");
        }
    }
    // A gap beyond the rescan window resets both the counter and its soft-notice flag.
    supervisor.iteration = 12;
    pb_execute_command_round(&mut messages, &format!("nl -ba {target}"), "r12");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
        "decay round r12"
    );
    // The new episode earns its own soft notice; the previous episode's
    // one-shot flag must not suppress it.
    supervisor.iteration = 13;
    pb_execute_command_round(&mut messages, &format!("head -n 200 {target}"), "r13");
    assert!(
        matches!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::TargetRescan(..)
        ),
        "episode2 round r13 should get its own soft warning"
    );
    supervisor.iteration = 14;
    pb_execute_command_round(&mut messages, &format!("less {target}"), "r14");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
        "episode2 round r14: soft already injected this episode"
    );
}

#[test]
fn target_rescan_resets_on_other_file_mutation() {
    // Multi-file workflow: editing any target (not only the re-read one)
    // clears the whole rescan table, so a later verification from-top re-read
    // of another file restarts from 1 and must not be misjudged as a paging
    // loop.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let target = "src/read-a.rs";
    // From-top reads with two distinct signatures (offset 0 / 1), each
    // accumulating once.
    for (offset, id) in [(0usize, "r1"), (1usize, "r2")] {
        supervisor.iteration = id.trim_start_matches('r').parse().unwrap();
        pb_successful_read_round(&mut messages, target, offset, id, "line:0");
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        if id == "r1" {
            assert_eq!(signal, ToolLoopSignal::None, "round {id}");
        } else {
            assert!(
                matches!(signal, ToolLoopSignal::TargetRescan(..)),
                "round {id}: 第 2 次从头读软提示"
            );
        }
    }
    // Edit the other file to clear this target's rescan counts.
    supervisor.iteration = 4;
    let id = "w4";
    messages.push(pb_write_file_msg("src/edit-b.rs", id));
    messages.push(pb_tool_result(id, "Successfully wrote file."));
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
        "edit-other-file round must not signal"
    );
    // After the edit, from-top re-reads of A restart from 1: cat / offset=0 /
    // offset=1 are three distinct signatures. The 2nd soft notice, the 3rd no
    // new signal (soft already injected).
    supervisor.iteration = 5;
    pb_execute_command_round(&mut messages, &format!("cat {target}"), "c5");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
        "round r5"
    );
    supervisor.iteration = 6;
    pb_successful_read_round(&mut messages, target, 0, "r6", "line:0");
    assert!(
        matches!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::TargetRescan(..)
        ),
        "round r6 should soft-signal (编辑后第 2 次从头读)"
    );
    supervisor.iteration = 7;
    pb_successful_read_round(&mut messages, target, 1, "r7", "line:0");
    assert_eq!(
        supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
        ToolLoopSignal::None,
        "round r7: soft already injected this episode"
    );
}

#[test]
fn target_rescan_helper_detects_from_top_reads() {
    use crate::ai::driver::turn_runtime::orchestrator::{
        command_reads_from_top, extract_round_from_top_read_targets, first_path_token,
        normalize_rescan_path,
    };
    for from_top in [
        "cat /tmp/a.txt",
        "head -c 2400 /tmp/a.txt",
        "less /tmp/a.txt",
        "more /tmp/a.txt",
        "view /tmp/a.txt",
        "nl -ba /tmp/a.txt",
        "tail -c +1 /tmp/a.txt | head -c 2400",
        "tail -n +1 /tmp/a.txt",
        "sed -n '1,40p' /tmp/a.txt",
        "sed -n 1,40p /tmp/a.txt",
        "nl -ba /tmp/a.txt | sed -n '1,40p'",
        "nl -ba /tmp/a.txt | sed -n 1,40p",
        "nl -ba /tmp/a.txt | head -n 40",
        "cat /tmp/a.txt | head -c 2400",
        "cat /tmp/a.txt | tail -n +1",
    ] {
        assert!(
            command_reads_from_top(from_top),
            "expected from-top: {from_top}"
        );
    }
    for not_from_top in [
        "tail -c +2401 /tmp/a.txt | head -c 2400",
        "tail -n +40 /tmp/a.txt",
        "sed -n '40,80p' /tmp/a.txt",
        "grep -n pattern /tmp/a.txt",
        "ls /tmp",
        "nl -ba /tmp/a.txt | sed -n '560,660p'",
        "nl -ba /tmp/a.txt | sed -n 560,660p",
        "nl -ba /tmp/a.txt | tail -c +2401",
        "cat /tmp/a.txt | sed -n '40,80p'",
        "cat /tmp/a.txt | tail -n +40",
        "sed -n '1,100p' /tmp/a.txt | tail -n 20",
        "cat /tmp/a.txt | sed -n '1,40p' | tail -n +20",
    ] {
        assert!(
            !command_reads_from_top(not_from_top),
            "expected NOT from-top: {not_from_top}"
        );
    }
    assert_eq!(
        first_path_token("tail -c +1 /tmp/a.txt | head -c 2400").as_deref(),
        Some("/tmp/a.txt")
    );
    assert_eq!(
        first_path_token("head -c 2400 /tmp/a.txt").as_deref(),
        Some("/tmp/a.txt")
    );
    assert_eq!(
        normalize_rescan_path("./src/a.rs"),
        normalize_rescan_path("src/a.rs")
    );
    // read_file offset omitted/0/1 → from-top; offset=100 → not.
    let mut messages = Vec::new();
    messages.push(pb_read_msg("/tmp/a.txt", "no-offset"));
    assert_eq!(
        extract_round_from_top_read_targets(&messages),
        vec!["/tmp/a.txt".to_string()]
    );
    let mut messages = Vec::new();
    pb_successful_read_round(&mut messages, "/tmp/a.txt", 100, "off-100", "body");
    assert!(extract_round_from_top_read_targets(&messages).is_empty());
}

#[test]
fn target_rescan_ignores_piped_range_reads_in_one_round() {
    use crate::ai::driver::turn_runtime::orchestrator::extract_round_from_top_read_targets;

    // Two ranged reads of the same file in one round are not top rescans;
    // counting each tool call as a full re-read caused an immediate hard stop.
    let mut assistant = pb_execute_command_msg("nl -ba /tmp/a.txt | sed -n '560,660p'", "range-1");
    assistant
        .tool_calls
        .as_mut()
        .expect("assistant tool calls")
        .push(crate::ai::types::ToolCall {
            id: "range-2".to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "execute_command".to_string(),
                arguments: serde_json::json!({
                    "command": "nl -ba /tmp/a.txt | sed -n '700,760p'"
                })
                .to_string(),
            },
        });
    let mut messages = vec![
        assistant,
        pb_tool_result("range-1", "lines 560-660"),
        pb_tool_result("range-2", "lines 700-760"),
    ];
    assert!(extract_round_from_top_read_targets(&messages).is_empty());

    // A piped read that still starts at line 1 remains a from-top read.
    messages.push(pb_execute_command_msg(
        "nl -ba /tmp/a.txt | sed -n '1,40p'",
        "top-1",
    ));
    messages.push(pb_tool_result("top-1", "lines 1-40"));
    assert_eq!(
        extract_round_from_top_read_targets(&messages),
        vec!["/tmp/a.txt".to_string()]
    );
}

#[test]
fn repeated_identical_write_file_still_hits_exact_tool_loop() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let mut signals = Vec::new();

    for i in 0..TOOL_LOOP_SOFT_WINDOW {
        let id = format!("write-same-{i}");
        messages.push(pb_write_file_msg_with_content(
            "main-test/zi_ping.txt",
            &id,
            "same content\n",
        ));
        messages.push(pb_tool_result(&id, "Successfully wrote file."));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }

    assert!(
        signals[..TOOL_LOOP_SOFT_WINDOW - 1]
            .iter()
            .all(|signal| matches!(signal, ToolLoopSignal::None)),
        "identical write_file calls should stay quiet before soft window fills: {signals:?}"
    );
    assert!(
        matches!(signals[TOOL_LOOP_SOFT_WINDOW - 1], ToolLoopSignal::Soft),
        "identical write_file calls should still be caught by exact loop detection: {signals:?}"
    );
}

/// Blocked writes of varying content must remain one stable target without
/// counting as mutation progress, allowing target-repeat detection to fire.
#[test]
fn repeated_blocked_write_to_same_path_triggers_target_repeat() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    let mut signals = Vec::new();
    let blocked = "Error: write_file failed: File error (/out/picks.json): Write blocked: \
         path '/out/picks.json' is outside the allowed write directory (effective_cwd).\n\
         Writable root: '/work'. Do NOT retry the same absolute path.";

    for i in 0..TOOL_LOOP_COARSE_WINDOW {
        let id = format!("blocked-write-{i}");
        // content differs every round: whole-round exact/coarse signatures
        // never match, escaping detect_tool_loop.
        messages.push(pb_write_file_msg_with_content(
            "/out/picks.json",
            &id,
            &format!("attempt {i} content\n"),
        ));
        messages.push(pb_tool_result(&id, blocked));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }

    assert!(
        signals[..TOOL_LOOP_COARSE_WINDOW - 1]
            .iter()
            .all(|s| matches!(s, ToolLoopSignal::None)),
        "varying-content blocked writes must not fire exact/coarse loops early: {signals:?}"
    );
    assert!(
        matches!(
            signals[TOOL_LOOP_COARSE_WINDOW - 1],
            ToolLoopSignal::TargetRepeat
        ),
        "repeated blocked write to same path must trigger TargetRepeat: {signals:?}"
    );
    assert!(supervisor.target_repeat_note_injected);
}

/// A blocked write must not reset the no-progress budget.
#[test]
fn blocked_write_does_not_count_as_mutation_progress() {
    let blocked = "Error: write_file failed: File error (/out/x.json): Write blocked: \
         path '/out/x.json' is outside the allowed write directory (effective_cwd).";
    let mut messages = Vec::new();
    messages.push(pb_write_file_msg_with_content(
        "/out/x.json",
        "w1",
        "data\n",
    ));
    messages.push(pb_tool_result("w1", blocked));
    assert!(
        !round_has_mutation(&messages),
        "a blocked write must not be counted as mutation progress"
    );

    // Control: a successful write still counts as a mutation.
    let mut ok = Vec::new();
    ok.push(pb_write_file_msg_with_content(
        "in-root.json",
        "w2",
        "data\n",
    ));
    ok.push(pb_tool_result(
        "w2",
        "Successfully wrote to /work/in-root.json",
    ));
    assert!(
        round_has_mutation(&ok),
        "a successful write must still count as mutation progress"
    );
}

#[test]
fn write_blocked_outside_root_path_parses_and_classifies() {
    let text = "Error: write_file failed: File error (/out/p.json): Write blocked: \
         path '/out/p.json' is outside the allowed write directory (effective_cwd).\n\
         Writable root: '/work'.";
    assert_eq!(
        write_blocked_outside_root_path(text).as_deref(),
        Some("/out/p.json")
    );
    assert_eq!(
        classify_tool_result_progress(text),
        ToolResultProgressStatus::BlockedOutsideWorkspace("/out/p.json".to_string())
    );
    // An ordinary failure (not write-blocked) is still classified as Failure.
    assert_eq!(
        classify_tool_result_progress("Error: read_file failed: File not found"),
        ToolResultProgressStatus::Failure
    );
    // Text without the marker does not match.
    assert!(write_blocked_outside_root_path("Successfully wrote to /x").is_none());
}

#[test]
fn target_repeat_loop_note_mentions_reuse_over_reprobe() {
    let mut messages = Vec::new();
    inject_target_repeat_loop_note(&mut messages);
    let text = messages[0].content.as_str().unwrap_or_default().to_string();
    assert!(text.contains("[low-yield-repetition]"));
    assert!(text.contains("the same target"));
    assert!(text.contains("checking the same thing with another tool"));
}

#[test]
fn progress_budget_mutation_action_resets_no_progress() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    // Pin inside the metered zone (iteration=30 → soft_threshold=5).
    supervisor.iteration = 30;
    for i in 0..4 {
        pb_failed_read_round(&mut messages, &format!("src/f{i}.rs"), &format!("r-{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(matches!(signal, ToolLoopSignal::None));
    }
    assert_eq!(supervisor.progress.consecutive_no_progress, 4);
    // A mutation candidate with no reported result conservatively resets the counter.
    messages.push(pb_apply_patch_msg("patch-1"));
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::None));
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);
}

#[test]
fn progress_budget_uses_pre_compress_current_round_for_apply_patch_progress() {
    let mut supervisor = TurnSupervisor::default();
    let mut compressed_messages = Vec::new();
    // Pin inside the metered zone with 4 no-progress rounds pre-seeded; if the
    // next round were still judged on the compressed view, LowProgressSoft
    // would fire. The real current round is apply_patch and must reset the
    // counter based on the original tool round.
    supervisor.iteration = 30;
    supervisor.progress.consecutive_no_progress = 4;

    pb_failed_read_round(
        &mut compressed_messages,
        "src/missing.rs",
        "read-after-compress",
    );

    let mut current_round = Vec::new();
    current_round.push(pb_apply_patch_msg("patch-current"));
    current_round.push(pb_tool_result(
        "patch-current",
        "Patch applied successfully.",
    ));

    let signal = supervisor.record_tool_signatures_for_progress(
        &compressed_messages,
        &current_round,
        true,
        PROGRESS_FREE_EXPLORE_ROUNDS,
    );

    assert!(
        matches!(signal, ToolLoopSignal::None),
        "apply_patch in the raw current round must not be hidden by compressed messages"
    );
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);
}

#[test]
fn no_tool_final_retries_do_not_record_previous_tool_round() {
    let mut supervisor = TurnSupervisor::default();
    let messages = vec![pb_apply_patch_msg("patch-before-final")];

    for _ in 0..TOOL_LOOP_SOFT_WINDOW {
        let signal = supervisor.record_tool_signatures_for_progress(
            &messages,
            &messages,
            false,
            PROGRESS_FREE_EXPLORE_ROUNDS,
        );
        assert!(matches!(signal, ToolLoopSignal::None));
    }

    assert!(supervisor.tool_signature_history.is_empty());
    assert!(supervisor.tool_signature_history_coarse.is_empty());
    assert!(supervisor.tool_target_history.is_empty());
}

#[test]
fn task_wait_status_idle_results_do_not_count_as_mutation_progress() {
    let idle_results = [
        (
            "task_wait",
            serde_json::json!({ "task_ids": ["task-1"], "timeout_secs": 1 }),
            "[task_wait] All 1 referenced task(s) already completed and their results were delivered by an earlier task result tool call. No tasks remain to wait on; the wait is OVER (unlike PARKED/BUDGET-ELAPSED, do NOT re-call task_wait for these ids — call `task_integrate` or continue reasoning with the results you already collected).",
        ),
        (
            "task_wait",
            serde_json::json!({ "task_ids": ["task-1"], "wait_policy": "all" }),
            "[task_wait PARKED] Yielded CPU so 1 pending subagent task(s) can run. This is normal cooperative scheduling, NOT a timeout and NOT a stall.",
        ),
        (
            "task_wait",
            serde_json::json!({ "task_ids": ["task-1"], "timeout_secs": 1 }),
            "[task_wait BUDGET ELAPSED] 1 pending subagent task(s) still running in the background. wait_policy=all, timeout_secs=1.",
        ),
        (
            "task_status",
            serde_json::json!({}),
            "No async tasks currently tracked.",
        ),
    ];

    for (idx, (tool_name, args, result)) in idle_results.into_iter().enumerate() {
        let mut messages = Vec::new();
        pb_task_round(
            &mut messages,
            tool_name,
            args,
            &format!("task-idle-{idx}"),
            result,
        );
        assert!(
            !round_has_mutation(&messages),
            "{tool_name} idle result must not reset progress budget: {result}"
        );
    }
}

#[test]
fn task_wait_status_delivered_task_output_counts_as_mutation_progress() {
    let delivered =
        "[Task: inspect driver via explorer @ sonnet] SUCCESS after 0.1s\nConfirmed result.";
    let status_delivered = format!(
        "TaskID              PID      Agent          Model          State       Description\n\
         task-1              42       explorer       sonnet         completed   inspect\n\n\
         Completed task results below (already collected — no need to wait for these):\n{delivered}"
    );
    let cases = [
        (
            "task_wait",
            serde_json::json!({ "task_ids": ["task-1"] }),
            delivered,
        ),
        (
            "task_status",
            serde_json::json!({}),
            status_delivered.as_str(),
        ),
    ];

    for (idx, (tool_name, args, result)) in cases.into_iter().enumerate() {
        let mut messages = Vec::new();
        pb_task_round(
            &mut messages,
            tool_name,
            args,
            &format!("task-result-{idx}"),
            result,
        );
        assert!(
            round_has_mutation(&messages),
            "{tool_name} with collected subagent output must count as progress"
        );
    }
}

#[test]
fn task_wait_status_idle_polling_does_not_reset_progress_budget() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();

    for i in 0..4 {
        pb_failed_read_round(&mut messages, &format!("src/f{i}.rs"), &format!("r-{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(matches!(signal, ToolLoopSignal::None));
    }
    assert_eq!(supervisor.progress.consecutive_no_progress, 4);

    pb_task_round(
        &mut messages,
        "task_wait",
        serde_json::json!({ "task_ids": ["task-1"], "timeout_secs": 1 }),
        "task-wait-idle",
        "[task_wait BUDGET ELAPSED] 1 pending subagent task(s) still running in the background. wait_policy=all, timeout_secs=1.",
    );
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::LowProgressSoft));
    assert_eq!(supervisor.progress.consecutive_no_progress, 5);
}

#[test]
fn task_wait_status_delivered_result_resets_progress_budget() {
    let mut supervisor = TurnSupervisor::default();
    supervisor.iteration = 30;
    let mut messages = Vec::new();

    for i in 0..4 {
        pb_failed_read_round(&mut messages, &format!("src/f{i}.rs"), &format!("r-{i}"));
        let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
        assert!(matches!(signal, ToolLoopSignal::None));
    }
    assert_eq!(supervisor.progress.consecutive_no_progress, 4);

    pb_task_round(
        &mut messages,
        "task_status",
        serde_json::json!({}),
        "task-status-result",
        "TaskID              PID      Agent          Model          State       Description\n\
         task-1              42       explorer       sonnet         completed   inspect\n\n\
         Completed task results below (already collected — no need to wait for these):\n\
         [Task: inspect driver via explorer @ sonnet] SUCCESS after 0.1s\nConfirmed result.",
    );
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::None));
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);
}

#[test]
fn task_wait_status_coarse_signatures_ignore_polling_noise() {
    let wait_a = pb_task_tool_msg(
        "task_wait",
        serde_json::json!({
            "task_ids": ["task-b", "task-a", "task-a"],
            "timeout_secs": 1,
            "wait_policy": "any"
        }),
        "wait-a",
    );
    let wait_b = pb_task_tool_msg(
        "task_wait",
        serde_json::json!({
            "task_ids": ["task-a", "task-b"],
            "timeout_secs": 600,
            "wait_policy": "all"
        }),
        "wait-b",
    );
    assert_eq!(
        extract_round_tool_signatures_coarse(&[wait_a]).unwrap(),
        extract_round_tool_signatures_coarse(&[wait_b]).unwrap()
    );

    let status_a = pb_task_tool_msg(
        "task_status",
        serde_json::json!({ "noise": "a" }),
        "status-a",
    );
    let status_b = pb_task_tool_msg(
        "task_status",
        serde_json::json!({ "noise": "b", "limit": 10 }),
        "status-b",
    );
    assert_eq!(
        extract_round_tool_signatures_coarse(&[status_a]).unwrap(),
        extract_round_tool_signatures_coarse(&[status_b]).unwrap()
    );
}

#[test]
fn progress_budget_real_progress_resets_ladder_but_preserves_episode_cooldown() {
    // Mutation progress must reset escalation flags so a later no-progress episode
    // starts at soft; preserve cooldown to avoid repeating prompts too soon.
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    // Start beyond the free-exploration window.
    supervisor.iteration = 30;

    // Phase 1: 5 consecutive no-information-gain rounds (failed reads)
    // accumulate to soft_threshold=5, firing the soft notice.
    let mut last = ToolLoopSignal::None;
    for i in 0..5 {
        pb_failed_read_round(&mut messages, &format!("src/f{i}.rs"), &format!("r-{i}"));
        last = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }
    assert!(matches!(last, ToolLoopSignal::LowProgressSoft));
    assert!(supervisor.progress.soft_injected);

    // A mutation candidate resets the escalation ladder.
    messages.push(pb_apply_patch_msg("patch-1"));
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::None));
    assert!(!supervisor.progress.soft_injected);
    assert!(!supervisor.progress.ledger_injected);
    assert!(!supervisor.progress.hard_injected);
    assert_eq!(supervisor.progress.consecutive_no_progress, 0);

    // Phase 3: with another 5 consecutive no-information-gain rounds, the
    // escalation ladder has been reset, but the episode cooldown suppresses
    // high-frequency repetition of the same soft notice so complex tasks are
    // not constantly interrupted by "make a bit of progress, get noticed
    // again".
    for i in 0..5 {
        pb_failed_read_round(&mut messages, &format!("src/g{i}.rs"), &format!("r2-{i}"));
        last = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }
    assert!(
        matches!(last, ToolLoopSignal::None),
        "real progress must reset escalation without immediately repeating the same soft prompt"
    );
    assert!(!supervisor.progress.soft_injected);
    assert!(!supervisor.progress.ledger_injected);

    // After the cooldown expires, if there is still no progress, a new episode
    // restarts from soft without skipping levels.
    supervisor.iteration = supervisor.progress.next_episode_iteration;
    pb_failed_read_round(&mut messages, "src/g-final.rs", "r2-final");
    last = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(last, ToolLoopSignal::LowProgressSoft));
    assert!(supervisor.progress.soft_injected);
    assert!(!supervisor.progress.ledger_injected);
}

#[test]
fn progress_budget_escalates_soft_then_ledger_then_hard() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    // The late phase of long tasks still uses the stable soft_threshold=5;
    // after soft there is a fixed response window, then the ledger stage, and
    // only at soft_threshold + margin does the hard stop happen.
    supervisor.iteration = 50;
    let mut signals = Vec::new();
    for i in 0..(5 + PROGRESS_NO_PROGRESS_HARD_MARGIN) {
        supervisor.next_iteration();
        pb_failed_read_round(&mut messages, &format!("src/f{i}.rs"), &format!("r-{i}"));
        signals.push(supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS));
    }
    assert!(
        signals[..4]
            .iter()
            .all(|signal| matches!(signal, ToolLoopSignal::None))
    );
    assert!(matches!(signals[4], ToolLoopSignal::LowProgressSoft));
    assert!(
        signals[5..10]
            .iter()
            .all(|signal| matches!(signal, ToolLoopSignal::None))
    );
    assert!(matches!(signals[10], ToolLoopSignal::LowProgressLedger));
    assert!(
        signals[11..signals.len() - 1]
            .iter()
            .all(|signal| matches!(signal, ToolLoopSignal::None))
    );
    assert!(matches!(
        signals.last(),
        Some(ToolLoopSignal::LowProgressHard)
    ));
    assert!(supervisor.progress.hard_injected);
}

#[test]
fn progress_budget_grace_window_pauses_escalation_on_new_reasoning() {
    let mut supervisor = TurnSupervisor::default();
    let mut messages = Vec::new();
    // 5 consecutive rounds after iteration=30 trigger soft; soft itself first
    // grants every model a fixed response window.
    supervisor.iteration = 30;
    let mut last = ToolLoopSignal::None;
    for i in 0..5 {
        supervisor.next_iteration();
        pb_failed_read_round(&mut messages, &format!("src/f{i}.rs"), &format!("r-{i}"));
        last = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    }
    assert!(matches!(last, ToolLoopSignal::LowProgressSoft));
    assert!(supervisor.progress.soft_injected);
    let base_grace_until = supervisor.progress.grace_until_iteration;

    // Within the response window, even a model that exposes no reasoning does
    // not immediately receive the ledger on the round after soft.
    supervisor.next_iteration();
    pb_failed_read_round_reasoning(&mut messages, "src/g.rs", "r-grace", None);
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(
        matches!(signal, ToolLoopSignal::None),
        "soft must always grant a response window instead of injecting ledger next round"
    );
    assert!(!supervisor.progress.ledger_injected);
    assert_eq!(supervisor.progress.grace_until_iteration, base_grace_until);
    assert!(!supervisor.progress.grace_consumed);

    // Advance to the final round inside the base window with reasoning
    // unchanged.
    while supervisor.iteration + 1 < base_grace_until {
        supervisor.next_iteration();
        let id = format!("r-base-{}", supervisor.iteration);
        pb_failed_read_round_reasoning(
            &mut messages,
            &format!("src/base-{}.rs", supervisor.iteration),
            &id,
            Some("先看调用方再决定删除策略"),
        );
        assert!(matches!(
            supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS),
            ToolLoopSignal::None
        ));
    }

    // Giving a substantively different rationale when the base window expires
    // buys one extra extension.
    supervisor.next_iteration();
    pb_failed_read_round_reasoning(
        &mut messages,
        "src/extended.rs",
        "r-extended",
        Some("换一个思路：检查配置加载顺序"),
    );
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::None));
    assert!(supervisor.progress.grace_consumed);
    assert!(supervisor.progress.grace_until_iteration > base_grace_until);

    // After grace expires, further reasoning changes must not keep rolling the
    // extension forward.
    let grace_until = supervisor.progress.grace_until_iteration;
    supervisor.iteration = grace_until;
    pb_failed_read_round_reasoning(
        &mut messages,
        "src/h.rs",
        "r-after-grace",
        Some("再换一个思路：检查配置加载顺序"),
    );
    let signal = supervisor.record_tool_signatures(&messages, PROGRESS_FREE_EXPLORE_ROUNDS);
    assert!(matches!(signal, ToolLoopSignal::LowProgressLedger));
    assert_eq!(supervisor.progress.grace_until_iteration, grace_until);
}
