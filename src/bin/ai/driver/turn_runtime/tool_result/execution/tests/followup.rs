//! Tests for the `followup` cluster.

use super::super::*;
use super::common::*;

#[test]
fn runtime_synthetic_user_unintegrated_task_evidence_keeps_provenance() {
    let mut messages = vec![Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(no_tool_handoff_note().to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];

    reopen_turn_for_unintegrated_task_evidence(
        &mut messages,
        "[task-evidence-ledger]\ntask_id=task-1",
    );

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "user");
    assert!(is_runtime_synthetic_user_message(&messages[0]));
    assert_eq!(messages[1].role, "assistant");
    assert!(crate::ai::history::is_runtime_derived_assistant_message(
        &messages[1]
    ));
    assert!(
        messages[1]
            .content
            .as_str()
            .unwrap()
            .contains("task_id=task-1")
    );
}

#[test]
fn extract_image_paths_from_file_read_tool_calls_collects_image_reads() {
    let tool_calls = vec![
        ToolCall {
            id: "call_1".to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: "read_file".to_string(),
                arguments: r#"{"file_path":"/tmp/shot.png"}"#.to_string(),
            },
        },
        ToolCall {
            id: "call_2".to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: "read_file".to_string(),
                arguments: r#"{"file_path":"/tmp/notes.txt"}"#.to_string(),
            },
        },
    ];
    assert_eq!(
        extract_image_paths_from_file_read_tool_calls(&tool_calls),
        vec!["/tmp/shot.png".to_string()]
    );
}

#[test]
fn final_response_reopens_until_delivered_task_is_integrated() {
    let root = std::env::temp_dir().join(format!(
        "task-evidence-final-gate-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let history_file = root.join("history.sqlite");
    let session_id = format!("task-evidence-{}", uuid::Uuid::new_v4().simple());
    let mut app = test_app_with_tools(&["task_integrate"]);
    app.config.history_file = history_file.clone();
    app.session_id = session_id.clone();
    crate::ai::history::record_delivered_task_evidence(
        &history_file,
        &session_id,
        crate::ai::history::DeliveredTaskEvidence {
            task_id: "task-1",
            description: "review parser",
            agent_name: "build",
            model: "test-model",
            status: "completed",
            payload: "[Subagent final answer]\nconfirmed conclusion",
        },
    )
    .unwrap();

    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;
    let mut turn_had_tool_error = false;
    let final_response = || {
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            assistant_text: "done".to_string(),
            skip_response_drain: true,
            ..Default::default()
        })
    };

    let first = handle_iteration_execution(
        &mut app,
        "finish",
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
    assert!(matches!(first, TurnLoopStep::Continue));
    assert!(messages.iter().any(|message| {
        message
            .content
            .as_str()
            .is_some_and(|text| text.starts_with(UNINTEGRATED_TASK_EVIDENCE_PREFIX))
            && crate::ai::history::is_runtime_synthetic_user_message(message)
    }));

    assert!(
        crate::ai::history::integrate_task_evidence(
            &history_file,
            &session_id,
            "task-1",
            "accepted",
            "used confirmed conclusion"
        )
        .unwrap()
    );
    let second = handle_iteration_execution(
        &mut app,
        "finish",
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
    assert!(matches!(second, TurnLoopStep::Break));
    assert_eq!(final_assistant_text, "done");

    let sessions_root = crate::ai::history::SessionStore::new(&history_file)
        .sessions_root()
        .to_path_buf();
    let _ = std::fs::remove_dir_all(sessions_root);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn final_response_under_no_tool_wrap_up_finishes_despite_outstanding_task() {
    let _env_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut app = test_app_with_tools(&["task_wait", "task_status"]);
    app.session_id = format!("test-session-{}", uuid::Uuid::new_v4().simple());
    crate::ai::tools::os_tools::init_os_tools_globals(app.os.clone());

    let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
    let (pid, result_channel_id) = {
        let mut os = app.os.lock().unwrap();
        let pid = os.begin_foreground(
            "child".to_string(),
            "goal".to_string(),
            10,
            usize::MAX,
            None,
        );
        let channel = os.channel_create(Some(pid), 1, "task-result".to_string());
        (pid, channel.raw())
    };
    crate::ai::tools::task_tools::insert_task_entry_for_test(
        task_id.clone(),
        crate::ai::tools::task_tools::AsyncTaskEntry {
            evidence_history_file: None,
            session_id: app.session_id.clone(),
            last_progress_notification_at: None,
            last_progress_persisted_at: None,
            owner_pid: pid,
            pid,
            result_channel_id,
            completion_futex_addr: aios_kernel::primitives::FutexAddr(1),
            description: "inspect parser".to_string(),
            agent_name: "build".to_string(),
            backend: None,
            model: "qwen3.7-max".to_string(),
            is_model_auto_selected: false,
            auto_model_fallback: None,
            selection_explanation: "explicit override".to_string(),
            inherit: crate::ai::tools::task_tools::InheritOptions::default(),
            abort_handle: None,
            cancel_stream: Arc::new(AtomicBool::new(false)),
            started_at: Instant::now(),
        },
    );

    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = vec![Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(no_tool_handoff_note().to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = true;
    let mut terminal_dedupe_candidate = None;

    let step = handle_iteration_execution(
        &mut app,
        "wrap up",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            tool_calls: Vec::new(),
            assistant_text: "done".to_string(),
            hidden_meta: String::new(),
            reasoning_text: String::new(),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: false,
            dropped_malformed_tool_call: false,
            response_incomplete: false,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: None,
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        &mut false,
    )
    .unwrap();

    // No-tool wrap-up wins over the completion veto: no reopen, no flag
    // clearing. The final lands with the running subtask reported in the
    // answer instead of re-demanded via another tool round.
    assert!(matches!(step, TurnLoopStep::Break));
    assert!(force_final_response);
    assert!(final_assistant_recorded);
    assert!(final_assistant_text.starts_with("done\n\n"));
    assert!(
        final_assistant_text
            .contains("were still outstanding when the turn entered no-tool wrap-up")
    );
    assert!(final_assistant_text.contains(&task_id));
    assert!(final_assistant_text.contains("Required follow-up: re-run this turn"));
    let joined = messages
        .iter()
        .map(|message| message.content.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!joined.contains(PENDING_SUBAGENT_TASKS_FOLLOWUP_PREFIX.trim_end()));
    assert_eq!(task_evidence_reopen_count(&messages), 0);

    let _ = crate::ai::tools::task_tools::remove_task_entry(&task_id);
    if let Ok(mut guard) = crate::ai::tools::os_tools::GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[test]
fn final_response_with_outstanding_task_reopens_when_tools_available() {
    // Non-wrap-up counterpart of the test above: with force_final_response
    // unset, the completion veto still bounces the round so running subtasks
    // get collected instead of dropped.
    let _env_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut app = test_app_with_tools(&["task_wait", "task_status"]);
    app.session_id = format!("test-session-{}", uuid::Uuid::new_v4().simple());
    crate::ai::tools::os_tools::init_os_tools_globals(app.os.clone());

    let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
    let (pid, result_channel_id) = {
        let mut os = app.os.lock().unwrap();
        let pid = os.begin_foreground(
            "child".to_string(),
            "goal".to_string(),
            10,
            usize::MAX,
            None,
        );
        let channel = os.channel_create(Some(pid), 1, "task-result".to_string());
        (pid, channel.raw())
    };
    crate::ai::tools::task_tools::insert_task_entry_for_test(
        task_id.clone(),
        crate::ai::tools::task_tools::AsyncTaskEntry {
            evidence_history_file: None,
            session_id: app.session_id.clone(),
            last_progress_notification_at: None,
            last_progress_persisted_at: None,
            owner_pid: pid,
            pid,
            result_channel_id,
            completion_futex_addr: aios_kernel::primitives::FutexAddr(1),
            description: "inspect parser".to_string(),
            agent_name: "build".to_string(),
            backend: None,
            model: "qwen3.7-max".to_string(),
            is_model_auto_selected: false,
            auto_model_fallback: None,
            selection_explanation: "explicit override".to_string(),
            inherit: crate::ai::tools::task_tools::InheritOptions::default(),
            abort_handle: None,
            cancel_stream: Arc::new(AtomicBool::new(false)),
            started_at: Instant::now(),
        },
    );

    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = vec![Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(no_tool_handoff_note().to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;

    let step = handle_iteration_execution(
        &mut app,
        "wrap up",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            tool_calls: Vec::new(),
            assistant_text: "done".to_string(),
            hidden_meta: String::new(),
            reasoning_text: String::new(),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: false,
            dropped_malformed_tool_call: false,
            response_incomplete: false,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: None,
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        &mut false,
    )
    .unwrap();

    assert!(matches!(step, TurnLoopStep::Continue));
    assert!(!force_final_response);
    assert!(final_assistant_text.is_empty());
    assert!(!final_assistant_recorded);
    assert!(turn_messages.is_empty());
    let joined = messages
        .iter()
        .map(|message| message.content.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains(PENDING_SUBAGENT_TASKS_FOLLOWUP_PREFIX.trim_end()));
    assert!(joined.contains(&task_id));
    assert!(joined.contains("Immediate next step: call `task_wait` or `task_status`"));
    assert!(!joined.contains(no_tool_handoff_note()));

    let _ = crate::ai::tools::task_tools::remove_task_entry(&task_id);
    if let Ok(mut guard) = crate::ai::tools::os_tools::GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[test]
fn final_response_at_iteration_ceiling_finishes_despite_outstanding_task() {
    // The iteration hard cap is the authoritative ceiling: even with unclosed
    // subagent tasks remaining, finalization cannot be bounced indefinitely
    // (otherwise it would livelock when a subtask never reaches a terminal state and
    // repeatedly knock out the safety brakes).
    let _env_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut app = test_app_with_tools(&["task_wait", "task_status"]);
    app.session_id = format!("test-session-{}", uuid::Uuid::new_v4().simple());
    crate::ai::tools::os_tools::init_os_tools_globals(app.os.clone());

    let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
    let (pid, result_channel_id) = {
        let mut os = app.os.lock().unwrap();
        let pid = os.begin_foreground(
            "child".to_string(),
            "goal".to_string(),
            10,
            usize::MAX,
            None,
        );
        let channel = os.channel_create(Some(pid), 1, "task-result".to_string());
        (pid, channel.raw())
    };
    crate::ai::tools::task_tools::insert_task_entry_for_test(
        task_id.clone(),
        crate::ai::tools::task_tools::AsyncTaskEntry {
            evidence_history_file: None,
            session_id: app.session_id.clone(),
            last_progress_notification_at: None,
            last_progress_persisted_at: None,
            owner_pid: pid,
            pid,
            result_channel_id,
            completion_futex_addr: aios_kernel::primitives::FutexAddr(1),
            description: "inspect parser".to_string(),
            agent_name: "build".to_string(),
            backend: None,
            model: "qwen3.7-max".to_string(),
            is_model_auto_selected: false,
            auto_model_fallback: None,
            selection_explanation: "explicit override".to_string(),
            inherit: crate::ai::tools::task_tools::InheritOptions::default(),
            abort_handle: None,
            cancel_stream: Arc::new(AtomicBool::new(false)),
            started_at: Instant::now(),
        },
    );

    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = true;
    let mut terminal_dedupe_candidate = None;

    let max_iterations = 16;
    let step = handle_iteration_execution(
        &mut app,
        "wrap up",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            tool_calls: Vec::new(),
            assistant_text: "done".to_string(),
            hidden_meta: String::new(),
            reasoning_text: String::new(),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: false,
            dropped_malformed_tool_call: false,
            response_incomplete: false,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: None,
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        max_iterations,
        max_iterations,
        0,
        &mut false,
    )
    .unwrap();

    // Hard cap reached: no more bounces; allow finalization.
    assert!(matches!(step, TurnLoopStep::Break));
    assert!(final_assistant_text.starts_with("done\n\n"));
    assert!(final_assistant_text.contains("1 spawned subagent task(s) were still outstanding"));
    assert!(final_assistant_text.contains(&task_id));
    assert!(final_assistant_text.contains("Required follow-up: re-run this turn"));
    let joined = messages
        .iter()
        .map(|message| message.content.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!joined.contains(PENDING_SUBAGENT_TASKS_FOLLOWUP_PREFIX.trim_end()));

    let _ = crate::ai::tools::task_tools::remove_task_entry(&task_id);
    if let Ok(mut guard) = crate::ai::tools::os_tools::GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[test]
fn final_response_under_no_tool_wrap_up_attaches_unintegrated_ledger_without_reopen() {
    // Delivered-but-unintegrated counterpart: no-tool wrap-up must finalize
    // with the ledger attached, not bounce back demanding `task_integrate`
    // (that contradiction deadlocked the turn against the wrap-up brake).
    let root = std::env::temp_dir().join(format!(
        "task-evidence-wrap-up-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let history_file = root.join("history.sqlite");
    let session_id = format!("task-evidence-{}", uuid::Uuid::new_v4().simple());
    let mut app = test_app_with_tools(&["task_integrate"]);
    app.config.history_file = history_file.clone();
    app.session_id = session_id.clone();
    crate::ai::history::record_delivered_task_evidence(
        &history_file,
        &session_id,
        crate::ai::history::DeliveredTaskEvidence {
            task_id: "task-1",
            description: "review parser",
            agent_name: "build",
            model: "test-model",
            status: "completed",
            payload: "[Subagent final answer]\nconfirmed conclusion",
        },
    )
    .unwrap();

    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    let mut messages = vec![Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(no_tool_handoff_note().to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = true;
    let mut terminal_dedupe_candidate = None;
    let mut turn_had_tool_error = false;

    let step = handle_iteration_execution(
        &mut app,
        "finish",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::FinalResponse(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Completed,
            assistant_text: "done".to_string(),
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
    assert!(force_final_response);
    assert!(final_assistant_recorded);
    assert!(
        final_assistant_text.contains("[Runtime warning] Subagent results remain unintegrated")
    );
    assert!(final_assistant_text.contains("confirmed conclusion"));
    assert_eq!(task_evidence_reopen_count(&messages), 0);
    let joined = messages
        .iter()
        .map(|message| message.content.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!joined.contains(UNINTEGRATED_TASK_EVIDENCE_PREFIX));

    let sessions_root = crate::ai::history::SessionStore::new(&history_file)
        .sessions_root()
        .to_path_buf();
    let _ = std::fs::remove_dir_all(sessions_root);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn truncated_response_retries_and_injects_shrink_note() {
    let mut app = test_app_with_tools(&["write_file"]);
    let mcp = crate::ai::mcp::McpClient::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(mcp));
    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;

    let step = handle_iteration_execution(
        &mut app,
        "write a big script",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::Truncated(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Truncated,
            tool_calls: Vec::new(),
            assistant_text: "现在让我来编写一个综合脚本".to_string(),
            hidden_meta: String::new(),
            reasoning_text: String::new(),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: false,
            dropped_malformed_tool_call: false,
            response_incomplete: false,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: None,
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        1,
        16,
        1,
        &mut false,
    )
    .unwrap();

    // Truncation should auto-retry (Continue), never complete silently.
    assert!(matches!(step, TurnLoopStep::Continue));
    assert!(final_assistant_text.is_empty());
    assert!(!final_assistant_recorded);
    // Partial visible text is preserved as assistant context.
    assert!(
        messages
            .iter()
            .any(|m| m.role == "assistant"
                && m.content.as_str() == Some("现在让我来编写一个综合脚本"))
    );
    // Partial text must not be written to the persisted turn_messages track — with
    // consecutive truncations, multiple large half-finished texts would pollute the
    // history file and cause the next turn's normal history to be compressed away.
    assert!(
        !turn_messages
            .iter()
            .any(|m| m.role == "assistant"
                && m.content.as_str() == Some("现在让我来编写一个综合脚本")),
        "partial text must not leak into turn_messages (persistence track)"
    );
    // A shrink-and-rewrite hint was injected.
    assert!(messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| {
                    c.starts_with(TRUNCATION_RETRY_NOTE_PREFIX)
                        && c.contains("The previous response was cut off or could not be fully validated (for example, due to incomplete tool-call arguments) and was not completed.")
                        && c.contains("Any tool calls from that response were discarded, so none of them executed.")
                        && c.contains("Re-send all still-required operations from that response, not only the last one; do not repeat steps that already completed successfully.")
                })
    }));
}

#[test]
fn malformed_tool_call_retry_injects_json_correction_note_and_keeps_thinking() {
    let mut app = test_app_with_tools(&["write_file"]);
    let mcp = crate::ai::mcp::McpClient::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(mcp));
    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;

    let step = handle_iteration_execution(
        &mut app,
        "write the file",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::Truncated(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Truncated,
            tool_calls: Vec::new(),
            assistant_text: String::new(),
            hidden_meta: String::new(),
            reasoning_text: "prepared the call".to_string(),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: false,
            dropped_malformed_tool_call: true,
            response_incomplete: false,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: Some("tool_calls".to_string()),
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        1,
        16,
        1,
        &mut false,
    )
    .unwrap();

    assert!(matches!(step, TurnLoopStep::Continue));
    assert!(
        !app.cli.thinking_disabled_override,
        "malformed tool-call retries must keep thinking enabled"
    );
    assert!(messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content.as_str().is_some_and(|c| {
                c.starts_with(MALFORMED_TOOL_CALL_RETRY_NOTE_PREFIX)
                    && c.contains("not valid JSON")
                    && c.contains("Escape quotes, newlines, and backslashes")
                    && c.contains("split large file contents, patches, or commands")
            })
    }));
    assert!(!messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| c.starts_with(TRUNCATION_RETRY_NOTE_PREFIX))
    }));
}

#[test]
fn provider_incomplete_malformed_tool_call_uses_generic_truncation_note() {
    let mut app = test_app_with_tools(&["write_file"]);
    let mcp = crate::ai::mcp::McpClient::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(mcp));
    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;

    let step = handle_iteration_execution(
        &mut app,
        "write the file",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::Truncated(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Truncated,
            tool_calls: Vec::new(),
            assistant_text: String::new(),
            hidden_meta: String::new(),
            reasoning_text: "prepared the call".to_string(),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: false,
            dropped_malformed_tool_call: true,
            response_incomplete: true,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: None,
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        1,
        16,
        1,
        &mut false,
    )
    .unwrap();

    assert!(matches!(step, TurnLoopStep::Continue));
    assert!(!app.cli.thinking_disabled_override);
    assert!(messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| c.starts_with(TRUNCATION_RETRY_NOTE_PREFIX))
    }));
    assert!(!messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| c.starts_with(MALFORMED_TOOL_CALL_RETRY_NOTE_PREFIX))
    }));
}

#[test]
fn degenerate_repetition_retry_injects_dedicated_note_and_keeps_partial() {
    let mut app = test_app_with_tools(&["write_file"]);
    let mcp = crate::ai::mcp::McpClient::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(mcp));
    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;

    let step = handle_iteration_execution(
        &mut app,
        "explain",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::Truncated(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Truncated,
            tool_calls: Vec::new(),
            assistant_text: "先给出结论。".to_string(),
            hidden_meta: String::new(),
            reasoning_text: "需要先确认当前上下文是否仍然有效，然后再继续执行。".repeat(3),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: false,
            dropped_malformed_tool_call: false,
            response_incomplete: false,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: Some("degenerate_repetition".to_string()),
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        1,
        16,
        1,
        &mut false,
    )
    .unwrap();

    // A degenerate stop auto-retries (Continue), never completes silently.
    assert!(matches!(step, TurnLoopStep::Continue));
    assert!(final_assistant_text.is_empty());
    assert!(!final_assistant_recorded);
    // Partial visible text is preserved as assistant context but not persisted.
    assert!(
        messages
            .iter()
            .any(|m| m.role == "assistant" && m.content.as_str() == Some("先给出结论。"))
    );
    assert!(
        !turn_messages
            .iter()
            .any(|m| m.role == "assistant" && m.content.as_str() == Some("先给出结论。")),
        "partial text must not leak into turn_messages (persistence track)"
    );
    // The dedicated degenerate-repetition note is injected, NOT the generic shrink hint.
    assert!(messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| c.starts_with(DEGENERATE_REPETITION_RETRY_NOTE_PREFIX))
    }));
    assert!(!messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| c.starts_with(TRUNCATION_RETRY_NOTE_PREFIX))
    }));
}

#[test]
fn truncation_retry_note_replaces_with_updated_count() {
    let mut app = test_app_with_tools(&["write_file"]);
    let mcp = crate::ai::mcp::McpClient::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(mcp));
    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0usize;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate = None;

    for consecutive in 1..=2 {
        handle_iteration_execution(
            &mut app,
            "write a big script",
            &mcp_snapshot(&shared_mcp),
            &shared_mcp,
            IterationExecution::Truncated(crate::ai::types::StreamResult {
                outcome: crate::ai::types::StreamOutcome::Truncated,
                tool_calls: Vec::new(),
                assistant_text: String::new(),
                hidden_meta: String::new(),
                reasoning_text: String::new(),
                reasoning_items: Vec::new(),
                skip_response_drain: true,
                truncated_by_length: false,
                stream_error: false,
                dropped_malformed_tool_call: false,
                response_incomplete: false,
                response_reconciled: false,
                response_server_mismatch: false,
                finish_reason_value: None,
                usage_prompt_tokens: 0,
                usage_cached_prompt_tokens: 0,
                usage_completion_tokens: 0,
                usage_reasoning_tokens: 0,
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
            1,
            16,
            consecutive,
            &mut false,
        )
        .unwrap();
    }

    let note_count = messages
        .iter()
        .filter(|m| {
            m.role == ROLE_INTERNAL_NOTE
                && m.content
                    .as_str()
                    .is_some_and(|c| c.starts_with(TRUNCATION_RETRY_NOTE_PREFIX))
        })
        .count();
    // The old note is removed and a new one injected, so there is always exactly 1
    // (not 2 stacked).
    assert_eq!(note_count, 1, "重复截断应替换旧 note 而非堆叠");
    // The second-truncation note should carry count "2" so the model perceives
    // escalating severity.
    let note = messages.iter().find(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| c.starts_with(TRUNCATION_RETRY_NOTE_PREFIX))
    });
    assert!(
        note.and_then(|m| m.content.as_str())
            .is_some_and(|c| c.contains("Truncated 2 times")),
        "the second truncation note should carry the count"
    );
}

#[test]
fn stream_error_truncation_skips_shrink_note_and_partial_text() {
    let mut app = test_app_with_tools(&["write_file"]);
    let mcp = crate::ai::mcp::McpClient::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(mcp));
    let mut messages = vec![Message {
        role: "user".to_string(),
        content: Value::String("write a big script".to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];
    let mut turn_messages = Vec::new();
    let mut persisted_turn_messages = 0;
    let mut final_assistant_text = String::new();
    let mut final_assistant_recorded = false;
    let mut force_final_response = false;
    let mut terminal_dedupe_candidate: Option<String> = None;

    let step = handle_iteration_execution(
        &mut app,
        "write a big script",
        &mcp_snapshot(&shared_mcp),
        &shared_mcp,
        IterationExecution::Truncated(crate::ai::types::StreamResult {
            outcome: crate::ai::types::StreamOutcome::Truncated,
            tool_calls: Vec::new(),
            assistant_text: "partial content from broken stream".to_string(),
            hidden_meta: String::new(),
            reasoning_text: String::new(),
            reasoning_items: Vec::new(),
            skip_response_drain: true,
            truncated_by_length: false,
            stream_error: true,
            dropped_malformed_tool_call: false,
            response_incomplete: false,
            response_reconciled: false,
            response_server_mismatch: false,
            finish_reason_value: None,
            usage_prompt_tokens: 0,
            usage_cached_prompt_tokens: 0,
            usage_completion_tokens: 0,
            usage_reasoning_tokens: 0,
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
        1,
        16,
        1,
        &mut false,
    )
    .unwrap();

    // Should keep retrying
    assert!(matches!(step, TurnLoopStep::Continue));
    // Should not inject a shrink hint — stream errors are unrelated to output size
    let has_shrink_note = messages.iter().any(|m| {
        m.role == ROLE_INTERNAL_NOTE
            && m.content
                .as_str()
                .is_some_and(|c| c.starts_with(TRUNCATION_RETRY_NOTE_PREFIX))
    });
    assert!(!has_shrink_note, "stream_error 截断不应注入收缩提示");
    // Should not keep partial text — partial from an interrupted stream is unreliable
    let has_partial = messages.iter().any(|m| {
        m.role == "assistant"
            && m.content
                .as_str()
                .is_some_and(|c| c.contains("partial content from broken stream"))
    });
    assert!(!has_partial, "stream_error 截断不应保留 partial text");
}

#[test]
fn corrupted_reasoning_note_replaces_partial_text_and_previous_hints() {
    let mut messages = vec![
        Message {
            role: "user".to_string(),
            content: Value::String("continue the task".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: ROLE_INTERNAL_NOTE.to_string(),
            content: Value::String(format!(
                "{}stale truncation hint",
                TRUNCATION_RETRY_NOTE_PREFIX
            )),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];
    let result = crate::ai::types::StreamResult {
        outcome: crate::ai::types::StreamOutcome::Truncated,
        tool_calls: Vec::new(),
        assistant_text: String::new(),
        hidden_meta: String::new(),
        reasoning_text: "garbled reasoning that must not be persisted".to_string(),
        reasoning_items: Vec::new(),
        skip_response_drain: true,
        truncated_by_length: false,
        stream_error: false,
        dropped_malformed_tool_call: false,
        response_incomplete: false,
        response_reconciled: false,
        response_server_mismatch: false,
        finish_reason_value: Some(CORRUPTED_REASONING_FINISH_REASON.to_string()),
        usage_prompt_tokens: 0,
        usage_cached_prompt_tokens: 0,
        usage_completion_tokens: 0,
        usage_reasoning_tokens: 0,
    };

    append_truncation_retry_note(&result, &mut messages, 1);

    assert_eq!(messages.len(), 2, "the stale hint must be replaced");
    assert_eq!(messages[1].role, "user");
    assert_eq!(messages[1].content.as_str(), Some("continue"));
    assert!(
        crate::ai::history::is_runtime_synthetic_user_message(&messages[1]),
        "the continuation turn must stay identifiable as runtime-synthesized"
    );
    assert!(
        !messages.iter().any(|message| {
            message
                .content
                .as_str()
                .is_some_and(|content| content.contains("garbled reasoning"))
        }),
        "corrupted reasoning must not reach the request body"
    );
}

#[test]
fn runtime_synthetic_user_auto_image_followup_is_multimodal() {
    let mut app = test_app_with_tools(&[]);
    let dir = std::env::temp_dir().join(format!("tool-followup-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    app.config.history_file = dir.join("history.sqlite");
    let path = dir.join("screen.png");
    std::fs::write(&path, b"fake").unwrap();
    app.current_model = crate::ai::model_names::all()
        .iter()
        .find(|m| m.is_vl)
        .map(|m| m.name.clone())
        .expect("model registry must contain at least one VL model");

    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    append_auto_image_followup_message(
        &app,
        "describe the file",
        &shared_mcp,
        &[path.to_string_lossy().to_string()],
        &mut messages,
        &mut turn_messages,
    )
    .unwrap();

    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].role, "user");
    assert!(is_runtime_synthetic_user_message(&messages[0]));
    assert!(messages[0].content.is_array());

    // The session owns what the model saw: canonical history keeps a reference to an
    // immutable session copy, never inline bytes or the caller's scratch path, so the
    // image survives the source file being deleted.
    assert_eq!(turn_messages.len(), 1);
    assert!(is_runtime_synthetic_user_message(&turn_messages[0]));
    let persisted = turn_messages[0].content.to_string();
    assert!(persisted.contains("\"reference\"") && !persisted.contains("base64"));
    assert!(!persisted.contains(&*path.to_string_lossy()));
    std::fs::remove_file(&path).unwrap();
    let assets_dir = crate::ai::history::SessionStore::new(app.config.history_file.as_path())
        .session_assets_dir(&app.session_id);
    let mut replayed = turn_messages[0].content.clone();
    crate::ai::request::materialize_references(&mut replayed, Some(assets_dir.as_path()));
    assert_eq!(replayed, messages[0].content);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn auto_image_followup_skips_missing_file_without_failing_turn() {
    // A failed image read is already reported to the model as a tool error
    // result; the followup snapshot must not turn it into a turn failure.
    let mut app = test_app_with_tools(&[]);
    let dir = std::env::temp_dir().join(format!("tool-followup-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    app.config.history_file = dir.join("history.sqlite");
    let missing = dir.join("gone.png");
    app.current_model = crate::ai::model_names::all()
        .iter()
        .find(|m| m.is_vl)
        .map(|m| m.name.clone())
        .expect("model registry must contain at least one VL model");

    let mut messages = Vec::new();
    let mut turn_messages = Vec::new();
    let shared_mcp = std::sync::Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new()));
    append_auto_image_followup_message(
        &app,
        "describe the file",
        &shared_mcp,
        &[missing.to_string_lossy().to_string()],
        &mut messages,
        &mut turn_messages,
    )
    .unwrap();

    assert!(messages.is_empty());
    assert!(turn_messages.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn empty_response_retry_note_is_idempotent_and_clears_stale_hints() {
    // A stale truncation hint must not survive: an empty response invalidates the
    // previous "shrink your output" instruction, so the two signals never stack.
    let mut messages = vec![Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(format!(
            "{TRUNCATION_RETRY_NOTE_PREFIX}shrink your output next round"
        )),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];

    append_empty_response_retry_note(&mut messages, 1);
    assert_eq!(
        messages.len(),
        1,
        "stale truncation note must be replaced, not stacked"
    );
    assert!(
        messages[0]
            .content
            .as_str()
            .is_some_and(|c| c.starts_with(EMPTY_RESPONSE_RETRY_NOTE_PREFIX)),
        "the only remaining note must be the empty-response retry note"
    );
    assert!(
        messages[0]
            .content
            .as_str()
            .is_some_and(|c| c.contains("(retry #1)")),
        "note must carry the retry count so each retried request body differs"
    );

    // A second empty response replaces the note with the updated count (idempotent).
    append_empty_response_retry_note(&mut messages, 2);
    assert_eq!(messages.len(), 1);
    assert!(messages[0].content.as_str().is_some_and(|c| {
        c.starts_with(EMPTY_RESPONSE_RETRY_NOTE_PREFIX) && c.contains("(retry #2)")
    }));
}
