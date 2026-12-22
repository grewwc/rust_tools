use super::*;

#[test]
fn hidden_progress_cannot_keep_a_finished_visible_body_open() {
    assert!(should_refresh_stream_progress(true, 0, 0, false));
    assert!(should_refresh_stream_progress(true, 0, 5, false));
    assert!(!should_refresh_stream_progress(true, 5, 5, false));
    assert!(should_refresh_stream_progress(true, 5, 5, true));
    assert!(!should_refresh_stream_progress(false, 5, 6, false));
}

#[test]
fn response_completed_event_does_not_block_late_snapshot_text() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.completed"),
        r#"{"status":"completed"}"#,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!outcome.meaningful_progress);

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.done"),
        r#"{"text":"hello world"}"#,
    )
    .unwrap();

    assert_eq!(current_history, "hello world");
    assert_eq!(state.content.assistant_text, "hello world");
}

#[test]
fn hidden_thinking_item_projects_active_state_without_extending_liveness() {
    // An open reasoning item selects the declared-work allowance even while no
    // text arrives. Lifecycle events carry no visible progress and must not
    // restart the progress timer.
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_FIRST_CHUNK_TIMEOUT_SECS
    );

    let opened = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_item.added"),
        r#"{"type":"response.output_item.added","item":{"id":"rs_1","type":"reasoning","status":"in_progress","summary":[]}}"#,
    )
    .unwrap();
    assert!(!opened.should_stop);
    assert!(!opened.meaningful_progress);
    assert_eq!(state.content.open_output_items, 1);
    assert!(state.content.thinking_open);
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_DECLARED_ITEM_TIMEOUT_SECS
    );
    assert!(
        state.content.reasoning_items.is_empty(),
        "a content-free `.added` stub is not replayable and must not be captured"
    );

    let closed = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_item.done"),
        r#"{"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning","status":"completed","encrypted_content":"enc-xyz"}}"#,
    )
    .unwrap();
    assert!(!closed.meaningful_progress);
    assert_eq!(state.content.open_output_items, 0);
    assert!(!state.content.thinking_open);
    assert_eq!(state.content.reasoning_items.len(), 1);
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_FIRST_CHUNK_TIMEOUT_SECS
    );

    // A close without a matching open must saturate instead of underflowing.
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_item.done"),
        r#"{"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning","status":"completed","encrypted_content":"enc-xyz"}}"#,
    )
    .unwrap();
    assert_eq!(state.content.open_output_items, 0);
}

#[test]
fn silence_window_selection_uses_the_connection_bound_once_output_arrived() {
    let mut state = StreamProcessingState::new();
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_FIRST_CHUNK_TIMEOUT_SECS
    );
    state.content.assistant_text.push_str("working");
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_IDLE_TIMEOUT_SECS
    );
    state.content.assistant_text.clear();
    state.content.finish_reason_seen = true;
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_IDLE_TIMEOUT_SECS
    );

    // A model that declares a longer allowance (`stream_silence_timeout_secs`) widens only the
    // no-declaration case; a provider-held open item keeps the declared-item allowance.
    state.model_silence_timeout_secs = Some(180);
    assert_eq!(stream_silence_timeout_secs(&state), 180);
    state.content.open_output_items = 1;
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_DECLARED_ITEM_TIMEOUT_SECS
    );
}

#[test]
fn open_function_call_item_selects_the_declared_item_allowance() {
    // Function calls declare work while their arguments are generated, so they
    // need the open-item allowance as well as reasoning items.
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_item.added"),
        r#"{"type":"response.output_item.added","output_index":2,"item":{"id":"fc_1","type":"function_call","status":"in_progress","name":"write_file","call_id":"call_1","arguments":""}}"#,
    )
    .unwrap();
    assert_eq!(state.content.open_output_items, 1);
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_DECLARED_ITEM_TIMEOUT_SECS
    );

    // Argument deltas carry the payload, not the item lifecycle: they must not count the same item twice.
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.function_call_arguments.delta"),
        r#"{"type":"response.function_call_arguments.delta","output_index":2,"delta":"{\"file_path\":"}"#,
    )
    .unwrap();
    assert_eq!(state.content.open_output_items, 1);

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_item.done"),
        r#"{"type":"response.output_item.done","output_index":2,"item":{"id":"fc_1","type":"function_call","status":"completed","name":"write_file","call_id":"call_1","arguments":"{\"file_path\":\"/tmp/pelican.html\",\"content\":\"hi\"}"}}"#,
    )
    .unwrap();
    assert_eq!(state.content.open_output_items, 0);
    assert_eq!(
        stream_silence_timeout_secs(&state),
        STREAM_IDLE_TIMEOUT_SECS
    );
}

#[test]
fn replayed_content_part_added_does_not_duplicate_visible_text() {
    // A full content-part snapshot can follow delta fragments. Append only the
    // unseen suffix so the already-committed prefix is not duplicated.
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    // 1) delta increments render part of the body first
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"修复完成"}"#,
    )
    .unwrap();
    assert_eq!(state.content.assistant_text, "修复完成");

    // 2) content_part.added re-sends the part's full text (multi-path delivery by the protocol)
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.content_part.added"),
        r#"{"part":{"type":"output_text","text":"修复完成，验证通过。"}}"#,
    )
    .unwrap();
    // The seen prefix is swallowed; only the unseen suffix is appended
    assert_eq!(state.content.assistant_text, "修复完成，验证通过。");
    assert_eq!(current_history, "修复完成，验证通过。");

    // 3) Re-sending the exact same text: full overlap, nothing more is appended
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.content_part.added"),
        r#"{"part":{"type":"output_text","text":"修复完成，验证通过。"}}"#,
    )
    .unwrap();
    assert_eq!(state.content.assistant_text, "修复完成，验证通过。");
    assert_eq!(current_history, "修复完成，验证通过。");
}

#[test]
fn stream_payload_meaningful_progress_includes_new_reasoning_chunks() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    let usage_only = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}"#,
    )
    .unwrap();
    assert!(!usage_only.should_stop);
    assert!(!usage_only.meaningful_progress);

    let reasoning_only = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.reasoning_summary_text.delta"),
        r#"{"delta":"thinking step"}"#,
    )
    .unwrap();
    assert!(!reasoning_only.should_stop);
    assert!(reasoning_only.meaningful_progress);
    assert_eq!(state.content.reasoning_text, "thinking step");
    assert!(current_history.is_empty());

    let duplicate_reasoning_snapshot = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.reasoning_summary_text.done"),
        r#"{"text":"thinking step"}"#,
    )
    .unwrap();
    assert!(!duplicate_reasoning_snapshot.meaningful_progress);

    let content = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"answer"}"#,
    )
    .unwrap();
    assert!(content.meaningful_progress);
    assert_eq!(current_history, "answer");

    let duplicate_snapshot = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.done"),
        r#"{"text":"answer"}"#,
    )
    .unwrap();
    assert!(!duplicate_snapshot.meaningful_progress);

    let tool_call = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"/tmp/x\"}"}}]}}]}"#,
    )
    .unwrap();
    assert!(tool_call.meaningful_progress);

    let finish_reason = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
    )
    .unwrap();
    assert!(finish_reason.meaningful_progress);
    assert_eq!(state.content.finish_reason_value.as_deref(), Some("stop"));
}

#[test]
fn anthropic_usage_merge_keeps_message_start_prompt_tokens() {
    // Standard Anthropic wire splits usage: `message_start` carries
    // input_tokens, `message_delta` carries only output_tokens. A naive
    // replace would zero out the prompt count; the merge must keep it.
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"type":"message_start","message":{"usage":{"input_tokens":100,"output_tokens":1}}}"#,
    )
    .unwrap();
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":42}}"#,
    )
    .unwrap();

    let (_, usage) = state.pending_llm_usage.as_ref().expect("usage captured");
    assert_eq!(usage.prompt_tokens, 100);
    assert_eq!(usage.completion_tokens, 42);
    assert_eq!(usage.total_tokens, 142);
}

#[test]
fn usage_merge_total_only_chunks_keep_request_prompt_and_completion() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();
    for payload in [
        r#"{"usage":{"prompt_tokens":80,"completion_tokens":10,"total_tokens":90}}"#,
        r#"{"usage":{"total_tokens":100}}"#,
        r#"{"usage":{"total_tokens":100}}"#,
    ] {
        process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            payload,
        )
        .unwrap();
    }
    let (_, usage) = state.pending_llm_usage.as_ref().unwrap();
    assert_eq!(
        (
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens
        ),
        (80, 20, 100)
    );
}

#[test]
fn token_throughput_metrics_hidden_items_start_generation_timing() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();
    for payload in [
        r#"{"type":"response.output_item.added","item":{"type":"reasoning","id":"r1","status":"in_progress"}}"#,
        r#"{"type":"response.output_item.done","item":{"type":"reasoning","id":"r1","status":"completed"}}"#,
        r#"{"type":"response.output_item.added","item":{"type":"function_call","call_id":"c1","name":"read_file","status":"in_progress"}}"#,
    ] {
        let event = serde_json::from_str::<serde_json::Value>(payload).unwrap();
        process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            event.get("type").and_then(|name| name.as_str()),
            payload,
        )
        .unwrap();
    }
    assert!(state.content.reasoning_started_at.is_some());
    assert!(state.content.output_started_at.is_some());
    assert!(state.content.generation_finished_at.is_some());
    assert!(!state.content.interleaved_generation);
}

#[test]
fn repeated_reasoning_deltas_preserve_model_output() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    for _ in 0..2 {
        let outcome = process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            Some("response.reasoning_summary_text.delta"),
            r#"{"delta":"same step"}"#,
        )
        .unwrap();
        assert!(outcome.meaningful_progress);
    }

    assert_eq!(state.content.reasoning_text, "same stepsame step");
    assert!(current_history.is_empty());
}

#[tokio::test]
async fn process_chunk_result_marks_empty_sse_as_no_meaningful_progress() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    let empty_step = process_chunk_result(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Ok(Some(
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":0,\"total_tokens\":1}}\n\n"
                .as_slice(),
        )),
    )
    .await
    .unwrap();
    match empty_step {
        StreamChunkStep::Continue {
            meaningful_progress,
            ..
        } => assert!(!meaningful_progress),
        _ => panic!("empty SSE should keep streaming without refreshing watchdog"),
    }

    let content_step = process_chunk_result(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Ok(Some(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n".as_slice(),
        )),
    )
    .await
    .unwrap();
    match content_step {
        StreamChunkStep::Continue {
            meaningful_progress,
            ..
        } => assert!(meaningful_progress),
        _ => panic!("content SSE should keep streaming and refresh watchdog"),
    }
    assert_eq!(current_history, "hello");
}

#[test]
fn suppressed_terminal_output_still_collects_subagent_response() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    crate::ai::driver::runtime_ctx::SUPPRESS_TERMINAL_OUTPUT.sync_scope(true, || {
        process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            Some("response.output_text.done"),
            r#"{"text":"subagent result"}"#,
        )
        .unwrap();
    });

    assert_eq!(current_history, "subagent result");
    assert_eq!(state.content.assistant_text, "subagent result");
}

#[test]
fn output_text_done_snapshot_with_leading_whitespace_does_not_duplicate_answer() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"结论：history 文件结构本身正常。"}"#,
    )
    .unwrap();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.done"),
        r#"{"text":"\n\n结论：history 文件结构本身正常。"}"#,
    )
    .unwrap();

    assert_eq!(current_history, "结论：history 文件结构本身正常。");
    assert_eq!(
        state.content.assistant_text,
        "结论：history 文件结构本身正常。"
    );
}

#[test]
fn output_text_stream_preserves_inter_paragraph_newlines_without_snapshot_duplication() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    // The responses protocol emits in segments: body -> bare newline -> next segment. A bare newline is part of the body format,
    // must go into assistant_text verbatim; the final .done snapshot is only for dedup and must not append the whole content again.
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"有问题，而且问题不在 a.rs 本身。"}"#,
    )
    .unwrap();
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"\n\n"}"#,
    )
    .unwrap();
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"核心是 Agent 的收敛机制过于宽松。"}"#,
    )
    .unwrap();
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.done"),
        r#"{"text":"有问题，而且问题不在 a.rs 本身。\n\n核心是 Agent 的收敛机制过于宽松。"}"#,
    )
    .unwrap();

    assert_eq!(
        current_history,
        "有问题，而且问题不在 a.rs 本身。\n\n核心是 Agent 的收敛机制过于宽松。"
    );
    assert_eq!(
        state.content.assistant_text,
        "有问题，而且问题不在 a.rs 本身。\n\n核心是 Agent 的收敛机制过于宽松。"
    );
}

#[test]
fn process_stream_payload_suppresses_bare_registered_xml_tool_markup() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"先确认一下。<execute_command>pwd</execute_command>"}"#,
    )
    .unwrap();

    assert_eq!(current_history, "先确认一下。");
    assert_eq!(state.content.assistant_text, "先确认一下。");
    let builder = state.content.tool_calls_map.get_ref(&0).unwrap();
    assert_eq!(builder.function_name, "execute_command");
    assert_eq!(builder.arguments, r#"{"command":"pwd"}"#);
}

#[test]
fn opencode_message_snapshot_recovers_reported_fullwidth_dsml_before_rendering() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let payload = serde_json::json!({
        "choices": [{
            "message": {
                "content": REPORTED_FULLWIDTH_DSML_TOOL_CALL
            }
        }]
    })
    .to_string();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::opencode_adapter(),
        None,
        &payload,
    )
    .unwrap();

    assert!(current_history.is_empty());
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.is_empty());
    assert_eq!(state.content.tool_calls_map.len(), 1);
    let builder = state.content.tool_calls_map.get_ref(&0).unwrap();
    assert_eq!(builder.function_name, "read_file");
    let args: serde_json::Value = serde_json::from_str(&builder.arguments).unwrap();
    assert_eq!(
        args["file_path"],
        "/Users/bytedance/rust_tools/src/bin/ai/driver/turn_runtime/iteration.rs"
    );
    assert_eq!(args["limit"], 80);
    assert_eq!(args["offset"], 110);
}

#[test]
fn fullwidth_dsml_done_snapshot_does_not_duplicate_delta_tool_call() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    for event_type in ["response.output_text.delta", "response.output_text.done"] {
        let payload = if event_type.ends_with(".delta") {
            serde_json::json!({ "delta": REPORTED_FULLWIDTH_DSML_TOOL_CALL }).to_string()
        } else {
            serde_json::json!({ "text": REPORTED_FULLWIDTH_DSML_TOOL_CALL }).to_string()
        };
        process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            Some(event_type),
            &payload,
        )
        .unwrap();
    }

    assert!(current_history.is_empty());
    assert!(state.content.assistant_text.is_empty());
    assert_eq!(state.content.tool_calls_map.len(), 1);
    assert_eq!(state.content.internal_tool_call_idx, 1);
}

#[test]
fn inline_tool_call_fallback_does_not_persist_protocol_as_hidden_meta() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.done_seen = true;
    state.content.assistant_text = REPORTED_FULLWIDTH_DSML_TOOL_CALL.to_string();
    let mut app = test_app();
    let mut current_history = String::new();

    let result = finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

    assert_eq!(result.outcome, StreamOutcome::ToolCall);
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].function.name, "read_file");
    assert!(result.assistant_text.is_empty());
    assert!(
        result.hidden_meta.is_empty(),
        "工具协议不是 self_note，不得进入 hidden_meta"
    );
}

#[test]
fn process_stream_payload_halts_and_downshifts_on_hallucinated_result_marker() {
    // Fabricated result envelopes must be removed from assistant text and stop
    // the stream with the retryable degenerate-repetition finish reason.
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"我再读一遍<function_results>File: a.rs\n3 matches found</function_results>"}"#,
    )
    .unwrap();

    assert!(outcome.should_stop, "检出幻觉标记必须停流");
    assert!(
        outcome.meaningful_progress,
        "退化停流已设置 finish_reason，应视为语义进展"
    );
    assert_eq!(
        state.content.finish_reason_value.as_deref(),
        Some("degenerate_repetition"),
        "必须走 degenerate_repetition 降档重试路径"
    );
    assert!(
        !state.content.assistant_text.contains("function_results"),
        "幻觉协议标记不得落入 assistant_text：{}",
        state.content.assistant_text
    );
    assert!(
        !state.content.assistant_text.contains("matches found"),
        "幻觉结果文本不得落盘：{}",
        state.content.assistant_text
    );
}

#[test]
fn done_sentinel_is_recorded_as_provider_declared_end() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut app = test_app();
    let mut current_history = String::new();

    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        "[DONE]",
    )
    .unwrap();

    assert!(outcome.should_stop, "[DONE] 必须停流");
    assert!(
        state.content.done_seen,
        "必须记录 provider-declared end，否则会被误判为中断"
    );
}

#[test]
fn text_without_any_end_marker_escalates_to_truncated() {
    // Without a provider end marker, keep the partial answer retryable rather
    // than treating an interrupted stream as complete.
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.assistant_text = "格式对齐了。现在创建内置文件".to_string();
    let mut app = test_app();
    let mut current_history = String::new();

    let result = finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

    assert_eq!(result.outcome, StreamOutcome::Truncated);
    assert!(
        !result.assistant_text.is_empty(),
        "partial text 必须保留，下一轮才能接着继续"
    );
}

#[test]
fn text_with_done_sentinel_stays_completed() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.assistant_text = "格式对齐了。现在创建内置文件".to_string();
    state.content.done_seen = true;
    let mut app = test_app();
    let mut current_history = String::new();

    let result = finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

    assert_eq!(
        result.outcome,
        StreamOutcome::Completed,
        "provider 声明过结束就不得误判为中断"
    );
}

// Use a fresh scanner for whole-text fixtures so they can be compared with
// incremental observations of the same text.
fn reasoning_contains_provider_control_leak(reasoning: &str) -> bool {
    ProviderControlLeakScanner::new().observe(reasoning)
}

#[test]
fn provider_control_leak_requires_a_complete_ordered_envelope() {
    let leaked = "No reasoning available.<|end|>assistant to=read_file<|channel|>analysis \
        <|constrain|>xml<|message|><rfl:parameter name=\"file_path\">/tmp/x</rfl:parameter>";
    assert!(reasoning_contains_provider_control_leak(leaked));

    assert!(!reasoning_contains_provider_control_leak(
        "The literal token <|end|> is part of the protocol documentation."
    ));
    assert!(!reasoning_contains_provider_control_leak(
        "<|end|>assistant to=read_file<|message|>example<|channel|>analysis<|constrain|>xml"
    ));
}

#[test]
fn provider_control_leak_ignores_rust_source_quotation() {
    // Pasting this detector's own constants (e.g. while discussing a fix for
    // it) must not self-trigger: the opening token is a quoted literal and
    // the markers are quoted array elements, not a live envelope.
    let quoted_source = "The detector is:\n\
        const START: &str = \"<|end|>assistant to=\";\n\
        const FOLLOWING_MARKERS: [&str; 3] = [\"<|channel|>\", \"<|constrain|>\", \"<|message|>\"];";
    assert!(!reasoning_contains_provider_control_leak(quoted_source));
}

#[test]
fn provider_control_leak_ignores_backtick_mentions() {
    let mentioned = "The envelope opens with `<|end|>assistant to=` followed by \
        `<|channel|>`, `<|constrain|>`, then `<|message|>` before the payload.";
    assert!(!reasoning_contains_provider_control_leak(mentioned));
}

#[test]
fn provider_control_leak_ignores_envelope_inside_string_literal() {
    // A verbatim leak sample discussed as a test fixture stays quoted: the
    // opening sits inside a same-line "..." literal.
    let fixture = "let leaked = \"No reasoning available.<|end|>assistant to=read_file<|channel|>analysis \
        <|constrain|>xml<|message|><rfl:parameter name=\\\"file_path\\\">/tmp/x</rfl:parameter>\";";
    assert!(!reasoning_contains_provider_control_leak(fixture));
}

#[test]
fn provider_control_leak_ignores_fenced_code_block() {
    let fenced = "Here is the captured envelope:\n\
        ```text\n\
        No reasoning available.<|end|>assistant to=read_file<|channel|>analysis \
        <|constrain|>xml<|message|><rfl:parameter name=\"file_path\">/tmp/x</rfl:parameter>\n\
        ```\n\
        That is what the detector must catch when emitted raw.";
    assert!(!reasoning_contains_provider_control_leak(fenced));
}

#[test]
fn provider_control_leak_quotation_does_not_mask_a_real_leak() {
    // A quoted mention anywhere in the reasoning must not shield a genuine
    // raw envelope: earlier occurrences are still examined.
    let leaked = "No reasoning available.<|end|>assistant to=read_file<|channel|>analysis \
        <|constrain|>xml<|message|><rfl:parameter name=\"file_path\">/tmp/x</rfl:parameter>";
    let quoted = "The opening token is \"<|end|>assistant to=\" in the source.";
    assert!(reasoning_contains_provider_control_leak(&format!(
        "{leaked}\nLater I quoted the constant: {quoted}"
    )));
    assert!(reasoning_contains_provider_control_leak(&format!(
        "First I quoted the constant: {quoted}\nThen the provider emitted: {leaked}"
    )));
    // A trailing bare opening with no envelope must not shield an earlier
    // complete live envelope either (a last-opening-only scan misses it).
    assert!(reasoning_contains_provider_control_leak(&format!(
        "{leaked}\nA trailing bare token: <|end|>assistant to="
    )));
}

#[test]
fn provider_control_leak_unclosed_fence_masks_to_end() {
    let pasted = "Captured output:\n```text\nNo reasoning available.<|end|>assistant to=read_file<|channel|>analysis \
        <|constrain|>xml<|message|><rfl:parameter name=\"file_path\">/tmp/x</rfl:parameter>";
    assert!(!reasoning_contains_provider_control_leak(pasted));
}

#[test]
fn provider_control_leak_stray_backtick_does_not_mask_a_live_leak() {
    // Only balanced pairs mask: a stray backtick leaves a live envelope live.
    let leaked = "No reasoning available.<|end|>assistant to=read_file<|channel|>analysis \
        <|constrain|>xml<|message|><rfl:parameter name=\"file_path\">/tmp/x</rfl:parameter>";
    assert!(reasoning_contains_provider_control_leak(&format!(
        "A stray `tick in prose\n{leaked}"
    )));
}

#[test]
fn provider_control_leak_handles_multibyte_empty_and_boundary_input() {
    assert!(!reasoning_contains_provider_control_leak(""));
    assert!(!reasoning_contains_provider_control_leak(
        "纯中文推理，没有包络。"
    ));
    // Multi-byte prose around quoted mentions must neither panic nor misfire.
    assert!(!reasoning_contains_provider_control_leak(
        "讨论检测器：常量 \"<|end|>assistant to=\" 后跟 \"<|channel|>\"、\"<|constrain|>\"、\"<|message|>\"。"
    ));
    // An envelope at offset zero is live.
    assert!(reasoning_contains_provider_control_leak(
        "<|end|>assistant to=read_file<|channel|>analysis <|constrain|>xml<|message|>x"
    ));
}

#[test]
fn provider_control_leak_chunked_delivery_matches_single_shot() {
    // Feeding the accumulation in fragments must reach the same verdict as a
    // single whole-text observation: a live envelope may complete across a
    // fragment boundary, a quoted one must stay masked, and a masked mention
    // must not hide a later live envelope.
    let leaked = "No reasoning available.<|end|>assistant to=read_file<|channel|>analysis \
        <|constrain|>xml<|message|>done";
    let quoted_mention = "The opening token is \"<|end|>assistant to=\" in the source.";
    let quoted_envelope =
        "See `<|end|>assistant to=x<|channel|>c <|constrain|>k<|message|>m` quoted.";
    let cases = [
        leaked.to_string(),
        quoted_envelope.to_string(),
        format!(
            "First I quoted the constant: {quoted_mention}\nThen the provider emitted: {leaked}"
        ),
        format!("{leaked}\nLater I quoted the constant: {quoted_mention}"),
        format!("{leaked}\nA trailing bare token: <|end|>assistant to="),
    ];
    for text in cases {
        let expected = reasoning_contains_provider_control_leak(&text);
        for cut in [text.len() / 3, text.len() / 2, 2 * text.len() / 3] {
            let mut scanner = ProviderControlLeakScanner::new();
            let before = scanner.observe(&text[..cut]);
            assert_eq!(
                before || scanner.observe(&text),
                expected,
                "two-chunk verdict must match single-shot"
            );
        }
        // Observe growing prefixes in small byte increments, latching the first
        // detection as the stream does when it stops.
        let mut scanner = ProviderControlLeakScanner::new();
        let mut verdict = false;
        for end in (20..=text.len())
            .step_by(20)
            .chain(std::iter::once(text.len()))
        {
            verdict |= scanner.observe(&text[..end]);
        }
        assert_eq!(
            verdict, expected,
            "20-byte-fragment verdict must match single-shot"
        );
    }
}

#[test]
fn reasoning_activity_rate_floor_accepts_steady_thinking_and_rejects_trickle() {
    use std::time::Duration;

    // Observed healthy reasoning: ~500 tokens every 12s (~40 tok/s) extends.
    assert!(reasoning_activity_rate_meets_floor(
        500_000,
        Duration::from_secs(12)
    ));
    // One token per 30s is a trickle: it must not keep the attempt parked.
    assert!(!reasoning_activity_rate_meets_floor(
        1_000,
        Duration::from_secs(30)
    ));
    // Boundary: exactly 1 token/s passes; anything slower fails.
    assert!(reasoning_activity_rate_meets_floor(
        1_000,
        Duration::from_secs(1)
    ));
    assert!(!reasoning_activity_rate_meets_floor(
        999,
        Duration::from_secs(1)
    ));
    assert!(reasoning_activity_rate_meets_floor(0, Duration::ZERO));
}

#[test]
fn watchdog_extends_on_deliverable_progress_or_rate_qualified_reasoning() {
    use std::time::Duration;

    // Deliverable or control progress refreshes regardless of the rate window.
    assert!(should_extend_watchdog(
        true,
        true,
        true,
        false,
        5,
        6,
        false,
        0,
        Duration::from_secs(30)
    ));
    // Reasoning-only before visible output: steady thinking extends, a trickle does not.
    assert!(should_extend_watchdog(
        true,
        false,
        false,
        true,
        0,
        0,
        false,
        500_000,
        Duration::from_secs(12)
    ));
    assert!(!should_extend_watchdog(
        true,
        false,
        false,
        true,
        0,
        0,
        false,
        1_000,
        Duration::from_secs(30)
    ));
    // Encrypted reasoning items carry no meaningful_progress flag; their activity
    // still reaches the watchdog through `reasoning_progress`.
    assert!(should_extend_watchdog(
        false,
        false,
        false,
        true,
        0,
        0,
        false,
        500_000,
        Duration::from_secs(12)
    ));
    assert!(!should_extend_watchdog(
        false,
        false,
        false,
        true,
        0,
        0,
        false,
        1_000,
        Duration::from_secs(30)
    ));
    // After visible text exists, reasoning-only steps without text growth or tool
    // calls keep the existing eligibility gate (no extension).
    assert!(!should_extend_watchdog(
        false,
        false,
        false,
        true,
        5,
        5,
        false,
        500_000,
        Duration::from_secs(12)
    ));
}

#[test]
fn encrypted_reasoning_item_accumulates_rate_activity_tokens() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let encrypted = "A".repeat(8_000);
    let payload = format!(
        r#"{{"type":"response.output_item.done","item":{{"id":"rs_1","type":"reasoning","status":"completed","content":[],"encrypted_content":"{encrypted}"}}}}"#
    );
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_item.done"),
        &payload,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!outcome.meaningful_progress);
    assert_eq!(state.content.reasoning_items.len(), 1);
    // 8000 encrypted chars / 16 chars-per-token = 500 tokens = 500_000 millitokens.
    assert_eq!(state.content.reasoning_activity_milli_tokens(), 500_000);
}

#[test]
fn reasoning_text_delta_contributes_activity_tokens() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.reasoning_summary_text.delta"),
        r#"{"delta":"thinking step"}"#,
    )
    .unwrap();
    assert!(outcome.meaningful_progress);
    // 13 ASCII chars * 250 millitokens per char (4 chars/token).
    assert_eq!(state.content.reasoning_activity_milli_tokens(), 13 * 250);
}

#[test]
fn split_bare_checkpoint_repetition_waits_for_closing_tag() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "repeat sentence for detection. ";
    let first = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{phrase}{phrase}")}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &first,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(state.content.hidden_meta_parse.bare_checkpoint_open);

    let second = serde_json::json!({
        "choices": [{"delta": {"content": phrase}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &second,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(state.content.hidden_meta_parse.bare_checkpoint_open);
    assert!(state.content.finish_reason_value.is_none());

    let closing = serde_json::json!({
        "choices": [{"delta": {"content": "</context_checkpoint>"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &closing,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!state.content.hidden_meta_parse.bare_checkpoint_open);
    assert!(state.content.finish_reason_value.is_none());
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.contains(&phrase.repeat(3)));
}

#[test]
fn four_repeated_checkpoint_records_wait_for_later_closing_tag() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "repeat sentence for detection. ";
    let first = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{phrase}{phrase}{phrase}{phrase}")}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &first,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(state.content.hidden_meta_parse.bare_checkpoint_open);

    let partial_close = serde_json::json!({
        "choices": [{"delta": {"content": "</context_check"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &partial_close,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(state.content.hidden_meta_parse.bare_checkpoint_open);

    let closing = serde_json::json!({
        "choices": [{"delta": {"content": "point>"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &closing,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!state.content.hidden_meta_parse.bare_checkpoint_open);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.contains(&phrase.repeat(4)));
}

#[test]
fn fifth_repeated_record_with_partial_closing_tag_does_not_stop() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "repeat sentence for detection. ";
    let records = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{}", phrase.repeat(4))}}]
    })
    .to_string();
    assert!(
        !process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            &records,
        )
        .unwrap()
        .should_stop
    );

    let fifth_and_partial_close = serde_json::json!({
        "choices": [{"delta": {"content": format!("{phrase}</context_check")}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &fifth_and_partial_close,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(state.content.hidden_meta_parse.bare_checkpoint_open);

    let rest = serde_json::json!({
        "choices": [{"delta": {"content": "point>"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &rest,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!state.content.hidden_meta_parse.bare_checkpoint_open);
    assert!(state.content.hidden_meta.contains(&phrase.repeat(5)));
}

#[test]
fn repeated_checkpoint_records_keep_a_later_distinct_conclusion() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "repeat sentence for detection. ";
    let records = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{phrase}{phrase}{phrase}{phrase}")}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &records,
    )
    .unwrap();
    assert!(!outcome.should_stop);

    let conclusion = serde_json::json!({
        "choices": [{"delta": {"content": "健康检查通过"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &conclusion,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(state.content.hidden_meta_parse.bare_checkpoint_open);

    let closing = serde_json::json!({
        "choices": [{"delta": {"content": "</context_checkpoint>"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &closing,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!state.content.hidden_meta_parse.bare_checkpoint_open);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.contains(&phrase.repeat(4)));
    assert!(state.content.hidden_meta.contains("健康检查通过"));
}

#[test]
fn repeated_checkpoint_records_keep_conclusion_sharing_repeated_prefix() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "Health checks are still pending.";
    let records = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{}", phrase.repeat(4))}}]
    })
    .to_string();
    assert!(
        !process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            &records,
        )
        .unwrap()
        .should_stop
    );

    for part in ["Health checks ", "passed."] {
        let chunk = serde_json::json!({
            "choices": [{"delta": {"content": part}}]
        })
        .to_string();
        let outcome = process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            &chunk,
        )
        .unwrap();
        assert!(!outcome.should_stop, "unexpected stop on {part:?}");
        assert!(state.content.hidden_meta_parse.bare_checkpoint_open);
    }

    let closing = serde_json::json!({
        "choices": [{"delta": {"content": "</context_checkpoint>"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &closing,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!state.content.hidden_meta_parse.bare_checkpoint_open);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.contains(&phrase.repeat(4)));
    assert!(
        state
            .content
            .hidden_meta
            .contains("Health checks passed.")
    );
}

#[test]
fn fifth_repeated_record_same_frame_keeps_following_conclusion() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "Health checks are still pending. ";
    let records = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{}", phrase.repeat(4))}}]
    })
    .to_string();
    assert!(
        !process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            &records,
        )
        .unwrap()
        .should_stop
    );

    let fifth_and_conclusion = serde_json::json!({
        "choices": [{"delta": {"content": format!("{phrase}Health checks passed.")}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &fifth_and_conclusion,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(state.content.hidden_meta_parse.bare_checkpoint_open);

    let closing = serde_json::json!({
        "choices": [{"delta": {"content": "</context_checkpoint>"}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &closing,
    )
    .unwrap();
    assert!(!outcome.should_stop);
    assert!(!state.content.hidden_meta_parse.bare_checkpoint_open);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.contains(&phrase.repeat(5)));
    assert!(state.content.hidden_meta.contains("Health checks passed."));
}

#[test]
fn oversized_open_bare_checkpoint_stops_and_drops_body() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "repeat sentence for detection. ";
    // Exceeds the 64 KiB bare-checkpoint body limit enforced while buffering.
    let repeats = 70_000 / phrase.len() + 2;
    let payload = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{}", phrase.repeat(repeats))}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &payload,
    )
    .unwrap();
    assert!(outcome.should_stop);
    assert_eq!(
        state.content.finish_reason_value.as_deref(),
        Some(DEGENERATE_REPETITION_FINISH_REASON)
    );
    assert!(state.content.hidden_meta_parse.bare_checkpoint_body.is_empty());
    assert!(state.content.hidden_meta_parse.bare_checkpoint_overflowed);
    assert!(state.content.assistant_text.is_empty());
}

#[test]
fn oversized_bare_checkpoint_with_same_frame_close_still_stops() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let body = "x".repeat(70_000);
    let payload = serde_json::json!({
        "choices": [{"delta": {"content": format!("<context_checkpoint>{body}</context_checkpoint>")}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &payload,
    )
    .unwrap();
    // The limit is checked while the body accumulates, so a closing tag in the
    // same frame cannot turn an oversized checkpoint into a saved one.
    assert!(outcome.should_stop);
    assert_eq!(
        state.content.finish_reason_value.as_deref(),
        Some(DEGENERATE_REPETITION_FINISH_REASON)
    );
    assert!(state.content.hidden_meta.is_empty());
    assert!(state.content.assistant_text.is_empty());
}

#[test]
fn overflow_latch_survives_a_second_checkpoint_in_the_same_frame() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let body = "x".repeat(70_000);
    let payload = serde_json::json!({
        "choices": [{"delta": {"content": format!(
            "<context_checkpoint>{body}</context_checkpoint><context_checkpoint>short</context_checkpoint>"
        )}}]
    })
    .to_string();
    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        &payload,
    )
    .unwrap();
    // The overflow latch belongs to the response, not to one checkpoint, so a
    // following checkpoint opening in the same frame cannot clear it.
    assert!(outcome.should_stop);
}

#[test]
fn restored_bare_checkpoint_body_runs_degenerate_repetition_guard() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "repeat sentence for detection. ";
    let partial_close = "</context_check";
    state.content.assistant_text = format!("prefix {phrase}");
    state.content.hidden_meta_parse.bare_checkpoint_open = true;
    state.content.hidden_meta_parse.bare_checkpoint_body = phrase.repeat(5);
    state.content.hidden_meta_parse.bare_checkpoint_close_match =
        partial_close.chars().count();

    commit_hidden_meta_tail(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        String::new(),
        true,
    )
    .unwrap();

    // The repeated body is trimmed before the incomplete closing tag is
    // restored, so the tag suffix cannot hide the repeated tail.
    assert_eq!(
        state.content.assistant_text,
        format!("prefix {partial_close}")
    );
    assert_eq!(
        state.content.finish_reason_value.as_deref(),
        Some(DEGENERATE_REPETITION_FINISH_REASON)
    );
    assert!(!state.content.assistant_text.contains(phrase));
}

#[test]
fn long_bare_checkpoint_repetition_is_fully_removed_before_restore() {
    let markers = StreamMarkers::new();
    let mut app = test_app();
    let mut current_history = String::new();
    let mut state = StreamProcessingState::new();
    let phrase = "repeat sentence for detection. ";
    state.content.assistant_text = "prefix ".to_string();
    state.content.hidden_meta_parse.bare_checkpoint_open = true;
    state.content.hidden_meta_parse.bare_checkpoint_body = phrase.repeat(5300);

    commit_hidden_meta_tail(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        String::new(),
        true,
    )
    .unwrap();

    assert_eq!(state.content.assistant_text, "prefix ");
    assert_eq!(
        state.content.finish_reason_value.as_deref(),
        Some(DEGENERATE_REPETITION_FINISH_REASON)
    );
    assert!(!state.content.assistant_text.contains(phrase));
}
