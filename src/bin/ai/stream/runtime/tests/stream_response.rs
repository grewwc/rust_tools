use super::*;

#[test]
fn responses_plaintext_reasoning_captures_done_items_without_visible_text() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    for adapter in [provider::opencode_adapter(), provider::openai_adapter()] {
        for named_events in [true, false] {
            let mut app = test_app();
            let markers = StreamMarkers::new();
            let mut state = StreamProcessingState::new();
            let mut history = String::new();
            let full = serde_json::json!({
                "type":"reasoning", "id":"rs_plaintext", "status":"completed",
                "summary":[], "content":[{"type":"reasoning_text", "text":"Keep the chosen tag."}]
            });
            for (event, item) in [
                (
                    "response.output_item.added",
                    serde_json::json!({
                        "type":"reasoning", "id":"rs_plaintext", "status":"in_progress",
                        "summary":[], "content":[{"type":"reasoning_text", "text":"Keep"}]
                    }),
                ),
                ("response.output_item.done", full.clone()),
                ("response.output_item.done", full.clone()),
            ] {
                process_stream_payload(
                    &mut app,
                    &mut history,
                    &markers,
                    &mut state,
                    adapter,
                    named_events.then_some(event),
                    &serde_json::json!({"type":event, "output_index":0, "item":item}).to_string(),
                )
                .unwrap();
                if event == "response.output_item.added" {
                    assert!(state.content.reasoning_items.is_empty());
                    assert!(state.content.thinking_open);
                }
            }
            let call = serde_json::json!({
                "type":"function_call", "id":"fc_plaintext", "call_id":"call_plaintext",
                "name":"read_fixture", "arguments":"{}", "status":"completed"
            });
            for (event, payload) in [
                (
                    "response.output_item.done",
                    serde_json::json!({"output_index":1, "item":call.clone()}),
                ),
                (
                    "response.completed",
                    serde_json::json!({"response":{"status":"completed", "output":[full.clone(), call]}}),
                ),
            ] {
                let mut payload = payload;
                payload["type"] = serde_json::json!(event);
                process_stream_payload(
                    &mut app,
                    &mut history,
                    &markers,
                    &mut state,
                    adapter,
                    named_events.then_some(event),
                    &payload.to_string(),
                )
                .unwrap();
            }
            assert!(!state.content.thinking_open);
            assert_eq!(state.content.open_output_items, 0);
            assert!(state.content.response_server_text.is_empty());
            let result = finalize_stream_response(&mut app, &mut history, &markers, state).unwrap();
            assert_eq!(result.outcome, StreamOutcome::ToolCall);
            assert_eq!(result.reasoning_items, vec![full]);
            assert_eq!(result.tool_calls.len(), 1);
            assert!(result.assistant_text.is_empty());
        }
    }
}

#[test]
fn plain_completed_stream_returns_full_encrypted_reasoning_items() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut app = test_app();
    app.current_model = crate::ai::model_names::all()
        .iter()
        .find(|entry| entry.reasoning_encrypted_replay)
        .expect("registry must contain an encrypted replay model")
        .key
        .clone();
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut history = String::new();
    let full = serde_json::json!({
        "type":"reasoning", "id":"rs_plain_done", "encrypted_content":"FULL_ENCRYPTED_PAYLOAD", "summary":[]
    });
    for (event, payload) in [
        (
            "response.output_item.added",
            serde_json::json!({
                "output_index":0, "item":{"type":"reasoning", "id":"rs_plain_done", "encrypted_content":"PARTIAL"}
            }),
        ),
        (
            "response.output_item.done",
            serde_json::json!({"output_index":0, "item":full.clone()}),
        ),
        (
            "response.output_text.delta",
            serde_json::json!({"output_index":1, "delta":"plain final answer"}),
        ),
        (
            "response.completed",
            serde_json::json!({
                "response":{"status":"completed", "output":[full.clone(), {
                    "type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"plain final answer"}]
                }]}
            }),
        ),
    ] {
        process_stream_payload(
            &mut app,
            &mut history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            Some(event),
            &payload.to_string(),
        )
        .unwrap();
    }
    let result = finalize_stream_response(&mut app, &mut history, &markers, state).unwrap();
    assert_eq!(result.outcome, StreamOutcome::Completed);
    assert!(result.tool_calls.is_empty());
    assert_eq!(result.assistant_text, "plain final answer");
    assert_eq!(result.reasoning_items, vec![full]);
    assert!(!result.stream_error);
    assert!(!result.truncated_by_length);
}

#[test]
fn hidden_meta_finalization_cancel_preserves_idle_literal_prefix() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    for (input, visible) in [
        ("answer <meta:self", "answer <meta:self"),
        ("answer <", "answer <"),
        ("<meta:self", "<meta:self"),
        ("answer<meta:self_note>secret</meta:self", "answer"),
        ("<function=read_file><meta:self", ""),
        ("<invoke name=\"read_file\"><meta:self", ""),
        ("<execute_command><meta:self", ""),
    ] {
        let mut app = test_app();
        let markers = StreamMarkers::new();
        let mut state = StreamProcessingState::new();
        let mut history = String::new();
        process_stream_payload(
            &mut app,
            &mut history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            Some("response.output_text.delta"),
            &serde_json::json!({"delta": input}).to_string(),
        )
        .unwrap();
        app.cancel_stream
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let result = finalize_stream_response(&mut app, &mut history, &markers, state).unwrap();
        assert_eq!(result.outcome, StreamOutcome::Cancelled);
        assert_eq!(result.assistant_text, visible, "input: {input:?}");
        assert!(result.tool_calls.is_empty());
        assert!(!app.cancel_stream.load(std::sync::atomic::Ordering::Relaxed));
    }

    // Cancellation results intentionally omit self-notes. Check the parser's
    // hidden state separately so a recovered closing prefix cannot leak into body text.
    let mut app = test_app();
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut history = String::new();
    process_stream_payload(
        &mut app,
        &mut history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"answer<meta:self_note>secret</meta:self"}"#,
    )
    .unwrap();
    let deferred =
        flush_inline_markup_normalizer(&mut app, &mut history, &markers, &mut state).unwrap();
    assert!(deferred.is_empty());
    let result = cancelled_stream_result(&mut state);
    assert_eq!(result.assistant_text, "answer");
    assert_eq!(state.content.hidden_meta, "secret</meta:self");
}

#[test]
fn hidden_meta_finalization_preserves_prefix_after_reasoning() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    for end in 1.."<meta:self_note>".len() {
        let input = &"<meta:self_note>"[..end];
        for cancelled in [false, true] {
            let mut app = test_app();
            let markers = StreamMarkers::new();
            let mut state = StreamProcessingState::new();
            let mut history = String::new();
            for (event, delta) in [
                ("response.reasoning_text.delta", "thinking"),
                ("response.output_text.delta", input),
            ] {
                process_stream_payload(
                    &mut app,
                    &mut history,
                    &markers,
                    &mut state,
                    provider::openai_adapter(),
                    Some(event),
                    &serde_json::json!({"delta": delta}).to_string(),
                )
                .unwrap();
            }
            assert!(state.content.thinking_open);
            assert!(state.content.assistant_text.is_empty());
            assert!(history.is_empty());
            state.content.finish_reason_seen = true;
            state.content.finish_reason_value = Some("stop".to_string());
            let result = if cancelled {
                cancelled_stream_result(&mut state)
            } else {
                finalize_stream_response(&mut app, &mut history, &markers, state).unwrap()
            };
            assert_eq!(result.assistant_text, input);
            assert_eq!(result.reasoning_text, "thinking");
            assert!(result.hidden_meta.is_empty());
            assert_eq!(
                result.outcome,
                if cancelled {
                    StreamOutcome::Cancelled
                } else {
                    StreamOutcome::Completed
                }
            );
            if !cancelled {
                assert_eq!(history, input);
            }
        }
    }
}

#[test]
fn hidden_meta_finalization_preserves_unfinished_prefixes() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    for end in 1.."<meta:self_note>".len() {
        let input = format!("answer {}", &"<meta:self_note>"[..end]);
        for cancelled in [false, true] {
            let mut app = test_app();
            let markers = StreamMarkers::new();
            let mut state = StreamProcessingState::new();
            let mut history = String::new();
            process_stream_payload(
                &mut app,
                &mut history,
                &markers,
                &mut state,
                provider::openai_adapter(),
                Some("response.output_text.delta"),
                &serde_json::json!({"delta": input}).to_string(),
            )
            .unwrap();
            state.content.finish_reason_seen = true;
            state.content.finish_reason_value = Some("stop".to_string());
            if cancelled {
                let result = cancelled_stream_result(&mut state);
                assert_eq!(result.outcome, StreamOutcome::Cancelled);
                assert_eq!(result.assistant_text, input);
            } else {
                let result =
                    finalize_stream_response(&mut app, &mut history, &markers, state).unwrap();
                assert_eq!(result.outcome, StreamOutcome::Completed);
                assert_eq!(result.assistant_text, input);
                assert_eq!(history, input);
            }
        }
    }
}

#[test]
fn hidden_meta_finalization_routes_deferred_hidden_tail() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    for (input, visible, hidden) in [
        (
            "answer<meta:self_note>secret</meta:self",
            "answer",
            "secret</meta:self",
        ),
        ("```text\n<meta:self", "```text\n<meta:self", ""),
        ("`<meta:self", "`<meta:self", ""),
    ] {
        let mut app = test_app();
        let markers = StreamMarkers::new();
        let mut state = StreamProcessingState::new();
        let mut history = String::new();
        process_stream_payload(
            &mut app,
            &mut history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            Some("response.output_text.delta"),
            &serde_json::json!({"delta": input}).to_string(),
        )
        .unwrap();
        state.content.finish_reason_seen = true;
        state.content.finish_reason_value = Some("stop".to_string());
        let result = finalize_stream_response(&mut app, &mut history, &markers, state).unwrap();
        assert_eq!(result.assistant_text, visible);
        assert_eq!(result.hidden_meta, hidden);
        assert_eq!(history, visible);
    }
}

#[test]
fn hidden_meta_prefix_flush_does_not_release_active_tool_bodies() {
    let mut state = StreamProcessingState::new();
    let (cleaned, _) = state
        .content
        .anthropic_tool_call_streamer
        .push("<invoke name=\"read_file\"><meta:self");
    assert!(cleaned.is_empty());
    flush_inline_markup_normalizer_on_cancel(&mut state);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.is_empty());

    let mut state = StreamProcessingState::new();
    let (cleaned, _) = state
        .content
        .hermes_tool_call_streamer
        .push("<function=read_file><meta:self");
    assert!(cleaned.is_empty());
    flush_inline_markup_normalizer_on_cancel(&mut state);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.is_empty());

    let mut state = StreamProcessingState::new();
    let (cleaned, _) = state
        .content
        .bare_xml_tool_call_streamer
        .push("<execute_command><meta:self");
    assert!(cleaned.is_empty());
    flush_inline_markup_normalizer_on_cancel(&mut state);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.hidden_meta.is_empty());
}

#[test]
fn stream_response_discards_valid_tools_on_any_explicit_truncation_signal() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();

    for (finish_reason, incomplete, malformed) in [
        (Some("stop"), false, true),
        (Some("length"), false, false),
        (None, true, false),
        (Some("length"), true, false),
    ] {
        let mut app = test_app();
        let markers = StreamMarkers::new();
        let mut state = StreamProcessingState::new();
        let mut current_history = String::new();
        state.content.assistant_text = "partial output".to_string();
        state.content.finish_reason_seen = finish_reason.is_some();
        state.content.finish_reason_value = finish_reason.map(str::to_string);
        state.content.response_incomplete = incomplete;
        state.content.tool_calls_map.insert(
            0,
            ToolCallBuilder {
                id: "call-valid".to_string(),
                tool_type: "function".to_string(),
                function_name: "run_shell".to_string(),
                arguments: r#"{"command":"pwd"}"#.to_string(),
                ..Default::default()
            },
        );
        if malformed {
            state.content.tool_calls_map.insert(
                1,
                ToolCallBuilder {
                    id: "call-cut".to_string(),
                    tool_type: "function".to_string(),
                    function_name: "write_file".to_string(),
                    arguments: r#"{"path":"/tmp/x","content":"aaa"#.to_string(),
                    ..Default::default()
                },
            );
        }

        let result =
            finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

        assert_eq!(result.outcome, StreamOutcome::Truncated);
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.assistant_text, "partial output");
        assert_eq!(result.truncated_by_length, finish_reason == Some("length"));
        assert_eq!(result.dropped_malformed_tool_call, malformed);
        assert!(!result.stream_error);
    }
}

#[test]
fn chat_stream_only_dispatches_confirmed_tools_and_rejects_filtered_output() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    let call = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_A","function":{"name":"read_fixture","arguments":"{}"}}]}}]}"#;
    let inline =
        r#"{"choices":[{"delta":{"content":"{\"name\":\"read_fixture\",\"arguments\":{}}"}}]}"#;
    let filtered = r#"{"choices":[{"finish_reason":"content_filter"}]}"#;
    let stop = r#"{"choices":[{"finish_reason":"stop"}]}"#;
    let run_with_log = |events: &[&str], verbose| {
        let mut app = test_app();
        let mut state = StreamProcessingState::new();
        state.wire_log.arm_with_verbosity("chat-fixture", verbose);
        let markers = StreamMarkers::new();
        let mut history = String::new();
        for payload in events {
            process_stream_payload(
                &mut app,
                &mut history,
                &markers,
                &mut state,
                provider::openai_adapter(),
                None,
                payload,
            )
            .unwrap();
        }
        finalize_stream_response(&mut app, &mut history, &markers, state)
    };
    let run = |events: &[&str]| run_with_log(events, false);
    for payload in [call, inline] {
        let incomplete = run(&[payload]).unwrap();
        assert_eq!(incomplete.outcome, StreamOutcome::Truncated);
        assert!(incomplete.tool_calls.is_empty());
        let done = run(&[payload, "[DONE]"]).unwrap();
        assert_eq!(done.outcome, StreamOutcome::ToolCall);
        assert_eq!(done.tool_calls.len(), 1);
        let err = run(&[payload, filtered, stop, "[DONE]"]).unwrap_err();
        assert!(err.to_string().contains("content_filter"));
    }
    let refusal = r#"{"choices":[{"delta":{"refusal":"declined"}}]}"#;
    let result = run(&[refusal, stop]).unwrap();
    assert_eq!(result.outcome, StreamOutcome::Completed);
    assert_eq!(result.assistant_text, "declined");
    assert!(run(&[refusal, filtered, "[DONE]"]).is_err());

    // Each finalized attempt leaves one classification regardless of verbose capture.
    let root = std::env::temp_dir().join(format!("chat-filter-{}", uuid::Uuid::new_v4()));
    let mut app = test_app();
    app.config.history_file = root.join("history.sqlite");
    app.session_id = "filter-fixture".into();
    let assets = crate::ai::history::SessionStore::new(&app.config.history_file)
        .session_assets_dir(&app.session_id);
    let ctx = runtime_ctx::DriverContext::new(
        app,
        Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new())),
        Arc::new(Vec::new()),
        Arc::new(Vec::new()),
    );
    runtime_ctx::DRIVER_CTX.sync_scope(ctx, || {
        assert!(
            run(&[refusal, stop, filtered, "[DONE]"])
                .unwrap_err()
                .to_string()
                .contains("content_filter")
        );
        for verbose in [false, true] {
            let result = run_with_log(&[refusal, stop], verbose).unwrap();
            assert_eq!(result.outcome, StreamOutcome::Completed);
            assert_eq!(assets.join("stream_wire.log").exists(), verbose);
        }
    });
    let lines = std::fs::read_to_string(assets.join("stream_outcomes.jsonl")).unwrap();
    let records: Vec<serde_json::Value> = lines
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 3);
    assert_eq!(
        records[0]["client"],
        serde_json::json!({"outcome":"provider_error", "finish_reason":"content_filter", "tool_calls":0})
    );
    let completed =
        serde_json::json!({"outcome":"completed", "finish_reason":"stop", "tool_calls":0});
    assert_eq!(records[1]["client"], completed);
    for key in ["outcome", "finish_reason", "tool_calls"] {
        assert_eq!(records[2]["client"][key], completed[key]);
    }
    assert_eq!(records[2]["client"]["assistant_chars"], "declined".len());
    assert!(!lines.contains("declined"));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn stream_end_flush_restores_unclosed_bare_xml_candidate() {
    let mut app = test_app();
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut current_history = String::new();
    let input = "before\n`/use x\\n<task>after";

    let (cleaned, events) = state.content.bare_xml_tool_call_streamer.push(input);
    assert!(events.is_empty());
    state.content.assistant_text.push_str(&cleaned);
    state.content.finish_reason_seen = true;
    state.content.finish_reason_value = Some("stop".to_string());
    current_history.push_str(&cleaned);

    let result = finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

    assert_eq!(result.outcome, StreamOutcome::Completed);
    assert_eq!(result.assistant_text, input);
    assert_eq!(current_history, input);
    assert!(result.tool_calls.is_empty());
}

#[test]
fn stream_end_cancel_does_not_publish_unclosed_bare_xml_candidate() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();

    let mut app = test_app();
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    let mut current_history = String::new();
    let input = "before\n`/use x\\n<task>after";

    let (cleaned, events) = state.content.bare_xml_tool_call_streamer.push(input);
    assert!(events.is_empty());
    state.content.assistant_text.push_str(&cleaned);
    current_history.push_str(&cleaned);
    app.cancel_stream
        .store(true, std::sync::atomic::Ordering::Relaxed);

    let result = finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

    assert_eq!(result.outcome, StreamOutcome::Cancelled);
    assert_eq!(result.assistant_text, cleaned);
    assert_eq!(current_history, cleaned);
    assert!(result.tool_calls.is_empty());
    assert!(!app.cancel_stream.load(std::sync::atomic::Ordering::Relaxed));
    crate::ai::driver::signal::clear_request_interrupt();
}

#[test]
fn stream_response_does_not_recover_inline_tools_from_incomplete_output() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    let inline_call = r#"{"name":"read_file","arguments":{"path":"/tmp/x"}}"#;
    for finish_reason in [Some("length"), None] {
        let mut app = test_app();
        let markers = StreamMarkers::new();
        let mut state = StreamProcessingState::new();
        let mut current_history = String::new();
        state.content.assistant_text = inline_call.to_string();
        state.content.finish_reason_seen = finish_reason.is_some();
        state.content.finish_reason_value = finish_reason.map(str::to_string);
        state.content.response_incomplete = finish_reason.is_none();

        let result =
            finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

        assert_eq!(result.outcome, StreamOutcome::Truncated);
        assert!(result.tool_calls.is_empty());
        assert_eq!(result.assistant_text, inline_call);
    }
}

#[tokio::test]
async fn stream_response_decode_error_fallback_always_retries_and_discards_tools() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    for tool_arguments in [None, Some(r#"{"command":"pwd"}"#), Some(r#"{"command":"#)] {
        let mut app = test_app();
        let markers = StreamMarkers::new();
        let mut state = StreamProcessingState::new();
        state.framing.decode_error_count = MAX_DECODE_ERRORS;
        state.content.assistant_text = "partial output".to_string();
        state.content.reasoning_text = "partial reasoning".to_string();
        state.content.finish_reason_seen = true;
        state.content.finish_reason_value = Some("stop".to_string());
        if let Some(arguments) = tool_arguments {
            state.content.tool_calls_map.insert(
                0,
                ToolCallBuilder {
                    id: "call-unconfirmed".to_string(),
                    tool_type: "function".to_string(),
                    function_name: "run_shell".to_string(),
                    arguments: arguments.to_string(),
                    ..Default::default()
                },
            );
        }

        let result = handle_stream_decode_error(&mut app, &markers, &mut state, "read failed")
            .await
            .expect(
                "exceeding the consecutive read-error threshold must return a retryable result",
            );

        assert_eq!(result.outcome, StreamOutcome::Truncated);
        assert!(result.stream_error);
        assert!(result.tool_calls.is_empty());
        assert!(state.content.tool_calls_map.is_empty());
        assert_eq!(result.assistant_text, "partial output");
        assert_eq!(result.reasoning_text, "partial reasoning");
        assert!(result.skip_response_drain);
        assert!(!result.truncated_by_length);
        assert_eq!(state.framing.decode_error_count, MAX_DECODE_ERRORS + 1);
    }
}

#[tokio::test]
async fn stream_response_returns_after_finish_reason_without_eof() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        )
        .unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(2));
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/chat"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("stream_response should return after the configured finish_reason grace window")
    .unwrap();

    assert_eq!(result.outcome, StreamOutcome::Completed);
    assert_eq!(result.assistant_text, "hello");
    assert_eq!(current_history, "hello");
    assert!(result.skip_response_drain);

    drop(response);
    let _ = done_tx.send(());
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[tokio::test]
async fn stream_response_marks_length_finish_reason_with_visible_text_as_truncated() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
        // Visible text present but the server truncated at the output cap: finish_reason=length.
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial output\"}}]}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
        )
        .unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(2));
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/chat"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("stream_response should return after finish_reason grace window")
    .unwrap();

    // An explicit output-cap stop must retry even when the response already contains visible text.
    assert_eq!(result.outcome, StreamOutcome::Truncated);
    assert_eq!(result.assistant_text, "partial output");
    assert!(result.truncated_by_length);
    assert!(!result.stream_error);

    drop(response);
    let _ = done_tx.send(());
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[tokio::test]
async fn stream_response_escalates_provider_incomplete_with_visible_text() {
    // Silent-stop regression: the provider stopped the model at the output cap while the visible
    // body already contained text (typically an announcement such as "starting the code change").
    // Reading that as Completed ends the turn with the work never started, so the provider's own
    // incomplete declaration must escalate to the retryable truncation path instead.
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"content\":\"starting the code change\"}}]}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":5,\"output_tokens\":9}}}\n\n",
        )
        .unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(2));
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/responses"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("stream_response should return after finish_reason grace window")
    .unwrap();

    assert_eq!(result.outcome, StreamOutcome::Truncated);
    assert_eq!(result.assistant_text, "starting the code change");
    assert!(result.truncated_by_length);
    assert!(!result.stream_error);

    drop(response);
    let _ = done_tx.send(());
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[tokio::test]
async fn stream_response_retries_unattributed_provider_incomplete() {
    // The gateway kept the non-`completed` status but dropped the reason (real shape on this wire:
    // `incomplete_details` present but null). The stop is still the provider's own declaration, and
    // because nothing named it as a policy stop the turn must stay retryable instead of ending as a
    // terminal stream error that discards the partial body. The server also holds the socket open
    // after the declaration: a provider-declared end must stop at its own marker instead of letting
    // the idle timer report the stop as a stream failure.
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"content\":\"starting the code change\"}}]}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":9}}}\n\n",
        )
        .unwrap();
        // Hold the socket well past the client-side timeout: returning early can then only come from
        // the declared stop's grace window, never from the connection closing.
        let _ = done_rx.recv_timeout(Duration::from_secs(10));
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/responses"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("a declared stop must end at the grace window, not wait for the socket to close")
    .unwrap();

    assert_eq!(result.outcome, StreamOutcome::Truncated);
    assert_eq!(result.assistant_text, "starting the code change");
    assert!(!result.truncated_by_length);
    assert!(!result.stream_error);

    drop(response);
    let _ = done_tx.send(());
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[tokio::test]
async fn stream_response_keeps_tool_call_delivered_before_provider_completed() {
    // The server holds the socket open after `response.completed`. The provider declared the
    // response finished, so the runtime must end at that marker (grace window) instead of waiting
    // for the close: waiting would let the idle timer cut the stream and drop the tool call that
    // was already delivered in full.
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
        write_http_chunk(
            &mut stream,
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"in_progress\",\"name\":\"run_shell\",\"call_id\":\"call_1\",\"arguments\":\"\"}}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":2,\"item_id\":\"fc_1\",\"delta\":\"{\\\"command\\\":\\\"ls\\\"}\"}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"output_index\":2,\"item_id\":\"fc_1\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\",\"name\":\"run_shell\"}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"status\":\"completed\",\"name\":\"run_shell\",\"call_id\":\"call_1\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"error\":null,\"incomplete_details\":null,\"usage\":{\"input_tokens\":40,\"output_tokens\":12,\"total_tokens\":52}}}\n\n",
        )
        .unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(2));
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/responses"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("a provider-declared completion must end the stream without waiting for the socket")
    .unwrap();

    assert_eq!(result.outcome, StreamOutcome::ToolCall);
    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(result.tool_calls[0].function.name, "run_shell");
    assert!(!result.stream_error);

    drop(response);
    let _ = done_tx.send(());
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[tokio::test]
async fn stream_response_marks_reasoning_only_early_stop_as_truncated() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
        // Only reasoning was emitted, no visible content was ever produced, no finish_reason was ever
        // sent, and then the connection closes outright (early EOF) — simulating the early-stop of GLM-style
        // enable_thinking models cut off mid chain-of-thought.
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Hmm\"}}]}\n\n",
        )
        .unwrap();
        // Close the chunked body (0-size chunk) then drop the stream to produce an EOF.
        let _ = stream.write_all(b"0\r\n\r\n");
        let _ = stream.flush();
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/chat"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("stream_response should return promptly on reasoning-only early stop")
    .unwrap();

    // Key assertion: an early stop with only reasoning, no visible text and no finish_reason must
    // escalate to Truncated so the upper layer retries with a downgraded model / thinking off, not silently Completed.
    assert_eq!(result.outcome, StreamOutcome::Truncated);
    assert!(result.assistant_text.trim().is_empty());
    assert_eq!(result.reasoning_text, "Hmm");
    assert!(!result.truncated_by_length);
    assert!(!result.stream_error);

    drop(response);
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[tokio::test]
async fn stream_response_stops_corrupted_reasoning_before_visible_output() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
            )
            .unwrap();
        // Screenshot-shaped corruption: leaked special-token placeholders and
        // replacement characters arrive on the reasoning channel before any
        // visible text or tool call.
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"< | box | > < /box > < | place__holder__no__114 | > \\ufffd\\ufffd\"}}]}\n\n",
        )
        .unwrap();
        let _ = stream.write_all(b"0\r\n\r\n");
        let _ = stream.flush();
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/chat"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("corrupted reasoning must stop the stream promptly")
    .unwrap();

    assert_eq!(result.outcome, StreamOutcome::Truncated);
    assert_eq!(
        result.finish_reason_value.as_deref(),
        Some("corrupted_reasoning")
    );
    assert!(result.assistant_text.trim().is_empty());
    assert!(!result.stream_error);
    // The partial reasoning stays only in this diagnostic result; the turn
    // loop discards it and injects the corrective retry note.
    assert!(result.reasoning_text.contains("place__holder__no__114"));

    drop(response);
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[tokio::test]
async fn stream_response_keeps_reading_delayed_chunks_after_finish_reason() {
    let _signal_guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request_buf = [0u8; 1024];
        let _ = stream.read(&mut request_buf);
        stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
                )
                .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
        )
        .unwrap();
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(300));
        write_http_chunk(
            &mut stream,
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
        )
        .unwrap();
        write_http_chunk(&mut stream, "data: [DONE]\n\n").unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(2));
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut response = client
        .post(format!("http://{addr}/chat"))
        .send()
        .await
        .unwrap();
    let mut app = test_app();
    init_os_tools_globals(app.os.clone());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut current_history = String::new();

    let result = tokio::time::timeout(
        Duration::from_secs(2),
        stream_response(&mut app, &mut response, &mut current_history, None, &mut false),
    )
    .await
    .expect("stream_response should keep reading delayed chunks after finish_reason")
    .unwrap();

    assert_eq!(result.outcome, StreamOutcome::Completed);
    assert_eq!(result.assistant_text, "hello world");
    assert_eq!(current_history, "hello world");
    assert!(result.skip_response_drain);

    drop(response);
    let _ = done_tx.send(());
    server.join().unwrap();
    crate::ai::driver::signal::clear_request_interrupt();
    if let Ok(mut guard) = GLOBAL_OS.lock() {
        *guard = None;
    }
}

#[test]
fn responses_adapter_only_dispatches_confirmed_calls_and_keeps_the_call_id() {
    use serde_json::json;
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let item = json!({"type":"function_call","id":"fc_item","call_id":"call_real","name":"read_fixture","arguments":""});
    let added = json!({"type":"response.output_item.added","output_index":0,"item":item});
    let delta = json!({"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_item","delta":"{}"});
    let done = json!({"type":"response.function_call_arguments.done","output_index":0,"item_id":"fc_item","arguments":"{}"});
    let complete = json!({"type":"response.completed","response":{"status":"completed"}});
    let mut final_item = item.clone();
    final_item["arguments"] = json!("{}");
    for named in [false, true] {
        let run = |events: &[serde_json::Value]| {
            let mut app = test_app();
            let markers = StreamMarkers::new();
            let mut state = StreamProcessingState::new();
            let mut history = String::new();
            for event in events {
                process_stream_payload(
                    &mut app,
                    &mut history,
                    &markers,
                    &mut state,
                    provider::opencode_adapter(),
                    if named { event["type"].as_str() } else { None },
                    &event.to_string(),
                )
                .unwrap();
            }
            finalize_stream_response(&mut app, &mut history, &markers, state).unwrap()
        };
        for events in [
            vec![added.clone()],
            vec![added.clone(), delta.clone()],
            vec![added.clone(), complete.clone()],
            vec![added.clone(), delta.clone(), done.clone()],
            vec![
                added.clone(),
                delta.clone(),
                json!({"type":"response.function_call_arguments.done", "output_index":0}),
                complete.clone(),
            ],
            vec![
                json!({"type":"response.completed","output":[{"type":"function_call","call_id":"call_real","name":"read_fixture","arguments":"{}","status":"incomplete"}]}),
            ],
        ] {
            let result = run(&events);
            assert_eq!(result.outcome, StreamOutcome::Truncated);
            assert!(result.tool_calls.is_empty());
        }
        for events in [
            vec![added.clone(), delta.clone(), done.clone(), complete.clone()],
            vec![
                added.clone(),
                json!({"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_item","delta":"{\"key\":\"λ\"}"}),
                done.clone(),
                complete.clone(),
            ],
            vec![json!({"type":"response.completed","response":{"output":[final_item]}})],
        ] {
            let result = run(&events);
            assert_eq!(result.outcome, StreamOutcome::ToolCall);
            assert_eq!(result.tool_calls.len(), 1);
            assert_eq!(result.tool_calls[0].id, "call_real");
            assert_eq!(result.tool_calls[0].function.arguments, "{}");
        }
        let completed = json!({"type":"response.completed","response":{"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}]}});
        for events in [
            vec![
                json!({"type":"response.output_text.delta","delta":"hello"}),
                complete.clone(),
            ],
            vec![completed],
        ] {
            let result = run(&events);
            assert_eq!(result.outcome, StreamOutcome::Completed);
            assert_eq!(result.assistant_text, "hello");
        }
    }
}

#[test]
fn responses_terminal_output_must_not_drop_streamed_calls() {
    use serde_json::{Value, json};

    fn streamed_call(index: u64, call_id: &str) -> Vec<Value> {
        vec![
            json!({
                "type": "response.output_item.added",
                "output_index": index,
                "item": {
                    "id": format!("fc_{call_id}"),
                    "type": "function_call",
                    "status": "in_progress",
                    "name": "read_fixture",
                    "call_id": call_id,
                    "arguments": ""
                }
            }),
            json!({
                "type": "response.function_call_arguments.done",
                "output_index": index,
                "item_id": format!("fc_{call_id}"),
                "arguments": "{}"
            }),
        ]
    }

    fn terminal_call(call_id: &str) -> Value {
        json!({
            "id": format!("fc_{call_id}"),
            "type": "function_call",
            "status": "completed",
            "name": "read_fixture",
            "call_id": call_id,
            "arguments": "{}"
        })
    }

    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for named in [false, true] {
        let run = |events: &[Value]| {
            let mut app = test_app();
            let markers = StreamMarkers::new();
            let mut state = StreamProcessingState::new();
            let mut history = String::new();
            for event in events {
                process_stream_payload(
                    &mut app,
                    &mut history,
                    &markers,
                    &mut state,
                    provider::opencode_adapter(),
                    if named { event["type"].as_str() } else { None },
                    &event.to_string(),
                )
                .unwrap();
            }
            finalize_stream_response(&mut app, &mut history, &markers, state).unwrap()
        };

        let mut empty_output = streamed_call(0, "call_a");
        empty_output.push(json!({
            "type": "response.completed",
            "response": {"status": "completed", "output": []}
        }));
        let result = run(&empty_output);
        assert_eq!(
            result.outcome,
            StreamOutcome::Truncated,
            "named={named}: an empty terminal output array must not erase a streamed call"
        );
        assert!(result.tool_calls.is_empty());

        let mut partial_output = streamed_call(0, "call_a");
        partial_output.extend(streamed_call(1, "call_b"));
        partial_output.push(json!({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [terminal_call("call_a")]
            }
        }));
        let result = run(&partial_output);
        assert_eq!(
            result.outcome,
            StreamOutcome::Truncated,
            "named={named}: a partial terminal output array must not silently drop a call"
        );
        assert!(result.tool_calls.is_empty());

        let mut full_output = streamed_call(0, "call_a");
        full_output.extend(streamed_call(1, "call_b"));
        full_output.push(json!({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [terminal_call("call_a"), terminal_call("call_b")]
            }
        }));
        let result = run(&full_output);
        assert_eq!(
            result.outcome,
            StreamOutcome::ToolCall,
            "named={named}: a complete terminal snapshot remains authoritative"
        );
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].id, "call_a");
        assert_eq!(result.tool_calls[1].id, "call_b");
    }
}
