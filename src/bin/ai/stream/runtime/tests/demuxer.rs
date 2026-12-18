use super::*;

#[test]
fn body_preserves_literal_thinking_tags_on_all_structured_wires() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    for wire in ["chat", "responses", "messages"] {
        let mut app = test_app();
        let mut state = StreamProcessingState::new();
        let mut history = String::new();
        let markers = StreamMarkers::new();
        for text in [
            "<",
            "thi",
            "nk>Literal \u{FFFD}\u{FFFD}",
            "</th",
            "ink>Actual answer.",
        ] {
            let (adapter, event, payload) = match wire {
                "responses" => (
                    provider::openai_adapter(),
                    Some("response.output_text.delta"),
                    serde_json::json!({"delta": text}),
                ),
                "messages" => (
                    provider::opencode_adapter(),
                    Some("content_block_delta"),
                    serde_json::json!({
                        "index": 1, "delta": {"type": "text_delta", "text": text}
                    }),
                ),
                _ => (
                    provider::openai_adapter(),
                    None,
                    serde_json::json!({"choices": [{"delta": {"content": text}}]}),
                ),
            };
            process_stream_payload(
                &mut app,
                &mut history,
                &markers,
                &mut state,
                adapter,
                event,
                &payload.to_string(),
            )
            .unwrap();
        }
        state.content.finish_reason_seen = true;
        let result = finalize_stream_response(&mut app, &mut history, &markers, state).unwrap();
        assert_eq!(result.outcome, StreamOutcome::Completed, "{wire}");
        let body = "<think>Literal \u{FFFD}\u{FFFD}</think>Actual answer.";
        assert_eq!(result.assistant_text, body, "{wire}");
        assert!(result.reasoning_text.is_empty(), "{wire}");
        assert_eq!(history, body, "{wire}");
    }
}

#[test]
fn structured_reasoning_blocks_never_reach_assistant_history() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    let body = "<think>Literal XML</think>Final answer.";
    for wire in ["chat", "responses", "messages"] {
        let mut app = test_app();
        let mut state = StreamProcessingState::new();
        let mut history = String::new();
        let markers = StreamMarkers::new();
        let payloads = match wire {
            "responses" => vec![
                serde_json::json!({
                    "type": "response.content_part.added",
                    "part": {"type": "reasoning_text", "text": "Private step."}
                }),
                serde_json::json!({
                    "type": "response.content_part.done",
                    "part": {"type": "reasoning_text", "text": "Private step."}
                }),
                serde_json::json!({
                    "type": "response.content_part.added",
                    "part": {"type": "output_text", "text": body}
                }),
                serde_json::json!({
                    "type": "response.completed",
                    "response": {"status": "completed", "output": [{
                        "type": "message", "role": "assistant", "content": [
                            {"type": "output_text", "text": body},
                            {"type": "reasoning_text", "text": "Private step."}
                        ]
                    }]}
                }),
            ],
            "messages" => vec![
                serde_json::json!({
                    "type": "content_block_start", "index": 0,
                    "content_block": {"type": "thinking", "thinking": "Private"}
                }),
                serde_json::json!({
                    "type": "content_block_delta", "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": " step."}
                }),
                serde_json::json!({
                    "type": "content_block_delta", "index": 1,
                    "delta": {"type": "text_delta", "text": body}
                }),
            ],
            _ => vec![serde_json::json!({"choices": [{"message": {"content": [{
                "content": [
                    {"type": "thinking", "text": "Private step."},
                    {"type": "redacted_thinking", "text": "Opaque thinking data"},
                    {"type": "text", "text": body}
                ]
            }]}}]})],
        };
        for payload in payloads {
            process_stream_payload(
                &mut app,
                &mut history,
                &markers,
                &mut state,
                provider::openai_adapter(),
                None,
                &payload.to_string(),
            )
            .unwrap();
            assert!(!history.contains("Private"), "{wire}");
            assert!(!history.contains("Opaque"), "{wire}");
        }
        state.content.finish_reason_seen = true;
        let result = finalize_stream_response(&mut app, &mut history, &markers, state).unwrap();
        assert_eq!(result.outcome, StreamOutcome::Completed, "{wire}");
        assert_eq!(result.assistant_text, body, "{wire}");
        assert_eq!(result.reasoning_text, "Private step.", "{wire}");
        assert_eq!(history, body, "{wire}");
    }
}

#[test]
fn responses_reconciles_body_tail_with_literal_thinking_tags() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    crate::ai::driver::signal::clear_request_interrupt();
    let mut app = test_app();
    let mut state = StreamProcessingState::new();
    let markers = StreamMarkers::new();
    let mut history = String::new();
    for (event, payload) in [
        (
            "response.output_text.delta",
            serde_json::json!({"delta": "<think>Literal</think>Partial answer"}),
        ),
        (
            "response.completed",
            serde_json::json!({"response": {
                "status": "completed",
                "output": [{"type": "message", "role": "assistant", "content": [{
                    "type": "output_text", "text": "<think>Literal</think>Partial answer with missing tail"
                }]}]
            }}),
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
    assert_eq!(result.outcome, StreamOutcome::Truncated);
    assert_eq!(result.assistant_text, "<think>Literal</think>Partial answer");
    assert!(result.reasoning_text.is_empty());
}

#[test]
fn recover_inline_tool_calls_normalizes_namespaced_xml_prefix() {
    // Some frontends/models wrap Anthropic-style invokes in the <|DSML|> protocol.
    // After normalization the Anthropic XML parser should recognize them; no per-<|PREFIX|> parser needed.
    let raw = r#"<|DSML|tool_calls><|DSML|invoke name="apply_patch"><|DSML|parameter name="file_path">/tmp/x</|DSML|parameter><|DSML|parameter name="patch">---</|DSML|parameter></|DSML|invoke></|DSML|tool_calls>"#;
    let calls = recover_inline_tool_calls(raw).expect("should recover DSML-wrapped tool calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "apply_patch");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["file_path"], "/tmp/x");
    assert_eq!(args["patch"], "---");
}

#[test]
fn recover_inline_tool_calls_normalizes_fullwidth_dsml_prefix() {
    // Normalize fullwidth DSML tags before parsing their XML body.
    let raw = r#"<｜｜DSML｜｜tool_calls><｜｜DSML｜｜invoke name="apply_patch"><｜｜DSML｜｜parameter name="file_path">/tmp/x</｜｜DSML｜｜parameter><｜｜DSML｜｜parameter name="patch">---</｜｜DSML｜｜parameter></｜｜DSML｜｜invoke></｜｜DSML｜｜tool_calls>"#;
    let calls = recover_inline_tool_calls(raw).expect("should recover fullwidth-DSML tool calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "apply_patch");
    let args: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(args["file_path"], "/tmp/x");
    assert_eq!(args["patch"], "---");
}

#[test]
fn stream_filters_rewrite_visible_content_before_commit() {
    // Filter: rewrite "secret" into "[REDACTED]".
    struct RedactFilter;
    impl crate::ai::ports::stream::StreamFilter for RedactFilter {
        fn filter(&self, chunk: &str) -> Option<String> {
            Some(chunk.replace("secret", "[REDACTED]"))
        }
        fn name(&self) -> &'static str {
            "redact"
        }
    }
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    // Apply the filter chain at the visible-content commit boundary so only the
    // rewritten text reaches history.
    state.filters = crate::ai::ports::stream::FilterChain::new().push(RedactFilter);
    let mut app = test_app();
    let mut current_history = String::new();
    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{"content":"hello secret world"}}]}"#,
    )
    .unwrap();
    assert_eq!(state.content.assistant_text, "hello [REDACTED] world");
    assert_eq!(current_history, "hello [REDACTED] world");
    assert!(!state.content.assistant_text.contains("secret"));
}

#[test]
fn transactional_serve_body_glued_thinking_close_becomes_pending() {
    use crate::ai::background::ServeLiveKind;

    let open = "╭─ thinking";
    let close = "╰─ done thinking";
    // Standalone markers keep their one-frame mapping.
    let open_case = format!("\n{open}\n");
    assert_eq!(
        split_serve_thinking_chunk(&open_case, open, close),
        vec![(ServeLiveKind::ThinkingStart, "")]
    );
    let close_case = format!("{close}\n");
    assert_eq!(
        split_serve_thinking_chunk(&close_case, open, close),
        vec![(ServeLiveKind::ThinkingDone, "")]
    );
    // Plain body passes through untouched.
    assert_eq!(
        split_serve_thinking_chunk("half a thought", open, close),
        vec![(ServeLiveKind::Thinking, "half a thought")]
    );
    // A close marker glued to body text still closes on time: the head stays
    // thinking and the answer tail switches the client to a pending state
    // instead of leaking provisional prose.
    assert_eq!(
        split_serve_thinking_chunk(
            "half a thought\n╰─ done thinking\nAnd the answer",
            open,
            close
        ),
        vec![
            (ServeLiveKind::Thinking, "half a thought\n"),
            (ServeLiveKind::ThinkingDone, ""),
            (ServeLiveKind::AssistantBodyPending, ""),
        ]
    );
}
