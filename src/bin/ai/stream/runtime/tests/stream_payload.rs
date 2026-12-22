use super::*;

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
fn literal_think_close_tags_remain_visible_content() {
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
        r#"{"choices":[{"delta":{"reasoning_content":"provider reasoning","content":"text before `</think>` includes a literal tag\nand ends with </think>"}}]}"#,
    )
    .unwrap();

    let expected = "text before `</think>` includes a literal tag\nand ends with </think>";
    assert_eq!(state.content.assistant_text, expected);
    assert_eq!(current_history, expected);
    assert_eq!(state.content.reasoning_text, "provider reasoning");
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
