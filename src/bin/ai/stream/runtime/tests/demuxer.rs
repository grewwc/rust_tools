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

/// Armed content demuxing routes text before `</think>` to reasoning and commits
/// only the following answer to assistant text.
#[test]
fn armed_demuxer_splits_leaked_reasoning_from_visible_content() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    // The chain of thought arrives across multiple content chunks, with `</think>` split at a chunk boundary.
    for (payload, delivers_answer) in [
        (
            r#"{"choices":[{"delta":{"content":"Let me consolidate. "}}]}"#,
            false,
        ),
        (
            r#"{"choices":[{"delta":{"content":"I have enough evidence.</thi"}}]}"#,
            false,
        ),
        (
            r#"{"choices":[{"delta":{"content":"nk>## 结论\n不是 bug。"}}]}"#,
            true,
        ),
    ] {
        let reasoning_before = state.content.reasoning_activity_milli_tokens();
        let assistant_len_before = state.content.assistant_text.len();
        let outcome = process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            payload,
        )
        .unwrap();
        let reasoning_milli = state.content.reasoning_activity_milli_tokens();
        let deliverable = note_deliverable_progress(&mut state, assistant_len_before, 0);
        assert_eq!(deliverable, delivers_answer);
        assert_eq!(outcome.non_reasoning_progress, delivers_answer);
        assert_eq!(
            should_extend_watchdog(
                outcome.meaningful_progress,
                outcome.non_reasoning_progress,
                deliverable,
                reasoning_milli > reasoning_before,
                assistant_len_before,
                state.content.assistant_text.len(),
                false,
                reasoning_milli,
                Duration::from_secs(30),
            ),
            delivers_answer,
        );
    }

    // The real answer after `</think>` is the only visible body; the chain of thought must not leak into assistant_text.
    assert_eq!(state.content.assistant_text, "## 结论\n不是 bug。");
    assert!(!state.content.assistant_text.contains("Let me consolidate"));
    assert!(!state.content.assistant_text.contains("</think>"));
    // The leaked reasoning is split back into the reasoning channel.
    assert!(
        state
            .content
            .reasoning_text
            .contains("Let me consolidate. I have enough evidence.")
    );
}

#[test]
fn demuxer_buffered_content_counts_as_stream_progress() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();
    let reasoning_before = state.content.reasoning_activity_milli_tokens();

    let outcome = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{"content":"long reasoning without close yet"}}]}"#,
    )
    .unwrap();

    assert!(outcome.meaningful_progress);
    assert!(state.content.assistant_text.is_empty());
    assert!(state.content.reasoning_text.is_empty());

    let reasoning_activity = state.content.reasoning_activity_milli_tokens() - reasoning_before;
    let extends_watchdog = |elapsed| {
        should_extend_watchdog(
            outcome.meaningful_progress,
            outcome.non_reasoning_progress,
            false,
            reasoning_activity > 0,
            0,
            state.content.assistant_text.len(),
            false,
            reasoning_activity,
            elapsed,
        )
    };
    assert!(!extends_watchdog(Duration::from_secs(30)));
    assert!(extends_watchdog(Duration::from_secs(1)));
    assert!(!outcome.non_reasoning_progress);
}

#[test]
fn mirrored_cjk_trickle_does_not_extend_watchdog() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    for (index, text) in ["思", "思", "考"].into_iter().enumerate() {
        let payload = format!(
            r#"{{"choices":[{{"delta":{{"content":"{text}","reasoning_content":"{text}"}}}}]}}"#
        );
        let before = state.content.reasoning_activity_milli_tokens();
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
        let activity = state.content.reasoning_activity_milli_tokens();
        assert!(!should_extend_watchdog(
            outcome.meaningful_progress,
            outcome.non_reasoning_progress,
            false,
            activity > before,
            0,
            state.content.assistant_text.len(),
            false,
            activity,
            Duration::from_millis(1_500 * (index as u64 + 1)),
        ));
        assert_eq!(activity - before, 1_000);
    }
}

#[test]
fn demuxer_split_close_tag_does_not_add_reasoning_activity() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    for (payload, has_new_reasoning) in [
        (r#"{"choices":[{"delta":{"content":"思考"}}]}"#, true),
        (r#"{"choices":[{"delta":{"content":"</thi"}}]}"#, false),
        (r#"{"choices":[{"delta":{"content":"nk>"}}]}"#, false),
    ] {
        let outcome = process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            payload,
        )
        .unwrap();
        assert_eq!(outcome.meaningful_progress, has_new_reasoning);
        assert!(!outcome.non_reasoning_progress);
        assert_eq!(state.content.reasoning_activity_milli_tokens(), 2_000);
    }
    assert_eq!(state.content.reasoning_text, "思考");
    assert!(state.content.assistant_text.is_empty());
}

#[test]
fn demuxer_flush_without_close_tag_commits_visible_content() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{"content":"visible fallback without close"}}]}"#,
    )
    .unwrap();
    assert!(state.content.assistant_text.is_empty());

    let result = finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();

    assert_eq!(result.assistant_text, "visible fallback without close");
    assert_eq!(current_history, "visible fallback without close");
}

#[test]
fn demuxer_mirrored_unclosed_reasoning_stays_out_of_body() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    for text in ["思", "思", "考"] {
        let payload = serde_json::json!({
            "choices": [{"delta": {"content": text, "reasoning_content": text}}]
        })
        .to_string();
        process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            &payload,
        )
        .unwrap();
    }
    assert_eq!(state.content.reasoning_text, "思思考");
    assert_eq!(state.content.reasoning_activity_milli_tokens(), 3_000);
    assert!(state.content.assistant_text.is_empty());
    let result = finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();
    assert_eq!(result.reasoning_text, "思思考");
    assert!(result.assistant_text.is_empty());
    assert!(current_history.is_empty());
}

#[test]
fn demuxer_mirrored_reasoning_close_does_not_duplicate_history() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();
    for payload in [
        r#"{"choices":[{"delta":{"content":"思","reasoning_content":"思"}}]}"#,
        r#"{"choices":[{"delta":{"content":"考</think>answer","reasoning_content":"考"}}]}"#,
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
    assert_eq!(state.content.reasoning_text, "思考");
    assert_eq!(state.content.reasoning_activity_milli_tokens(), 2_000);
    assert_eq!(state.content.assistant_text, "answer");
    assert_eq!(current_history, "answer");
}

#[test]
fn demuxer_distinct_reasoning_and_capture_count_separately() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    process_stream_payload(
        &mut app,
        &mut String::new(),
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{"content":"甲","reasoning_content":"乙"}}]}"#,
    )
    .unwrap();
    assert_eq!(state.content.reasoning_text, "乙");
    assert_eq!(state.content.reasoning_activity_milli_tokens(), 2_000);
}

#[test]
fn demuxer_fallback_strips_self_note_before_body_commit() {
    for text in [
        "before<meta:self_note></meta:self_note>after",
        "before<meta:self_note>private</meta:self_note>after",
        "before<meta:self_note>private",
    ] {
        let markers = StreamMarkers::new();
        let mut state = StreamProcessingState::new();
        state.content.content_think_demuxer.arm();
        let mut app = test_app();
        let mut current_history = String::new();
        let payload = serde_json::json!({"choices": [{"delta": {"content": text}}]}).to_string();
        process_stream_payload(
            &mut app,
            &mut current_history,
            &markers,
            &mut state,
            provider::openai_adapter(),
            None,
            &payload,
        )
        .unwrap();
        let result =
            finalize_stream_response(&mut app, &mut current_history, &markers, state).unwrap();
        let expected = if text.ends_with("private") {
            "before"
        } else {
            "beforeafter"
        };
        assert_eq!(result.assistant_text, expected);
        assert_eq!(current_history, expected);
        assert!(!result.assistant_text.contains("meta:self_note"));
        assert!(!result.assistant_text.contains("private"));
    }
}

#[test]
fn demuxer_cancelled_fallback_strips_self_note() {
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    state
        .content
        .content_think_demuxer
        .push("before<meta:self_note>private</meta:self_note>after");
    let result = cancelled_stream_result(&mut state);
    assert_eq!(result.assistant_text, "beforeafter");
}

#[test]
fn replayed_content_part_after_demux_close_does_not_replay_reasoning_prefix() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{"content":"reasoning</think>answer"}}]}"#,
    )
    .unwrap();
    assert_eq!(state.content.assistant_text, "answer");

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.content_part.added"),
        r#"{"part":{"type":"output_text","text":"reasoning</think>answer"}}"#,
    )
    .unwrap();

    assert_eq!(state.content.assistant_text, "answer");
    assert_eq!(current_history, "answer");
    assert_eq!(state.content.reasoning_text, "reasoning");
}

#[test]
fn output_text_snapshot_after_demux_close_does_not_replay_reasoning_prefix() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"reasoning</think>answer"}"#,
    )
    .unwrap();
    assert_eq!(state.content.assistant_text, "answer");

    let snapshot = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.done"),
        r#"{"text":"reasoning</think>answer"}"#,
    )
    .unwrap();

    assert!(!snapshot.meaningful_progress);
    assert_eq!(state.content.assistant_text, "answer");
    assert_eq!(current_history, "answer");
    assert_eq!(state.content.reasoning_text, "reasoning");
}

#[test]
fn output_text_snapshot_can_finish_a_partially_streamed_demux_capture() {
    let markers = StreamMarkers::new();
    let mut state = StreamProcessingState::new();
    state.content.content_think_demuxer.arm();
    let mut app = test_app();
    let mut current_history = String::new();

    process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.delta"),
        r#"{"delta":"reasoning"}"#,
    )
    .unwrap();
    assert!(state.content.assistant_text.is_empty());
    let buffered_activity = state.content.reasoning_activity_milli_tokens();

    let snapshot = process_stream_payload(
        &mut app,
        &mut current_history,
        &markers,
        &mut state,
        provider::openai_adapter(),
        Some("response.output_text.done"),
        r#"{"text":"reasoning</think>answer"}"#,
    )
    .unwrap();

    assert!(snapshot.meaningful_progress);
    assert_eq!(state.content.assistant_text, "answer");
    assert_eq!(current_history, "answer");
    assert_eq!(state.content.reasoning_text, "reasoning");
    assert_eq!(
        state.content.reasoning_activity_milli_tokens(),
        buffered_activity
    );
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

// Test body not yet wired to a #[test] harness; parent decision pending.
#[cfg_attr(test, allow(dead_code))]
fn unarmed_demuxer_leaves_content_untouched() {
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
        r#"{"choices":[{"delta":{"content":"see </think> literal"}}]}"#,
    )
    .unwrap();

    assert_eq!(state.content.assistant_text, "see </think> literal");
    assert!(state.content.reasoning_text.is_empty());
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
