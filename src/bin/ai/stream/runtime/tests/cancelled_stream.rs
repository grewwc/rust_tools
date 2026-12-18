use super::*;

#[test]
fn cancelled_stream_result_finalizes_active_thinking_fold() {
    // Cancellation must reset the active fold so a later turn cannot reuse its partial window.
    let mut state = StreamProcessingState::new();
    {
        let fold = &mut state.render.thinking_fold;
        fold.active = true;
        fold.max_visible_lines = 2;
        fold.total_lines = 1;
        fold.recent_lines.push_back("partial".to_string());
        fold.window_rows = 2;
    }
    state.content.assistant_text = "partial body".to_string();
    state.content.reasoning_text = "partial reasoning".to_string();

    let result = cancelled_stream_result(&mut state);

    assert!(matches!(result.outcome, StreamOutcome::Cancelled));
    assert!(result.skip_response_drain);
    assert_eq!(result.assistant_text, "partial body");
    assert_eq!(result.reasoning_text, "partial reasoning");
    assert!(!state.render.thinking_fold.active);
    assert_eq!(state.render.thinking_fold.window_rows, 0);
    assert!(state.render.thinking_fold.recent_lines.is_empty());
}

#[test]
fn cancelled_stream_result_preserves_literal_thinking_tags() {
    let mut app = test_app();
    let mut state = StreamProcessingState::new();
    process_stream_payload(
        &mut app,
        &mut String::new(),
        &StreamMarkers::new(),
        &mut state,
        provider::openai_adapter(),
        None,
        r#"{"choices":[{"delta":{"content":"<think>unfinished reply"}}]}"#,
    )
    .unwrap();

    let result = cancelled_stream_result(&mut state);

    assert_eq!(result.assistant_text, "<think>unfinished reply");
    assert!(result.reasoning_text.is_empty());
}

#[test]
fn cancelled_stream_result_finalizes_active_subagent_fold() {
    let mut state = StreamProcessingState::new();
    {
        let fold = &mut state.render.subagent_fold;
        fold.active = true;
        fold.max_visible_lines = 2;
        fold.total_lines = 1;
        fold.recent_lines.push_back("partial answer".to_string());
        fold.window_rows = 2;
    }

    let result = cancelled_stream_result(&mut state);

    assert!(matches!(result.outcome, StreamOutcome::Cancelled));
    assert!(!state.render.subagent_fold.active);
    assert_eq!(state.render.subagent_fold.window_rows, 0);
    assert!(state.render.subagent_fold.recent_lines.is_empty());
}
