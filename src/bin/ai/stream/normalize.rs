use super::state::ParsedStreamPayload;
use crate::ai::{
    provider::ProviderAdapter,
    request::{responses_stream, try_parse_stream_chunk_from_value},
};
use serde_json::Value;

#[cfg(test)]
pub(super) fn parse_stream_payload(
    adapter: &'static dyn ProviderAdapter,
    payload: &str,
    header: Option<&str>,
) -> ParsedStreamPayload {
    parse_stream_payload_with(adapter, payload, header, |_, _| {})
}

pub(super) fn parse_stream_payload_with(
    adapter: &'static dyn ProviderAdapter,
    payload: &str,
    header: Option<&str>,
    mut observe: impl FnMut(&str, &Value),
) -> ParsedStreamPayload {
    let payload = payload.trim();
    if let Ok(value) = serde_json::from_str::<Value>(payload) {
        if let Some(message) = value
            .get("error")
            .and_then(responses_stream::extract_error_message)
        {
            return ParsedStreamPayload::Error(message);
        }
        if let Some(name) = responses_stream::event_name(header, &value) {
            observe(name, &value);
            if let Some(parsed) = responses_stream::parse_event(name, &value) {
                // An unnamed message item may also carry a gateway's chat-shaped snapshot.
                if !(matches!(parsed, ParsedStreamPayload::Ignore)
                    && header.is_none()
                    && name.eq_ignore_ascii_case("response.output_item.done"))
                {
                    return parsed;
                }
            }
        }
        if let Some(parsed) = crate::ai::request::try_parse_anthropic_event_value(&value, header) {
            return parsed;
        }
        if let Some(chunk) = try_parse_stream_chunk_from_value(value) {
            return ParsedStreamPayload::Chunk(chunk);
        }
    } else if let Some(control) = responses_stream::non_json_control(header, payload) {
        return control;
    } else if payload.is_empty() {
        return ParsedStreamPayload::Ignore;
    }
    adapter.parse_provider_chunk(payload)
}

#[cfg(test)]
mod response_server_text_tests {
    use super::parse_stream_payload;
    use crate::ai::{
        provider,
        request::ResponseTerminalStatus,
        stream::state::ParsedStreamPayload,
    };

    #[test]
    fn completed_event_carries_server_assembled_text() {
        // Message items contribute their output_text; reasoning items have no
        // content text and must not pollute the server copy.
        let payload = r#"{"type":"response.completed","response":{"id":"r1","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"hello "},{"type":"output_text","text":"world"}]},{"type":"reasoning","encrypted_content":"enc-xyz"}]}}"#;
        match parse_stream_payload(provider::opencode_adapter(), payload, None) {
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Completed,
                server_text,
                ..
            } => {
                assert_eq!(server_text, "hello world");
            }
            _ => panic!("expected a completed terminal"),
        }
    }

    #[test]
    fn server_text_is_empty_without_output_array() {
        let payload = r#"{"type":"response.completed","response":{"id":"r1","status":"completed"}}"#;
        match parse_stream_payload(provider::opencode_adapter(), payload, None) {
            ParsedStreamPayload::ResponseTerminal { server_text, .. } => {
                assert!(server_text.is_empty());
            }
            _ => panic!("expected a terminal payload"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_stream_payload;
    use crate::ai::{
        provider,
        request::ResponseTerminalStatus,
        stream::state::ParsedStreamPayload,
    };

    #[test]
    fn parse_stream_payload_accepts_plain_json_payload() {
        let payload = r#"{"choices":[{"delta":{"content":"hello"}}]}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "hello");
            }
            _ => panic!("expected parsed chunk"),
        }
    }

    #[test]
    fn embedded_output_item_done_captures_reasoning_despite_sse_event_name() {
        // Gateways that omit or mislabel the SSE `event:` name embed the type in the JSON `type`
        // field; the encrypted reasoning item must still be captured, otherwise it cannot be
        // replayed on the next tool request. `unknown.done` also covers the generic SSE branch that
        // would otherwise resolve to an ignored chunk first. The closed state travels with the
        // payload (see `StreamContentState::open_output_items`).
        let payload = r#"{"type":"response.output_item.done","sequence_number":1,"item":{"id":"rs_reason","type":"reasoning","encrypted_content":"enc-xyz"}}"#;
        for event_type in [None, Some(""), Some("message"), Some("unknown.done")] {
            match parse_stream_payload(provider::opencode_adapter(), payload, event_type) {
                ParsedStreamPayload::ReasoningItem { item: Some(item), open } => {
                    assert!(!open, "a `.done` item is closed");
                    assert_eq!(item["type"], "reasoning");
                    assert_eq!(item["encrypted_content"], "enc-xyz");
                }
                _ => panic!("expected reasoning item for event type {event_type:?}"),
            }
        }
    }

    #[test]
    fn terminal_event_name_takes_precedence_over_embedded_reasoning_item() {
        let payload = r#"{"type":"response.output_item.done","item":{"type":"reasoning","encrypted_content":"enc-xyz"}}"#;
        for event_type in ["done", "[DONE]", " done "] {
            assert!(matches!(
                parse_stream_payload(provider::opencode_adapter(), payload, Some(event_type)),
                ParsedStreamPayload::Done
            ));
        }
    }

    #[test]
    fn provider_error_takes_precedence_over_embedded_reasoning_item() {
        let payload = r#"{"type":"response.output_item.done","error":{"message":"boom"},"item":{"type":"reasoning","encrypted_content":"enc-xyz"}}"#;
        for event_type in [None, Some("message"), Some("unknown.done")] {
            assert!(matches!(
                parse_stream_payload(provider::opencode_adapter(), payload, event_type),
                ParsedStreamPayload::Error(_)
            ));
        }
    }

    #[test]
    fn sse_error_event_name_takes_precedence_over_embedded_reasoning_item() {
        let payload = r#"{"type":"response.output_item.done","item":{"type":"reasoning","encrypted_content":"enc-xyz"}}"#;
        for event_type in ["error", "response.failed"] {
            assert!(matches!(
                parse_stream_payload(provider::opencode_adapter(), payload, Some(event_type)),
                ParsedStreamPayload::Error(_)
            ));
        }
        // The `response.incomplete` event name still wins over the embedded item, but it declares a
        // stop rather than an error: with no reason in the payload there is nothing proving a retry
        // is useless, so the caller must be able to retry instead of failing the turn.
        assert!(matches!(
            parse_stream_payload(
                provider::opencode_adapter(),
                payload,
                Some("response.incomplete")
            ),
            ParsedStreamPayload::ResponseTerminal { .. }
        ));
    }

    #[test]
    fn no_event_line_non_reasoning_done_falls_through_to_adapter() {
        // Non-reasoning output_item.done must not be captured by the completion path; it still goes through lenient adapter parsing.
        let payload = r#"{"type":"response.output_item.done","sequence_number":1,"item":{"id":"msg_1","type":"message","content":[{"type":"output_text","text":"hi"}]}}"#;
        match parse_stream_payload(provider::opencode_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(_) => {}
            _ => panic!("expected chunk from adapter path"),
        }
    }

    #[test]
    fn body_type_markers_match_ascii_case_insensitively() {
        // A gateway that omits the SSE `event:` name may vary the case of the JSON `type` marker
        // too. Such a payload must reach the same branch as its lowercase form instead of falling
        // through to the loose parse, which turns a stopped response into an empty chunk that is
        // silently swallowed (leaving the stream to end on the socket instead of on the provider's
        // own end marker).
        let payload = r#"{"type":"RESPONSE.COMPLETED","response":{"id":"r1","status":"INCOMPLETE","incomplete_details":{"reason":"MAX_OUTPUT_TOKENS"}}}"#;
        assert!(matches!(
            parse_stream_payload(provider::opencode_adapter(), payload, None),
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Incomplete,
                ..
            }
        ));

        // The output_item capture branch exists for the same no-event-name gateways.
        let payload = r#"{"type":"RESPONSE.OUTPUT_ITEM.DONE","item":{"type":"REASONING","encrypted_content":"enc-xyz"}}"#;
        assert!(matches!(
            parse_stream_payload(provider::opencode_adapter(), payload, None),
            ParsedStreamPayload::ReasoningItem { .. }
        ));
    }

    #[test]
    fn body_done_sentinel_matches_ascii_case_insensitively() {
        for payload in ["[DONE]", "[done]", "[Done]"] {
            assert!(matches!(
                parse_stream_payload(provider::opencode_adapter(), payload, None),
                ParsedStreamPayload::Done
            ));
        }
    }

    #[test]
    fn openrouter_endpoint_uses_openrouter_adapter() {
        let adapter = provider::adapter_for(
            crate::ai::provider::ApiProvider::OpenAi,
            "https://openrouter.ai/api/v1/chat/completions",
        );
        assert_eq!(adapter.label(), "openrouter");
    }

    #[test]
    fn alibaba_provider_uses_alibaba_adapter() {
        let adapter = provider::adapter_for(
            crate::ai::provider::ApiProvider::Alibaba,
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        );
        assert_eq!(adapter.label(), "alibaba");
    }

    #[test]
    fn reasoning_added_with_short_stub_reports_open_item_without_replay_payload() {
        // Short added payloads are withheld from replay, while the open state
        // still reaches the stream layer for hidden-thinking silence handling.
        let payload = r#"{"type":"response.output_item.added","item":{"type":"reasoning","encrypted_content":"short-stub"}}"#;
        for event_type in [
            Some("response.output_item.added"),
            None,
            Some(""),
            Some("message"),
        ] {
            match parse_stream_payload(provider::opencode_adapter(), payload, event_type) {
                ParsedStreamPayload::ReasoningItem { item: None, open: true } => {}
                _ => panic!("expected an open, non-replayable reasoning item for {event_type:?}"),
            }
        }
    }

    #[test]
    fn reasoning_added_with_long_encrypted_content_is_captured_via_fallback() {
        // An added payload that passes the byte-length heuristic is retained
        // for replay and still reports an open item.
        let long = "a".repeat(512);
        let payload = format!(
            r#"{{"type":"response.output_item.added","item":{{"id":"rs_1","type":"reasoning","encrypted_content":"{long}"}}}}"#
        );
        for event_type in [
            Some("response.output_item.added"),
            None,
            Some(""),
            Some("message"),
        ] {
            match parse_stream_payload(provider::opencode_adapter(), &payload, event_type) {
                ParsedStreamPayload::ReasoningItem { item: Some(item), open: true } => {
                    assert_eq!(item["type"], "reasoning");
                    assert_eq!(item["encrypted_content"].as_str().unwrap().len(), 512);
                }
                _ => panic!("expected an open reasoning item for long added for {event_type:?}"),
            }
        }
    }

    #[test]
    fn reasoning_added_without_encrypted_content_reports_open_item() {
        // Thinking whose content is not streamed at all (no encrypted block, empty summary): the
        // item still reports that the provider holds it open.
        let payload = r#"{"type":"response.output_item.added","item":{"id":"rs_1","type":"reasoning","status":"in_progress","summary":[]}}"#;
        match parse_stream_payload(
            provider::opencode_adapter(),
            payload,
            Some("response.output_item.added"),
        ) {
            ParsedStreamPayload::ReasoningItem {
                item: None,
                open: true,
            } => {}
            _ => panic!("expected an open reasoning item without a replay payload"),
        }
    }

    #[test]
    fn reasoning_done_without_encrypted_content_reports_closed_item() {
        let payload = r#"{"type":"response.output_item.done","item":{"id":"rs_1","type":"reasoning","status":"completed","summary":[{"type":"summary_text","text":"done"}]}}"#;
        match parse_stream_payload(
            provider::opencode_adapter(),
            payload,
            Some("response.output_item.done"),
        ) {
            ParsedStreamPayload::ReasoningItem {
                item: None,
                open: false,
            } => {}
            _ => panic!("expected a closed reasoning item without a replay payload"),
        }
    }

    #[test]
    fn reasoning_added_with_terminal_status_reports_closed_item() {
        // A provider that reports the final state on the `.added` line must not leave the item open
        // forever: a terminal status closes it.
        let long = "a".repeat(512);
        let payload = format!(
            r#"{{"type":"response.output_item.added","item":{{"id":"rs_1","type":"reasoning","status":"completed","encrypted_content":"{long}"}}}}"#
        );
        match parse_stream_payload(
            provider::opencode_adapter(),
            &payload,
            Some("response.output_item.added"),
        ) {
            ParsedStreamPayload::ReasoningItem {
                item: Some(_),
                open: false,
            } => {}
            _ => panic!("expected a closed reasoning item for a terminal status"),
        }
    }

    #[test]
    fn opencode_provider_uses_opencode_adapter() {
        let adapter = provider::adapter_for(
            crate::ai::provider::ApiProvider::OpenCode,
            "https://opencode.ai/inference/go/v1/chat/completions",
        );
        assert_eq!(adapter.label(), "opencode");
    }

    #[test]
    fn opencode_payload_accepts_structured_content_chunks() {
        let payload = r#"{"id":"chatcmpl-1","choices":[{"delta":{"content":[{"type":"output_text","text":"hi"}]}}]}"#;
        match parse_stream_payload(provider::opencode_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "hi");
            }
            _ => panic!("expected parsed chunk"),
        }
    }

    #[test]
    fn structured_content_summary_text_stays_in_reasoning_channel() {
        let payload = r#"{"choices":[{"delta":{"content":[{"type":"summary_text","text":"先检查测试配置。"},{"type":"output_text","text":"结论：这是陈旧测试。"}]}}]}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.reasoning_content, "先检查测试配置。");
                assert_eq!(chunk.choices[0].delta.content, "结论：这是陈旧测试。");
            }
            _ => panic!("expected parsed chunk"),
        }
    }

    #[test]
    fn opencode_payload_accepts_message_snapshot_reasoning() {
        let payload =
            r#"{"choices":[{"message":{"reasoning_content":"step","content":"answer"}}]}"#;
        match parse_stream_payload(provider::opencode_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.reasoning_content, "step");
                assert_eq!(chunk.choices[0].delta.content, "answer");
            }
            _ => panic!("expected parsed chunk"),
        }
    }

    #[test]
    fn opencode_payload_with_wrapped_json_still_parses() {
        let payload = r#"noise {"choices":[{"delta":{"content":"hello"}}]} trailing"#;
        match parse_stream_payload(provider::opencode_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "hello");
            }
            _ => panic!("expected parsed chunk"),
        }
    }

    #[test]
    fn reasoning_event_delta_maps_to_reasoning_chunk() {
        let payload = r#"{"delta":"step one"}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.reasoning_text.delta"),
        ) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.reasoning_content, "step one");
                assert_eq!(chunk.choices[0].delta.content, "");
            }
            _ => panic!("expected reasoning chunk"),
        }
    }

    #[test]
    fn reasoning_event_with_summary_array_maps_to_reasoning_chunk() {
        let payload = r#"{"summary":[{"text":"step 1"},{"text":" step 2"}]}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.reasoning_summary_text.delta"),
        ) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.reasoning_content, "step 1 step 2");
                assert_eq!(chunk.choices[0].delta.content, "");
            }
            _ => panic!("expected reasoning chunk"),
        }
    }

    #[test]
    fn output_text_event_delta_maps_to_content_chunk() {
        let payload = r#"{"delta":"hello"}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.output_text.delta"),
        ) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "hello");
                assert_eq!(chunk.choices[0].delta.reasoning_content, "");
            }
            _ => panic!("expected content chunk"),
        }
    }

    #[test]
    fn output_text_done_event_maps_to_snapshot_chunk() {
        let payload = r#"{"text":"hello world"}"#;
        match parse_stream_payload(
            provider::opencode_adapter(),
            payload,
            Some("response.output_text.done"),
        ) {
            ParsedStreamPayload::SnapshotChunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "hello world");
                assert_eq!(chunk.choices[0].delta.reasoning_content, "");
            }
            _ => panic!("expected snapshot content chunk"),
        }
    }

    #[test]
    fn function_call_arguments_delta_maps_to_tool_call_chunk() {
        let payload = r#"{"output_index":2,"item_id":"fc_item_1","delta":"{\"path\":\"a"}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.function_call_arguments.delta"),
        ) {
            ParsedStreamPayload::Chunk(chunk) => {
                let tool_call = &chunk.choices[0].delta.tool_calls[0];
                assert_eq!(tool_call.index, Some(2));
                assert_eq!(tool_call.id, "fc_item_1");
                assert_eq!(tool_call.tool_type, "function");
                assert_eq!(tool_call.function.arguments, "{\"path\":\"a");
            }
            _ => panic!("expected tool-call delta chunk"),
        }
    }

    #[test]
    fn chat_completion_tool_call_without_index_keeps_none() {
        // When the gateway omits index, it must not default to 0 (parallel calls
        // would overwrite each other); keep None and let the stream layer compose
        // grouping keys by call id.
        let payload = r#"{"choices":[{"delta":{"tool_calls":[{"id":"call_a","type":"function","function":{"name":"f","arguments":"{}"}}]}}]}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.tool_calls[0].index, None);
            }
            _ => panic!("expected parsed chunk"),
        }
    }

    #[test]
    fn response_incomplete_max_output_tokens_maps_to_length_chunk() {
        let payload = r#"{"response":{"incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":3,"output_tokens":7}}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.incomplete"),
        ) {
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Incomplete,
                chunk,
                ..
            } => {
                assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
                assert!(chunk.usage.is_some());
            }
            _ => panic!("expected an incomplete terminal declaration"),
        }
    }

    #[test]
    fn function_call_arguments_done_maps_to_snapshot_tool_call_chunk() {
        let payload = r#"{"output_index":2,"arguments":"{\"path\":\"abc\"}"}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.function_call_arguments.done"),
        ) {
            ParsedStreamPayload::SnapshotChunk(chunk) => {
                let tool_call = &chunk.choices[0].delta.tool_calls[0];
                assert_eq!(tool_call.index, Some(2));
                assert_eq!(tool_call.function.arguments, "{\"path\":\"abc\"}");
            }
            _ => panic!("expected tool-call snapshot chunk"),
        }
    }

    #[test]
    fn output_item_added_maps_function_call_metadata() {
        let payload = r#"{"output_index":1,"item":{"type":"function_call","call_id":"call_1","name":"write_file","arguments":""}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.output_item.added"),
        ) {
            ParsedStreamPayload::Chunk(chunk) => {
                let tool_call = &chunk.choices[0].delta.tool_calls[0];
                assert_eq!(tool_call.index, Some(1));
                assert_eq!(tool_call.id, "call_1");
                assert_eq!(tool_call.function.name, "write_file");
                assert_eq!(tool_call.function.arguments, "");
            }
            _ => panic!("expected tool-call metadata chunk"),
        }
    }

    #[test]
    fn output_item_done_maps_final_function_call_snapshot() {
        let payload = r#"{"output_index":1,"item":{"type":"function_call","call_id":"call_1","name":"write_file","arguments":"{\"path\":\"a.rs\"}"}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.output_item.done"),
        ) {
            ParsedStreamPayload::SnapshotChunk(chunk) => {
                let tool_call = &chunk.choices[0].delta.tool_calls[0];
                assert_eq!(tool_call.index, Some(1));
                assert_eq!(tool_call.id, "call_1");
                assert_eq!(tool_call.function.name, "write_file");
                assert_eq!(tool_call.function.arguments, "{\"path\":\"a.rs\"}");
            }
            _ => panic!("expected tool-call final snapshot chunk"),
        }
    }

    #[test]
    fn content_part_added_event_maps_to_replayed_content_chunk() {
        let payload = r#"{"part":{"type":"output_text","text":"hello"}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.content_part.added"),
        ) {
            // The added event carries the part's existing full text, a protocol replay, marked as
            // ReplayedChunk; the stream layer deduplicates content by unseen suffix.
            ParsedStreamPayload::ReplayedChunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "hello");
            }
            _ => panic!("expected replayed content-part chunk"),
        }
    }

    #[test]
    fn content_part_done_event_stays_snapshot_content_chunk() {
        // output_text's .done stays a SnapshotChunk (snapshot dedup already covers it) and is unaffected by the added
        // replay marker.
        let payload = r#"{"part":{"type":"output_text","text":"done text"}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.content_part.done"),
        ) {
            ParsedStreamPayload::SnapshotChunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "done text");
            }
            _ => panic!("expected snapshot content-part chunk"),
        }
    }

    #[test]
    fn content_part_summary_text_maps_to_reasoning_snapshot_chunk() {
        // summary_text belongs in reasoning, and its added event is a snapshot
        // for unseen-suffix deduplication.
        let payload = r#"{"part":{"type":"summary_text","text":"step summary"}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.content_part.added"),
        ) {
            ParsedStreamPayload::SnapshotChunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "");
                assert_eq!(chunk.choices[0].delta.reasoning_content, "step summary");
            }
            _ => panic!("expected reasoning content-part snapshot chunk"),
        }
    }

    #[test]
    fn refusal_done_event_maps_to_snapshot_content_chunk() {
        let payload = r#"{"refusal":"cannot comply"}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.refusal.done"),
        ) {
            ParsedStreamPayload::SnapshotChunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "cannot comply");
            }
            _ => panic!("expected refusal snapshot chunk"),
        }
    }

    #[test]
    fn response_completed_event_preserves_responses_api_usage() {
        let payload = r#"{
            "response": {
                "status": "completed",
                "usage": {
                    "input_tokens": 128,
                    "output_tokens": 64,
                    "total_tokens": 192,
                    "input_tokens_details": {"cached_tokens": 32},
                    "output_tokens_details": {"reasoning_tokens": 48}
                }
            }
        }"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.completed"),
        ) {
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Completed,
                chunk,
                ..
            } => {
                assert!(chunk.choices.is_empty());
                let usage = chunk
                    .usage
                    .expect("response.completed should contain usage");
                assert_eq!(usage.prompt_tokens, 128);
                assert_eq!(usage.completion_tokens, 64);
                assert_eq!(usage.total_tokens, 192);
                assert_eq!(
                    usage
                        .prompt_tokens_details
                        .expect("cached details")
                        .cached_tokens,
                    32
                );
                assert_eq!(
                    usage
                        .completion_tokens_details
                        .expect("reasoning details")
                        .reasoning_tokens,
                    48
                );
            }
            _ => panic!("response.completed should declare a completed terminal state"),
        }
    }

    #[test]
    fn response_completed_with_null_incomplete_details_stays_completed() {
        // Real gateway shape: the completed event carries `incomplete_details` as an explicit null
        // (and `error` as null) while the status is `completed`. Presence alone must not be read as
        // an incomplete declaration, or every completed turn would abort as a stream error.
        let payload = r#"{
            "type": "response.completed",
            "response": {
                "status": "completed",
                "error": null,
                "incomplete_details": null,
                "usage": {"input_tokens": 40, "output_tokens": 12}
            }
        }"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.completed"),
        ) {
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Completed,
                chunk,
                ..
            } => {
                assert!(chunk.usage.is_some());
            }
            _ => panic!("a completed response with null details must stay completed"),
        }
    }

    #[test]
    fn response_completed_without_usage_still_declares_completion() {
        let payload = r#"{"type":"response.completed","response":{"status":"completed","incomplete_details":null}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.completed"),
        ) {
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Completed,
                chunk,
                ..
            } => {
                assert!(chunk.usage.is_none());
            }
            _ => panic!("the completion marker must not depend on a usage block"),
        }
    }

    #[test]
    fn response_completed_with_incomplete_status_maps_to_incomplete_terminal() {
        // Gateways may report the terminal state inside `response.completed` instead of emitting a
        // dedicated `response.incomplete`; reading it as a normal completion is what ends a cut-off
        // turn silently, so it must surface as an incomplete declaration.
        let payload = r#"{
            "type": "response.completed",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 5, "output_tokens": 9}
            }
        }"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.completed"),
        ) {
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Incomplete,
                chunk,
                ..
            } => {
                assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
                assert!(chunk.usage.is_some());
            }
            _ => panic!("an incomplete response must not be read as a normal completion"),
        }
    }

    #[test]
    fn response_incomplete_without_event_name_is_not_swallowed() {
        // Same signal with no usable SSE `event:` name: the type has to be read from the JSON body,
        // otherwise the payload deserializes into an empty chunk and the cut disappears.
        let payload =
            r#"{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::ResponseTerminal {
                status: ResponseTerminalStatus::Incomplete,
                chunk,
                ..
            } => {
                assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
            }
            _ => panic!("response.incomplete without an event name must still surface"),
        }
    }

    #[test]
    fn error_object_in_payload_is_not_silently_swallowed() {
        // The provider returns {"error":{"message":"rate limited","type":"server_error"}} mid-stream
        // Previously StreamChunk's #[serde(default)] deserialized it into an empty chunk and silently dropped it.
        let payload = r#"{"error":{"message":"rate limited","type":"server_error"}}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::Error(msg) => {
                assert!(msg.contains("rate limited"), "msg was: {msg}");
                assert!(msg.contains("server_error"), "msg was: {msg}");
            }
            _ => panic!("expected Error for provider error object, got something else"),
        }
    }

    #[test]
    fn error_object_with_string_value_is_extracted() {
        let payload = r#"{"error":"internal server error"}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::Error(msg) => {
                assert_eq!(msg, "internal server error");
            }
            _ => panic!("expected Error for string error"),
        }
    }

    #[test]
    fn error_object_with_code_and_message_is_extracted() {
        let payload = r#"{"error":{"code":"429","message":"Too Many Requests"}}"#;
        match parse_stream_payload(provider::alibaba_adapter(), payload, None) {
            ParsedStreamPayload::Error(msg) => {
                assert!(msg.contains("429"), "msg was: {msg}");
                assert!(msg.contains("Too Many Requests"), "msg was: {msg}");
            }
            _ => panic!("expected Error for code+message error"),
        }
    }

    #[test]
    fn normal_chunk_without_error_field_still_parses() {
        let payload = r#"{"choices":[{"delta":{"content":"hello"}}]}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].delta.content, "hello");
            }
            _ => panic!("normal chunk should parse as Chunk, not Error"),
        }
    }

    #[test]
    fn usage_only_chunk_without_error_field_still_ignored() {
        // OpenAI trailing packet: choices is empty but usage is present; must not be misjudged as an error
        let payload = r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, None) {
            ParsedStreamPayload::Chunk(chunk) => {
                assert!(chunk.choices.is_empty());
                assert!(chunk.usage.is_some());
            }
            _ => panic!("usage-only chunk should parse as Chunk, not Error"),
        }
    }

    #[test]
    fn response_failed_event_surfaces_error() {
        let payload = r#"{"type":"response.failed","response":{"error":{"code":"server_error","message":"model overloaded"}}}"#;
        match parse_stream_payload(provider::openai_adapter(), payload, Some("response.failed")) {
            ParsedStreamPayload::Error(msg) => {
                assert!(msg.contains("model overloaded"), "msg was: {msg}");
            }
            _ => panic!("response.failed should surface as Error"),
        }
    }

    #[test]
    fn response_incomplete_event_surfaces_reason() {
        // max_output_tokens truncation is already mapped to finish_reason=length
        // (see the dedicated test above); a named policy stop still surfaces as a
        // hard error, keeping the reason text for debugging.
        let payload = r#"{"type":"response.incomplete","response":{"incomplete_details":{"reason":"content_filter"}}}"#;
        match parse_stream_payload(
            provider::openai_adapter(),
            payload,
            Some("response.incomplete"),
        ) {
            ParsedStreamPayload::Error(msg) => {
                assert!(msg.contains("content_filter"), "msg was: {msg}");
            }
            _ => panic!("response.incomplete should surface as Error"),
        }
    }

    #[test]
    fn response_incomplete_without_a_reason_is_a_declared_stop() {
        // A gateway can declare the stop while dropping the reason (on this wire even a normal
        // completion carries `incomplete_details: null`, so an absent or empty block must not become
        // a terminal error). Nothing proves a retry is useless for an unnamed stop, so it stays a
        // declared stop instead of ending a turn whose partial body was already produced.
        for (event_type, payload) in [
            (
                "response.incomplete",
                r#"{"type":"response.incomplete","response":{"status":"incomplete"}}"#,
            ),
            (
                "response.incomplete",
                r#"{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":null}}"#,
            ),
            (
                "response.incomplete",
                r#"{"type":"response.incomplete","response":{"incomplete_details":{"reason":"   "}}}"#,
            ),
            ("response.incomplete", r#"{"type":"response.incomplete"}"#),
            (
                "response.completed",
                r#"{"type":"response.completed","response":{"status":"incomplete","incomplete_details":null,"usage":{"input_tokens":5,"output_tokens":9}}}"#,
            ),
        ] {
            match parse_stream_payload(provider::openai_adapter(), payload, Some(event_type)) {
                ParsedStreamPayload::ResponseTerminal {
                    status: ResponseTerminalStatus::Incomplete,
                    chunk,
                    ..
                } => {
                    // The unnamed stop must not claim the output cap: no fabricated finish reason,
                    // otherwise cap-specific repair would run for a cause nobody reported.
                    assert!(
                        chunk.choices[0].finish_reason.is_none(),
                        "an unnamed stop must not fabricate a finish reason: {payload}"
                    );
                }
                _ => panic!("an unnamed stop must stay a declared stop, not an error: {payload}"),
            }
        }
    }
}
