use super::state::{SseEvent, StreamFramingState};

#[cfg(test)]
thread_local! {
    static SCANNED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn scanned_bytes() -> usize {
    SCANNED_BYTES.with(std::cell::Cell::get)
}

#[cfg(test)]
fn reset_scanned_bytes() {
    SCANNED_BYTES.with(|count| count.set(0));
}

pub(super) fn push_chunk(state: &mut StreamFramingState, chunk: &[u8]) {
    state.pending.extend_from_slice(chunk);
}

pub(super) fn take_complete_lines(state: &mut StreamFramingState) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line_start = 0usize;
    let mut scan_from = state.pending_scan_offset.min(state.pending.len());
    #[cfg(test)]
    let scan_start = scan_from;

    while scan_from < state.pending.len() {
        let Some(line_end_rel) = state.pending[scan_from..].iter().position(|b| *b == b'\n') else {
            scan_from = state.pending.len();
            break;
        };
        let line_end = scan_from + line_end_rel + 1;
        lines.push(String::from_utf8_lossy(&state.pending[line_start..line_end]).into_owned());
        line_start = line_end;
        scan_from = line_end;
    }

    #[cfg(test)]
    SCANNED_BYTES.with(|count| count.set(count.get() + (scan_from - scan_start)));

    if line_start != 0 {
        state.pending.drain(..line_start);
        scan_from -= line_start;
    }
    state.pending_scan_offset = scan_from;
    lines
}

pub(super) fn take_pending_tail(state: &mut StreamFramingState) -> Option<String> {
    if state.pending.is_empty() {
        return None;
    }
    let pending = std::mem::take(&mut state.pending);
    let line = String::from_utf8_lossy(&pending).into_owned();
    state.pending = pending;
    Some(line)
}

pub(super) fn consume_sse_line(state: &mut StreamFramingState, line: &str) -> Option<SseEvent> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return flush_sse_event(state);
    }
    if trimmed.starts_with(':') {
        return None;
    }
    if let Some(event_type) = trimmed.strip_prefix("event:") {
        state.sse_event_type = Some(event_type.trim().to_string());
        return None;
    }
    let _ = append_sse_payload_line(&mut state.sse_event_data, trimmed);
    None
}

pub(super) fn flush_sse_event(state: &mut StreamFramingState) -> Option<SseEvent> {
    // Some relays send a named terminal event with no data. Let the decoder
    // distinguish those control frames from empty keepalives.
    if state.sse_event_type.is_none() && state.sse_event_data.trim().is_empty() {
        state.sse_event_data.clear();
        return None;
    }
    Some(SseEvent {
        event_type: state.sse_event_type.take(),
        payload: std::mem::take(&mut state.sse_event_data),
    })
}

fn append_sse_payload_line(sse_event_data: &mut String, line: &str) -> bool {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    if let Some(data) = trimmed.strip_prefix("data:") {
        let payload = data.strip_prefix(' ').unwrap_or(data);
        if !sse_event_data.is_empty() {
            sse_event_data.push('\n');
        }
        sse_event_data.push_str(payload);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{
        consume_sse_line, flush_sse_event, push_chunk, reset_scanned_bytes, scanned_bytes,
        take_complete_lines,
    };
    use crate::ai::stream::state::{SseEvent, StreamFramingState};

    fn framing_state() -> StreamFramingState {
        StreamFramingState {
            decode_error_count: 0,
            pending: Vec::new(),
            pending_scan_offset: 0,
            sse_event_type: None,
            sse_event_data: String::new(),
        }
    }

    #[test]
    fn sse_data_lines_are_aggregated_until_event_boundary() {
        let mut state = framing_state();

        assert_eq!(consume_sse_line(&mut state, "data: {\"choices\":"), None);
        assert_eq!(
            consume_sse_line(&mut state, "data: [{\"delta\":{\"content\":\"hi\"}}]}"),
            None
        );
        assert_eq!(
            flush_sse_event(&mut state),
            Some(SseEvent {
                event_type: None,
                payload: "{\"choices\":\n[{\"delta\":{\"content\":\"hi\"}}]}".to_string(),
            })
        );
    }

    #[test]
    fn sse_event_type_is_preserved_until_boundary() {
        let mut state = framing_state();

        assert_eq!(
            consume_sse_line(&mut state, "event: response.reasoning_text.delta"),
            None
        );
        assert_eq!(
            consume_sse_line(&mut state, "data: {\"delta\":\"step\"}"),
            None
        );
        assert_eq!(
            flush_sse_event(&mut state),
            Some(SseEvent {
                event_type: Some("response.reasoning_text.delta".to_string()),
                payload: "{\"delta\":\"step\"}".to_string(),
            })
        );
    }

    #[test]
    fn sse_header_only_done_reaches_the_decoder() {
        let mut state = framing_state();
        assert_eq!(consume_sse_line(&mut state, "event: done\r\n"), None);
        let event = consume_sse_line(&mut state, "\r\n").unwrap();
        assert_eq!(event.event_type.as_deref(), Some("done"));
        assert!(event.payload.is_empty());
        assert_eq!(flush_sse_event(&mut state), None);
    }

    #[test]
    fn chunked_long_line_reassembles_with_linear_scanning() {
        let payload = "x".repeat(64 * 1024);
        let framed = format!("data: {payload}\n");
        let mut state = framing_state();
        let mut lines = Vec::new();

        reset_scanned_bytes();
        for chunk in framed.as_bytes().chunks(7) {
            push_chunk(&mut state, chunk);
            lines.extend(take_complete_lines(&mut state));
        }

        assert_eq!(lines, vec![framed.clone()]);
        assert!(state.pending.is_empty());
        assert_eq!(state.pending_scan_offset, 0);
        assert_eq!(
            scanned_bytes(),
            framed.len(),
            "each framed byte must be scanned once across chunk boundaries"
        );
    }

    #[test]
    fn resumed_scan_preserves_unframed_tail_and_already_scanned_bytes() {
        let mut state = framing_state();
        reset_scanned_bytes();
        push_chunk(&mut state, b"abc");
        assert!(take_complete_lines(&mut state).is_empty());
        assert_eq!(state.pending_scan_offset, 3);
        assert!(take_complete_lines(&mut state).is_empty());
        assert_eq!(state.pending_scan_offset, 3);
        assert_eq!(scanned_bytes(), 3);

        push_chunk(&mut state, b"def\nghi\njkl");
        assert_eq!(
            take_complete_lines(&mut state),
            vec!["abcdef\n".to_string(), "ghi\n".to_string()]
        );
        assert_eq!(state.pending, b"jkl");
        assert_eq!(state.pending_scan_offset, 3);
        assert_eq!(scanned_bytes(), 14);

        push_chunk(&mut state, b"\n");
        assert_eq!(take_complete_lines(&mut state), vec!["jkl\n".to_string()]);
        assert!(state.pending.is_empty());
        assert_eq!(state.pending_scan_offset, 0);
        assert_eq!(scanned_bytes(), 15);
    }
}
