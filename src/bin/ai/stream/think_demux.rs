//! Splits a reasoning chain inlined in the `content` channel back into the reasoning channel.
//!
//! Some compatible endpoints (e.g. Volcano Ark `/coding`) inject
//! ` thinking` into the assistant prefill position, making the model write its reasoning chain into the `content` channel and finish with only a dangling `</think>`.
//! [`ContentThinkDemuxer`] detects the first `</think>` in the `content` stream: text before it
//! goes to the reasoning channel, text after it stays in the content channel.
//!
//! ## Non-destructive withhold design
//!
//! In capture mode **nothing is emitted incrementally to any channel**: all content is buffered until
//! `</think>` arrives, then the prefix is committed as reasoning in one go. If `</think>` never arrives
//! (wrong arm decision, fallback to a non-prefill model, stream interruption), [`Self::flush`] falls the whole buffer
//! back safely as **content** -- better to degrade to "thinking leaking into the visible text" than to lose the answer.
//!
//! The cost is no incremental thinking rendering during capture; after `</think>` arrives the reasoning chain appears at once
//! in the thinking fold, then the visible text streams normally. For prefill models this delay covers only the reasoning phase.

const CLOSE_TAG: &str = "</think>";
const CLOSE_TAG_LEN: usize = CLOSE_TAG.len();
/// Capture buffer limit (bytes). Reasoning chains rarely exceed this; exceeding it means `</think>` most likely
/// will not arrive (wrong arm decision or fallback to a non-prefill model); capture is then abandoned and the buffered
/// content is flushed as visible text -- better to degrade to "thinking leaking into visible text" than to lose the answer.
const CAPTURE_LIMIT: usize = 1 << 21; // 2 MiB

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Capture mode: buffer content, waiting for the first `</think>`.
    Capture,
    /// Pass-through mode: content is forwarded as-is (initial state and after `</think>` closes).
    Passthrough,
}

pub(super) struct ContentThinkDemuxer {
    mode: Mode,
    /// Full buffer in capture mode. Nothing is emitted to any channel before `</think>` is confirmed (withhold),
    /// so the whole segment can be safely reverted to content if `</think>` never arrives.
    buffer: String,
}

impl ContentThinkDemuxer {
    pub(super) fn new() -> Self {
        Self {
            mode: Mode::Passthrough,
            buffer: String::new(),
        }
    }

    /// Switches to capture mode: content is buffered from the start until the first `</think>`.
    pub(super) fn arm(&mut self) {
        self.mode = Mode::Capture;
    }

    /// Whether the demuxer is in passthrough mode. In passthrough the content is
    /// handed through unchanged, so callers should skip [`Self::push`] entirely to
    /// avoid the per-push full-chunk copy (initial state and after CLOSE_TAG are
    /// both passthrough and cover the vast majority of content chunks).
    pub(super) fn is_passthrough(&self) -> bool {
        self.mode == Mode::Passthrough
    }

    /// Feed a content chunk and return `(reasoning, content)` as owned strings.
    /// Passthrough callers can bypass this method to avoid copying the chunk.
    pub(super) fn push(&mut self, chunk: &str) -> (String, String) {
        if self.mode == Mode::Passthrough {
            return (String::new(), chunk.to_string());
        }

        self.buffer.push_str(chunk);

        // Search the new text plus enough of the old tail to find a close tag
        // split across chunks; earlier bytes have already been searched.
        let overlap = CLOSE_TAG_LEN - 1;
        let old_len = self.buffer.len() - chunk.len(); // valid byte boundary before push
        let search_start = old_len.saturating_sub(overlap);
        // The byte index may fall inside a multi-byte UTF-8 character (e.g. a Chinese reasoning chain); snap to a char boundary
        // to avoid an out-of-bounds panic on `&buffer[search_start..]`. The snap only makes the search region slightly larger,
        // without missing matches: </think> is pure ASCII, so its start is always on a char boundary.
        let search_start = self.buffer.floor_char_boundary(search_start);
        let region = &self.buffer[search_start..];
        if let Some(rel) = region.find(CLOSE_TAG) {
            let idx = search_start + rel;
            // Safe: idx + CLOSE_TAG_LEN <= buffer.len() (find guarantees a full match).
            let reasoning = self.buffer[..idx].to_string();
            let content = self.buffer[idx + CLOSE_TAG_LEN..].to_string();
            self.buffer.clear();
            self.mode = Mode::Passthrough;
            (reasoning, content)
        } else {
            // Buffer over limit and still not closed: </think> will most likely never appear; abandon capture
            // and flush as visible text. This must be checked after the search, so that a closing tag at the end of the same large chunk
            // does not leak the whole reasoning into the visible text.
            if self.buffer.len() > CAPTURE_LIMIT {
                return self.abort();
            }
            // No match: keep buffering, emit nothing to any channel (withhold).
            (String::new(), String::new())
        }
    }

    /// Abandons capture: flushes all buffered content as visible text and returns to pass-through mode.
    pub(super) fn abort(&mut self) -> (String, String) {
        let content = std::mem::take(&mut self.buffer);
        self.mode = Mode::Passthrough;
        (String::new(), content)
    }

    /// End-of-stream flush: if still capturing (`</think>` never arrived), revert the buffer to visible text.
    pub(super) fn flush(&mut self) -> (String, String) {
        if self.buffer.is_empty() {
            return (String::new(), String::new());
        }
        // Still capturing = </think> never arrived: safely revert to content.
        self.abort()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_when_not_armed_is_noop() {
        let mut d = ContentThinkDemuxer::new();
        // Not armed: forward as-is even if content contains </think>; other models are unaffected.
        assert_eq!(
            d.push("answer </think> tail"),
            (String::new(), "answer </think> tail".to_string())
        );
        assert_eq!(d.flush(), (String::new(), String::new()));
    }

    #[test]
    fn splits_dangling_close_tag_in_single_chunk() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // Prefill template: no  thinking opening tag, only a dangling </think> at the end.
        assert_eq!(
            d.push("let me think</think>## Final answer"),
            ("let me think".to_string(), "## Final answer".to_string())
        );
        // After closing, switch to pass-through: later chunks are all visible text.
        assert_eq!(d.push(" more"), (String::new(), " more".to_string()));
    }

    #[test]
    fn withholds_until_close_tag_then_commits() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // Capture mode: no incremental output, the whole segment is buffered (withhold).
        assert_eq!(d.push("reasoning "), (String::new(), String::new()));
        assert_eq!(d.push("part</thi"), (String::new(), String::new()));
        // </think> completed across chunks: commit all reasoning + visible text at once.
        assert_eq!(
            d.push("nk>done"),
            ("reasoning part".to_string(), "done".to_string())
        );
    }

    #[test]
    fn flush_returns_buffered_as_content_when_no_close_tag() {
        // Core safety test: on a wrong arm decision or stream interruption, </think> never arrives,
        // so the whole buffer must revert to content and never be lost into reasoning.
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        assert_eq!(d.push("think</thi"), (String::new(), String::new()));
        assert_eq!(d.push(" more content"), (String::new(), String::new()));
        assert_eq!(
            d.flush(),
            (String::new(), "think</thi more content".to_string())
        );
    }

    #[test]
    fn flush_empty_after_close_tag() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        d.push("reasoning</think>answer");
        // After closing, flush leaves no residue.
        assert_eq!(d.flush(), (String::new(), String::new()));
    }

    #[test]
    fn close_tag_at_start_yields_empty_reasoning() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // </think> at the very beginning: reasoning is empty, everything is visible text.
        assert_eq!(
            d.push("</think>immediate answer"),
            (String::new(), "immediate answer".to_string())
        );
    }

    #[test]
    fn capture_limit_aborts_as_content() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // Feed more than CAPTURE_LIMIT of content (without </think>): after the limit, abandon capture and flush as visible text.
        let big = "x".repeat(CAPTURE_LIMIT + 1);
        let (reasoning, content) = d.push(&big);
        assert!(reasoning.is_empty());
        assert_eq!(content.len(), CAPTURE_LIMIT + 1);
        // Later chunks pass through.
        assert_eq!(d.push("tail"), (String::new(), "tail".to_string()));
    }

    #[test]
    fn close_tag_in_oversized_chunk_wins_over_capture_limit() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        let reasoning = "x".repeat(CAPTURE_LIMIT + 1);
        let input = format!("{reasoning}</think>answer");

        assert_eq!(d.push(&input), (reasoning, "answer".to_string()));
    }

    #[test]
    fn only_first_close_tag_splits() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // After splitting on the first </think> it switches to pass-through; the second </think> is ordinary visible text.
        assert_eq!(
            d.push("think</think>text</think>more"),
            ("think".to_string(), "text</think>more".to_string())
        );
    }

    #[test]
    fn chinese_reasoning_byte_offset_does_not_panic() {
        // Regression: when the old buffer ends with a multi-byte character, search_start = old_len - 7 may fall
        // inside a UTF-8 character, and `&buffer[search_start..]` panics (a real crash:
        // prefill </think> path + Chinese reasoning chain). After floor_char_boundary snaps to a char boundary,
        // the search region is slightly larger but nothing is missed.
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // 8 Chinese characters = 24 bytes; the last character occupies bytes 21..24.
        assert_eq!(d.push("一二三四五六七八"), (String::new(), String::new()));
        // After the second push, search_start = 24 - 7 = 17, inside the 6th character (15..18).
        assert_eq!(
            d.push("</think>abcd"),
            ("一二三四五六七八".to_string(), "abcd".to_string())
        );
    }
}
