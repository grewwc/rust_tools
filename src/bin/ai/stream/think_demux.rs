//! Split content-channel reasoning from the answer at the first `</think>`.
//!
//! Prefilled `<think>` templates can emit reasoning without an opening tag.
//! Until the closing tag arrives, withhold content rather than guessing its role.
//! An unconfirmed capture falls back to content to preserve a wrongly armed
//! model's answer. If the independent reasoning channel mirrors the captured
//! prefix, an unfinished capture is known reasoning and must stay off the body.

use super::state::{marker_prefix_suffix_len, reasoning_text_milli_tokens};

const CLOSE_TAG: &str = "</think>";
const CLOSE_TAG_LEN: usize = CLOSE_TAG.len();
/// Maximum withheld bytes. Confirmed reasoning can drain without ending capture;
/// unconfirmed content falls back to passthrough at this bound.
const CAPTURE_LIMIT: usize = 1 << 21; // 2 MiB

enum Mode {
    Capture {
        /// Bytes already counted, excluding the possible start of a closing tag.
        reasoning_end: usize,
        reasoning_milli_tokens: u64,
        mirrored_end: usize,
        mirrored_milli_tokens: u64,
        released_bytes: usize,
        confirmed_reasoning: bool,
    },
    Passthrough,
}

pub(super) struct ContentThinkDemuxer {
    mode: Mode,
    /// Withheld content since the last drain, excluding already released bytes.
    buffer: String,
}

impl ContentThinkDemuxer {
    pub(super) fn new() -> Self {
        Self {
            mode: Mode::Passthrough,
            buffer: String::new(),
        }
    }

    /// Buffer content until the first `</think>`.
    pub(super) fn arm(&mut self) {
        if self.is_passthrough() {
            self.mode = Mode::Capture {
                reasoning_end: 0,
                reasoning_milli_tokens: 0,
                mirrored_end: 0,
                mirrored_milli_tokens: 0,
                released_bytes: 0,
                confirmed_reasoning: false,
            };
        }
    }

    /// Whether the demuxer is in passthrough mode. In passthrough the content is
    /// handed through unchanged, so callers should skip [`Self::push`] entirely to
    /// avoid the per-push full-chunk copy (initial state and after CLOSE_TAG are
    /// both passthrough and cover the vast majority of content chunks).
    pub(super) fn is_passthrough(&self) -> bool {
        matches!(self.mode, Mode::Passthrough)
    }

    pub(super) fn buffered_reasoning_milli_tokens(&self) -> u64 {
        match self.mode {
            Mode::Capture {
                reasoning_milli_tokens,
                mirrored_milli_tokens,
                ..
            } => reasoning_milli_tokens.saturating_sub(mirrored_milli_tokens),
            Mode::Passthrough => 0,
        }
    }

    /// Feed a content chunk and return `(reasoning, content)` as owned strings.
    /// Passthrough callers can bypass this method to avoid copying the chunk.
    pub(super) fn push(&mut self, chunk: &str) -> (String, String) {
        self.push_with_reasoning(chunk, "", "")
    }

    /// Independent reasoning confirms mirrored capture and retires duplicate
    /// watchdog activity, but is never removed from the reasoning channel.
    pub(super) fn push_with_reasoning(
        &mut self,
        chunk: &str,
        previous_reasoning: &str,
        reasoning_delta: &str,
    ) -> (String, String) {
        let Mode::Capture {
            reasoning_end,
            reasoning_milli_tokens,
            mirrored_end,
            mirrored_milli_tokens,
            released_bytes,
            confirmed_reasoning,
        } = &mut self.mode
        else {
            return (String::new(), chunk.to_string());
        };

        self.buffer.push_str(chunk);

        // Compare only the unmatched suffix. Both offsets follow matching UTF-8
        // characters, so slicing is safe even when channels split chunks differently.
        if *mirrored_end >= *released_bytes {
            let buffer_start = *mirrored_end - *released_bytes;
            let prior = previous_reasoning.get(*mirrored_end..).unwrap_or("");
            let delta_start = mirrored_end.saturating_sub(previous_reasoning.len());
            let delta = reasoning_delta.get(delta_start..).unwrap_or("");
            for (captured, independent) in self.buffer[buffer_start..]
                .chars()
                .zip(prior.chars().chain(delta.chars()))
            {
                if captured != independent {
                    break;
                }
                *mirrored_end += captured.len_utf8();
                *mirrored_milli_tokens += if captured.is_ascii() { 250 } else { 1000 };
            }
            let stable_len = self.buffer.len() - marker_prefix_suffix_len(&self.buffer, CLOSE_TAG);
            if stable_len > 0 && *mirrored_end >= *released_bytes + stable_len {
                *confirmed_reasoning = true;
            }
        }

        // Search only new text and the previous partial closing tag.
        let search_start = *reasoning_end;
        let region = &self.buffer[search_start..];
        if let Some(rel) = region.find(CLOSE_TAG) {
            let idx = search_start + rel;
            let reasoning = self.buffer[..idx].to_string();
            let content = self.buffer[idx + CLOSE_TAG_LEN..].to_string();
            self.buffer.clear();
            self.mode = Mode::Passthrough;
            return (reasoning, content);
        }
        // A closing tag in an oversized chunk still takes precedence over fallback.
        if self.buffer.len() > CAPTURE_LIMIT {
            return self.abort();
        }

        *reasoning_end = self.buffer.len() - marker_prefix_suffix_len(region, CLOSE_TAG);
        *reasoning_milli_tokens = reasoning_milli_tokens.saturating_add(
            reasoning_text_milli_tokens(&self.buffer[search_start..*reasoning_end]),
        );
        (String::new(), String::new())
    }

    /// Drain the bounded buffer. Only unconfirmed capture becomes passthrough;
    /// confirmed reasoning remains captured until a closing tag or stream end.
    pub(super) fn abort(&mut self) -> (String, String) {
        if let Mode::Capture {
            reasoning_end,
            reasoning_milli_tokens,
            mirrored_end,
            mirrored_milli_tokens,
            released_bytes,
            confirmed_reasoning: true,
        } = &mut self.mode
        {
            // Keep a partial closing tag so a later chunk can still end capture.
            let keep = marker_prefix_suffix_len(&self.buffer, CLOSE_TAG);
            let tail = self.buffer.split_off(self.buffer.len() - keep);
            let reasoning = std::mem::replace(&mut self.buffer, tail);
            *released_bytes += reasoning.len();
            // Mirror offsets are absolute over the whole captured stream. Rebase
            // the match cursor to the new buffer origin so mirror matching and
            // activity retirement resume once a lagging reasoning channel catches up.
            *mirrored_end = *released_bytes;
            *reasoning_end = 0;
            *reasoning_milli_tokens = 0;
            *mirrored_milli_tokens = 0;
            return (reasoning, String::new());
        }
        let content = std::mem::take(&mut self.buffer);
        self.mode = Mode::Passthrough;
        (String::new(), content)
    }

    /// End capture, preserving unconfirmed fallback but withholding known reasoning.
    pub(super) fn flush(&mut self) -> (String, String) {
        let confirmed = matches!(
            self.mode,
            Mode::Capture {
                confirmed_reasoning: true,
                ..
            }
        );
        self.mode = Mode::Passthrough;
        let text = std::mem::take(&mut self.buffer);
        if confirmed {
            (text, String::new())
        } else {
            (String::new(), text)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_when_not_armed_is_noop() {
        let mut d = ContentThinkDemuxer::new();
        // 未 arm：即便 content 里含 </think> 也原样直通，其它模型行为不变。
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
        // 预填模板：无 <think> 开标签，仅悬空 </think> 收尾。
        assert_eq!(
            d.push("let me think</think>## Final answer"),
            ("let me think".to_string(), "## Final answer".to_string())
        );
        // 闭合后转直通：后续 chunk 全部作为可见正文。
        assert_eq!(d.push(" more"), (String::new(), " more".to_string()));
    }

    #[test]
    fn withholds_until_close_tag_then_commits() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // 捕获态：不增量吐出，整段缓冲（withhold）。
        assert_eq!(d.push("reasoning "), (String::new(), String::new()));
        assert_eq!(d.push("part</thi"), (String::new(), String::new()));
        // </think> 跨 chunk 补齐：一次性提交全部推理 + 正文。
        assert_eq!(
            d.push("nk>done"),
            ("reasoning part".to_string(), "done".to_string())
        );
    }

    #[test]
    fn flush_returns_buffered_as_content_when_no_close_tag() {
        // 核心安全测试：arm 判定错误或流中断时，</think> 从未到达，
        // 整段缓冲必须按 content 回退，绝不丢失进 reasoning。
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
        // 闭合后 flush 无残留。
        assert_eq!(d.flush(), (String::new(), String::new()));
    }

    #[test]
    fn close_tag_at_start_yields_empty_reasoning() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // </think> 在最前面：推理为空，全部是正文。
        assert_eq!(
            d.push("</think>immediate answer"),
            (String::new(), "immediate answer".to_string())
        );
    }

    #[test]
    fn capture_limit_aborts_as_content() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // 喂入超过 CAPTURE_LIMIT 的内容（不含 </think>）：超限后放弃捕获，按正文冲刷。
        let big = "x".repeat(CAPTURE_LIMIT + 1);
        let (reasoning, content) = d.push(&big);
        assert!(reasoning.is_empty());
        assert_eq!(content.len(), CAPTURE_LIMIT + 1);
        // 后续 chunk 直通。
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
    fn confirmed_mirror_flushes_as_reasoning_without_close_tag() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        assert_eq!(
            d.push_with_reasoning("思", "", "思思"),
            (String::new(), String::new())
        );
        assert_eq!(
            d.push_with_reasoning("思考", "思思", "考"),
            (String::new(), String::new())
        );
        assert_eq!(d.buffered_reasoning_milli_tokens(), 0);
        assert_eq!(d.flush(), ("思思考".to_string(), String::new()));
        assert!(d.is_passthrough());
    }

    #[test]
    fn confirmed_capture_limit_keeps_split_closing_tag_private() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        let reasoning = "x".repeat(CAPTURE_LIMIT + 1);
        let input = format!("{reasoning}</thi");
        assert_eq!(
            d.push_with_reasoning(&input, "", &reasoning),
            (reasoning, String::new())
        );
        assert!(!d.is_passthrough());
        assert_eq!(d.push("nk>answer"), (String::new(), "answer".to_string()));
        assert!(d.is_passthrough());
    }

    #[test]
    fn confirmed_abort_rebases_mirror_tracking_after_lagging_reasoning() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // A mirrored prefix confirms the capture before any closing tag arrives.
        assert_eq!(
            d.push_with_reasoning("abc", "", "abc"),
            (String::new(), String::new())
        );
        // Content keeps arriving while the independent reasoning channel lags;
        // crossing the capture limit drains the confirmed prefix.
        let lagging = "x".repeat(CAPTURE_LIMIT);
        let (released, content) = d.push_with_reasoning(&lagging, "abc", "");
        assert_eq!(content, "");
        assert_eq!(released.len(), "abc".len() + CAPTURE_LIMIT);
        // Once the independent channel catches up, mirrored bytes are retired
        // from buffered watchdog activity again instead of staying unretired.
        let (_, content) = d.push_with_reasoning("yz", "abc", &format!("{lagging}yz"));
        assert_eq!(content, "");
        assert_eq!(d.buffered_reasoning_milli_tokens(), 0);
        assert_eq!(d.flush(), ("yz".to_string(), String::new()));
    }

    #[test]
    fn unconfirmed_partial_mirror_preserves_content_fallback() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        assert_eq!(
            d.push_with_reasoning("I answer", "", "I think"),
            (String::new(), String::new())
        );
        assert_eq!(d.flush(), (String::new(), "I answer".to_string()));
    }

    #[test]
    fn only_first_close_tag_splits() {
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // 首个 </think> 拆分后转直通，第二个 </think> 作为普通正文。
        assert_eq!(
            d.push("think</think>text</think>more"),
            ("think".to_string(), "text</think>more".to_string())
        );
    }

    #[test]
    fn chinese_reasoning_byte_offset_does_not_panic() {
        // 回归：旧缓冲以多字节字符结尾时，search_start = old_len - 7 可能落在
        // UTF-8 字符内部，直接 `&buffer[search_start..]` 会 panic（真实崩溃：
        // 预填 </think> 路径 + 中文推理链）。floor_char_boundary 修正到字符边界后，
        // 搜索区域略变大但不会漏检。
        let mut d = ContentThinkDemuxer::new();
        d.arm();
        // 8 个汉字 = 24 字节，末尾字符位于字节 21..24。
        assert_eq!(d.push("一二三四五六七八"), (String::new(), String::new()));
        // 第二次 push 后 search_start = 24 - 7 = 17，落在「六」(15..18) 内部。
        assert_eq!(
            d.push("</think>abcd"),
            ("一二三四五六七八".to_string(), "abcd".to_string())
        );
    }
}
