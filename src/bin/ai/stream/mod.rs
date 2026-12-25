#[cfg(unix)]
pub(in crate::ai) mod child_pipe;
mod extract;
mod framing;
mod inline_recovery;
mod normalize;
mod render;
mod runtime;
pub(crate) mod side_note_input;
mod splitter;
mod state;
mod wire_log;

const CONTEXT_CHECKPOINT_OPEN: &str = "<context_checkpoint>";
const CONTEXT_CHECKPOINT_CLOSE: &str = "</context_checkpoint>";

/// Terminal projection for text that never went through the streaming path: a
/// machine-checked `<audit_report>` envelope is replaced by the same notice the
/// stream projection shows, while canonical history keeps the original bytes.
pub(crate) fn hide_audit_report(text: &str) -> String {
    let mut filter = state::HiddenRegionTerminalFilter::replace(
        crate::ai::types::AUDIT_REPORT_OPEN,
        crate::ai::types::AUDIT_REPORT_CLOSE,
        state::AUDIT_REPORT_HIDDEN_NOTICE,
    );
    let mut out = filter.push(text);
    out.push_str(&filter.flush());
    out
}

/// The body the terminal actually shows: image digests and audit envelopes are
/// model/machine content and never reach the screen, so every "what the user just
/// read" computation (dedup candidates, failure echoes) projects through here.
/// Canonical history keeps the original bytes.
pub(crate) fn project_visible_body(text: &str) -> String {
    strip_context_checkpoint_blocks(&hide_audit_report(
        &crate::ai::request::strip_digest_blocks(text),
    ))
}

/// Streaming routes both wrapped and bare `context_checkpoint` blocks into
/// hidden metadata so their bodies are saved as checkpoints. This terminal
/// projection covers text that never went through the streaming path and legacy
/// messages whose canonical history kept the original bytes.
pub(crate) fn strip_context_checkpoint_blocks(text: &str) -> String {
    let mut filter = state::HiddenRegionTerminalFilter::strip(
        CONTEXT_CHECKPOINT_OPEN,
        CONTEXT_CHECKPOINT_CLOSE,
    );
    let mut out = filter.push(text);
    out.push_str(&filter.flush());
    out
}

pub(super) use render::markdown::MarkdownStreamRenderer;
#[cfg(any(feature = "serve", feature = "serve-client"))]
pub(in crate::ai) use render::markdown::terminal_cell_width;
pub(in crate::ai) use render::markdown::{
    clamp_line_to_terminal_row_with_reserve, raw_terminal_cols,
};

pub(in crate::ai) fn resolve_thinking_fold_max_visible_lines(
    is_tty: bool,
    raw: Option<&str>,
) -> usize {
    runtime::resolve_thinking_fold_max_visible_lines(is_tty, raw)
}

pub(in crate::ai) const PROVIDER_CONTROL_LEAK_FINISH_REASON: &str = "provider_control_leak";

use crate::ai::{
    request::StreamChunk,
    types::{App, StreamResult},
};

/// Renders a complete block of Markdown text to stdout in one go (used in
/// non-streaming scenarios, such as `-ns` search results).
pub(crate) fn render_markdown_block(text: &str) -> std::io::Result<()> {
    use std::io::IsTerminal;
    let tty = std::io::stdout().is_terminal();
    let mut renderer = MarkdownStreamRenderer::new_with_tty(tty);
    renderer.write_block(text, false)?;
    renderer.flush_pending()
}

pub(super) fn extract_chunk_text(
    chunk: &StreamChunk,
    thinking_tag: &str,
    end_thinking_tag: &str,
    thinking_open: &mut bool,
) -> String {
    extract::extract_chunk_text(chunk, thinking_tag, end_thinking_tag, thinking_open)
}

pub(super) async fn stream_response(
    app: &mut App,
    response: &mut reqwest::Response,
    current_history: &mut String,
    terminal_dedupe_candidate: Option<&str>,
    attempt_progress: &mut bool,
) -> Result<StreamResult, Box<dyn std::error::Error>> {
    runtime::stream_response(
        app,
        response,
        current_history,
        terminal_dedupe_candidate,
        attempt_progress,
    )
    .await
}

pub(super) fn line_looks_like_table_preview(line: &str) -> bool {
    render::table::line_looks_like_table_preview(line)
}

fn render_math_tex_to_unicode(s: &str) -> String {
    render::math::render_math_tex_to_unicode(s)
}

#[cfg(test)]
mod tests {
    use super::{project_visible_body, strip_context_checkpoint_blocks};

    #[test]
    fn bare_context_checkpoint_blocks_are_not_visible_body() {
        let checkpoint =
            "<context_checkpoint>\nsummary: Located the gate.\nNext: relax it.\n</context_checkpoint>";
        assert_eq!(strip_context_checkpoint_blocks(checkpoint), "");
        let body = format!("{checkpoint}\n\nDone.");
        assert_eq!(strip_context_checkpoint_blocks(&body), "\n\nDone.");
        assert_eq!(project_visible_body(&body), "\n\nDone.");
    }

    #[test]
    fn unclosed_context_checkpoint_is_restored() {
        let text = "Done.\n<context_checkpoint>\nsummary: still streaming";
        // Like the digest filter, an unclosed region drops only its marker and
        // keeps the staged body so narration never vanishes mid-stream.
        assert_eq!(
            strip_context_checkpoint_blocks(text),
            "Done.\n\nsummary: still streaming"
        );
    }
}
