    use super::*;
    use crate::ai::stream::render::inline::terminal_display_width;
    use crate::ai::test_support::ENV_LOCK;

    fn env_guard() -> std::sync::MutexGuard<'static, ()> {
        ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn strip_ansi_for_test(s: &str) -> String {
        let bytes = s.as_bytes();
        let mut out = String::with_capacity(s.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                i += 2;
                while i < bytes.len() {
                    let b = bytes[i];
                    i += 1;
                    if (b as char) >= '@' && (b as char) <= '~' {
                        break;
                    }
                }
                continue;
            }
            let Some(ch) = s[i..].chars().next() else {
                break;
            };
            if ch != '\r' {
                out.push(ch);
            }
            i += ch.len_utf8();
        }
        out
    }

    #[test]
    fn prose_palette_applies_after_list_and_quote_markers() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        for (source, expected) in [
            ("正文", "正文\n"),
            ("1. 正文", "1. 正文\n"),
            ("  - 正文", "  • 正文\n"),
            ("- [ ] 正文", "○ 正文\n"),
            ("- [x] 正文", "✓ 正文\n"),
        ] {
            let out = renderer.consume_line(source, false);
            assert_eq!(strip_ansi_for_test(&out), expected);
            assert!(out.ends_with(&format!("{}正文\x1b[0m\n", theme::current().markdown_body)));
        }
        let quote = renderer.consume_line("> 引用", false);
        assert_eq!(strip_ansi_for_test(&quote), "▍ 引用\n");
        assert!(quote.contains(&format!("{}引用", theme::current().accent_muted)));
    }

    #[test]
    fn headings_use_a_warm_hierarchy_without_changing_structure() {
        for level in 1..=6 {
            let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
            renderer.bol = true;
            let out = renderer.consume_line(&format!("{} 标题", "#".repeat(level)), false);
            assert!(out.contains(&format!(
                "\x1b[1m{}标题",
                theme::current().markdown_heading
            )));
            let expected = match level {
                1 => "标题\n━━━\n",
                2 => "标题\n───\n",
                _ => "标题\n",
            };
            assert_eq!(strip_ansi_for_test(&out), expected);
        }
    }

    #[test]
    fn streaming_preview_and_repaint_share_body_color_including_buffered_prefixes() {
        for dimmed in [false, true] {
            for source in ["正文", "  正文", "$PATH"] {
                let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
                let mut preview = String::new();
                for ch in source.chars() {
                    preview.push_str(
                        &renderer
                            .write_chunk_for_test(&ch.to_string(), dimmed)
                            .unwrap(),
                    );
                }
                let base = if dimmed {
                    theme::current().accent_muted
                } else {
                    theme::current().markdown_body
                };
                assert_eq!(preview, format!("{base}{source}"));
                let repaint = renderer.flush_pending_for_test().unwrap();
                assert!(repaint.contains(&base));
                assert!(repaint.ends_with("\x1b[0m\n"));
                assert!(renderer.flush_pending_for_test().unwrap().is_empty());
            }
        }
    }

    #[test]
    fn prose_palette_does_not_replace_code_highlighting_or_status_colors() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        renderer.consume_line("```rust", false);
        assert_eq!(
            renderer.consume_line("let x = 1;", false),
            format!(
                "{}{}\x1b[0m\n",
                theme::current().code_background,
                highlight_code_line("let x = 1;", Some("rust"))
            )
        );
        let status = renderer.consume_line(END_THINKING_TAG_TEXT, false);
        assert_eq!(status, format!("{}✓ thinking\x1b[0m\n", theme::current().accent_muted));
    }

    #[test]
    fn consume_line_move_up_matches_preview_height() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "6") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        renderer.set_line_preview_height(1);
        let out = renderer.consume_line("**hello**", true);
        assert!(out.contains("\x1b[1A\r\x1b[0J"));
        assert!(!out.contains("\x1b[2A\r\x1b[0J"));
    }

    #[test]
    fn test_write_chunk_preview_height() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "10") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.write_chunk_for_test("123456789012345", false);
        let first_height = renderer.line_preview_height();
        assert!(first_height >= 1);

        let _ = renderer.write_chunk_for_test("678901", false);
        assert!(renderer.line_preview_height() >= first_height);
    }

    #[test]
    fn test_pending_header_restore() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let _ = renderer.consume_line("| Header A | Header B |", false);
        let _ = renderer.consume_line("Not a separator", false);
    }

    #[test]
    fn plain_body_is_emitted_before_stream_finish_and_not_repeated_on_flush() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);

        let streamed = renderer
            .write_chunk_for_test("正文实时输出\n", false)
            .unwrap();
        let mut grid = VtGrid::new(80);
        grid.feed(&streamed);
        assert_eq!(
            grid.screen()
                .into_iter()
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>(),
            vec!["正文实时输出".to_string()],
            "plain body must already be visible before stream finish"
        );

        let flushed = renderer.flush_pending_for_test().unwrap();
        grid.feed(&flushed);
        assert_eq!(
            grid.screen()
                .into_iter()
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>(),
            vec!["正文实时输出".to_string()],
            "plain body must not appear twice when the stream finishes"
        );
    }

    #[test]
    fn pending_header_flush_rewrites_to_plain_markdown_line() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "80") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        renderer.bol = true;

        let first = renderer
            .write_chunk_for_test("| **Header** | Value |\n", false)
            .unwrap();
        assert!(
            strip_ansi_for_test(&first).contains("生成表格中"),
            "suspected header should emit the placeholder; got {first:?}"
        );

        // End of stream without a separator row -- it is just ordinary text containing `|`. flush first uses a definite 1-line
        // cursor-up to clear the placeholder, then emits it as an ordinary line; apart from clearing the placeholder there is no cursor-up rewrite.
        let flushed = renderer.flush_pending_for_test().unwrap();
        assert!(
            flushed.starts_with("\x1b[1A\r\x1b[0J"),
            "flush must first clear the 1-line placeholder; got {flushed:?}"
        );
        let after_clear = &flushed["\x1b[1A\r\x1b[0J".len()..];
        assert!(
            !after_clear.contains("A\r\x1b[0J"),
            "buffered plain line must not use table-height cursor-up rewrite; got {flushed:?}"
        );

        let visible = strip_ansi_for_test(&flushed);
        assert_eq!(visible, "| Header | Value |\n");
    }

    #[test]
    fn trailing_blank_lines_are_dropped_on_flush() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "40") };
        let stream = render_full_stream("done\n\n\n", false);
        let mut grid = VtGrid::new(40);
        grid.feed(&stream);
        let non_empty: Vec<String> = grid
            .screen()
            .into_iter()
            .filter(|line| !line.is_empty())
            .collect();
        assert_eq!(non_empty, vec!["done".to_string()]);
    }

    #[test]
    fn interior_blank_lines_are_preserved_when_content_follows() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "40") };
        let stream = render_full_stream("first\n\nsecond\n", false);
        let mut grid = VtGrid::new(40);
        grid.feed(&stream);
        let screen = grid.screen();
        let trimmed: Vec<&String> = screen
            .iter()
            .rev()
            .skip_while(|line| line.is_empty())
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let joined: Vec<&str> = trimmed.iter().map(|s| s.as_str()).collect();
        assert_eq!(joined, vec!["first", "", "second"]);
    }

    #[test]
    fn code_block_keeps_inner_indentation_without_visible_gutter() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "40") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.consume_line("```rust", false);
        let out = renderer.consume_line("    let x = 1;", false);

        let visible = strip_ansi_for_test(&out);
        assert_eq!(visible, "    let x = 1;\n");
    }

    #[test]
    fn code_block_nested_indent_is_stable() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "40") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.consume_line("  ```rust", false);
        let out = renderer.consume_line("      let x = 1;", false);

        let visible = strip_ansi_for_test(&out);
        assert_eq!(visible, "      let x = 1;\n");
    }

    #[test]
    fn task_list_uses_minimal_markers_instead_of_emoji() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);

        let checked = renderer.consume_line("- [x] done", false);
        let unchecked = renderer.consume_line("- [ ] todo", false);

        let checked_visible = strip_ansi_for_test(&checked);
        let unchecked_visible = strip_ansi_for_test(&unchecked);
        assert!(checked_visible.contains("✓ done"));
        assert!(unchecked_visible.contains("○ todo"));
        assert!(!checked_visible.contains("✅"));
        assert!(!unchecked_visible.contains("⬜"));
    }

    #[test]
    fn blockquote_and_rule_render_with_cleaner_structure() {
        // Fix the COLUMNS fallback under the shared environment lock so the
        // rule-length assertion does not depend on another test's environment changes.
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "200") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);

        let quote = renderer.consume_line("> note", false);
        let rule = renderer.consume_line("---", false);

        let quote_visible = strip_ansi_for_test(&quote);
        let rule_visible = strip_ansi_for_test(&rule);
        assert!(quote_visible.contains("▍ note"));
        assert_eq!(rule_visible, format!("{}\n", "─".repeat(28)));
    }

    #[test]
    fn thinking_markers_render_cleanly_without_leaking_ansi_bytes() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);

        let start = renderer.consume_line(THINKING_TAG_TEXT, false);
        let end = renderer.consume_line(END_THINKING_TAG_TEXT, false);

        let start_visible = strip_ansi_for_test(&start);
        let end_visible = strip_ansi_for_test(&end);
        assert_eq!(start_visible, "○ thinking\n");
        assert_eq!(end_visible, "✓ thinking\n");
    }

    #[test]
    fn inner_info_fence_is_content_not_closer() {
        // Mirrors a model dump that nests fences: an outer ```text block wrapping
        // inner ```think / ```dependency / ```python fences. CommonMark closers
        // carry no info string, so inner fence lines stay content of the open
        // block; only bare ``` lines are boundaries.
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        assert!(renderer.consume_line("```text", false).contains("╭─ text"));
        let inner = renderer.consume_line("```think", false);
        // Syntax highlighting injects ANSI codes inside the backtick run, so
        // assert on behavior (no border, block still open) not on the literal.
        assert!(!inner.contains("╰"), "inner info fence must not close: {inner}");
        assert_eq!(renderer.code_block_lang(), Some("text"));
        assert!(renderer.consume_line("```", false).contains("╰"));
        assert_eq!(renderer.code_block_lang(), None);
        // The next info-fence line opens its own block as usual.
        assert!(renderer.consume_line("```python", false).contains("╭─ python"));
    }

    #[test]
    fn backtick_fence_with_backticks_in_info_is_not_a_fence() {
        // A paragraph line like ````think`/```dependency`/```python` (4-backtick
        // run, backticks in the would-be info string) is not a fence per
        // CommonMark: it must render as ordinary text and never open a code box
        // that swallows the rest of the message.
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let out = renderer.consume_line("````think`/```dependency`/```python` 各 1 次", false);
        assert!(!out.contains("╭─"), "must not open a code block: {out}");
        assert_eq!(renderer.code_block_lang(), None);
        // Following markdown keeps rendering as markdown (not code content).
        let heading = renderer.consume_line("## 结论", false);
        assert!(heading.contains("结论"), "heading must stay a heading: {heading}");
        assert!(!heading.contains("╭─"), "heading must not enter a code box: {heading}");
        assert_eq!(renderer.code_block_lang(), None);
    }

    #[test]
    fn shorter_bare_fence_does_not_close_longer_fence() {
        // ```` opens a run-4 fence; a bare ``` inside is content (CommonMark:
        // the closer's run must be at least as long as the opener's).
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        assert!(renderer.consume_line("````text", false).contains("╭─ text"));
        let inner = renderer.consume_line("```", false);
        assert!(!inner.contains("╰"), "3-backtick run must not close: {inner}");
        assert_eq!(renderer.code_block_lang(), Some("text"));
        assert!(renderer.consume_line("````", false).contains("╰"));
        assert_eq!(renderer.code_block_lang(), None);
    }

    #[test]
    fn nested_fence_dump_keeps_content_inside_boxes() {
        // Serializes against tests that mutate COLUMNS: a narrow width wraps the
        // fixture lines and breaks the substring-position assertions below.
        let _guard = env_guard();
        // Content must stay between its block's borders even when info fences are nested.
        let text = concat!(
            "```text\n",
            "```think\n",
            "用户输入仅为问候\n",
            "```\n",
            "\n",
            "```dependency\n",
            "{}\n",
            "```\n",
            "\n",
            "```python\n",
            "return \"hi\"\n",
            "```\n",
        );
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let out = renderer.write_block_for_test(text, false).unwrap();
        let text_open = out.find("╭─ text").expect("text block opens");
        let para = out.find("用户输入仅为问候").expect("paragraph present");
        let first_close = out.find("╰").expect("text block closes");
        assert!(
            text_open < para && para < first_close,
            "paragraph must render inside the text box"
        );
        let dep_open = out.find("╭─ dependency").expect("dependency opens");
        let brace = out.find("{}").expect("content present");
        let dep_close = out[first_close + "╰".len()..]
            .find("╰")
            .map(|i| i + first_close + 1)
            .expect("dependency closes");
        assert!(dep_open < brace && brace < dep_close);
        let py_open = out.find("╭─ python").expect("python opens");
        // Keyword coloring may split `return "hi"` with ANSI codes; the token
        // itself stays contiguous.
        let ret = out.find("return").expect("return present");
        let last_close = out.rfind("╰").expect("python closes");
        assert!(py_open < ret && ret < last_close);
        assert_eq!(renderer.code_block_lang(), None);
    }

    #[test]
    fn unclosed_fence_swallows_rest_like_commonmark() {
        // CommonMark leaves an unclosed block open through end of input.
        let text = "done\n\n```\nstill code\n";
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let out = renderer.write_block_for_test(text, false).unwrap();
        let open = out.find("╭─ code").expect("stray fence opens");
        let body = out.find("still").expect("tail present");
        assert!(open < body);
        assert!(!out.contains("╰"), "no closer follows: {out}");
        // A bare ``` stores lang None; the "code" label is display-only, and the
        // open-marker/no-border ordering above already proves the block is open.
    }

    #[test]
    fn thinking_marker_breaks_out_of_code_block_rendering() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);

        let _ = renderer.consume_line("```rust", false);
        let out = renderer.consume_line(END_THINKING_TAG_TEXT, false);

        let visible = strip_ansi_for_test(&out);
        assert_eq!(visible, "✓ thinking\n");
    }

    #[test]
    fn unfinished_line_state_tracks_pending_inline_content() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);

        renderer.write_chunk_for_test("hello", false).unwrap();
        assert!(renderer.has_unfinished_line());

        renderer.write_chunk_for_test("\n", false).unwrap();
        assert!(!renderer.has_unfinished_line());
    }

    #[test]
    fn html_code_block_preview_height_matches_plain_width_without_gutter() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "7") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);

        let _ = renderer.consume_line("```html", false);
        renderer.write_chunk_for_test("<x>", false).unwrap();

        assert!(
            renderer.line_preview_height() == live_preview_cursor_rows("<x>"),
            "code-block preview height should match the visible code width when gutter is hidden"
        );
    }

    #[test]
    fn html_code_block_line_remains_visible_after_rewrite() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "16") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.consume_line("```html", false);
        let out = renderer.consume_line(r#"<div class="input-area"></div>"#, true);

        let visible = strip_ansi_for_test(&out);
        let flattened = visible.replace('\n', "");
        assert_eq!(flattened, r#"<div class="input-area"></div>"#);
        assert!(visible.lines().count() > 1, "{visible:?}");
        assert!(!visible.contains('│'), "{visible:?}");
    }

    #[test]
    fn live_preview_cursor_rows_counts_exact_width_cjk_boundary() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "20") };
        assert_eq!(live_preview_cursor_rows("你好你好你好你好你好"), 1);
    }

    #[test]
    fn live_preview_cursor_rows_counts_box_drawing_as_single_width() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "20") };

        assert_eq!(live_preview_cursor_rows("─".repeat(20).as_str()), 1);
        assert_eq!(live_preview_cursor_rows("─".repeat(21).as_str()), 2);
    }

    #[test]
    fn exact_width_cjk_preview_updates_renderer_height_to_one_row() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "20") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        renderer
            .write_chunk_for_test("你好你好你好你好你好", true)
            .unwrap();

        assert_eq!(renderer.line_preview_height(), 1);
    }

    #[test]
    fn exact_width_cjk_rewrite_moves_up_one_row() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "20") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        renderer.set_line_preview_height(1);

        let out = renderer.consume_line("你好你好你好你好你好", true);
        assert!(out.contains("\x1b[1A\r\x1b[0J"), "{out:?}");
        assert!(!out.contains("\x1b[2A\r\x1b[0J"), "{out:?}");
    }

    #[test]
    fn code_block_long_line_wraps_without_gutter_prefix() {
        let _guard = env_guard();
        // Pin a terminal width narrower than the input to exercise wrapping without a gutter.
        unsafe { std::env::set_var("COLUMNS", "30") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.consume_line("```text", false);

        // 30 characters exceed the current content width, forcing a wrap to two lines.
        let out = renderer.consume_line(&"a".repeat(30), false);
        let visible = strip_ansi_for_test(&out);
        let lines = visible.lines().collect::<Vec<_>>();

        assert!(
            lines.len() >= 2,
            "expected wrap to >=2 lines, got {lines:?}"
        );
        // After joining all lines, the character count must still equal the input (wrapping only, no characters lost).
        let joined: String = lines.concat();
        assert_eq!(joined, "a".repeat(30));
    }

    #[test]
    fn code_block_streaming_preview_wraps_before_newline() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "30") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.consume_line("```text", false);

        renderer
            .write_chunk_for_test(&"a".repeat(30), false)
            .unwrap();

        assert!(
            renderer.line_preview_height() >= 2,
            "expected preview height >=2, got {}",
            renderer.line_preview_height()
        );
    }

    #[test]
    fn optional_code_block_gutter_still_renders_line_numbers() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "40") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        renderer.set_show_line_gutter(true);
        let _ = renderer.consume_line("```rust", false);

        let out = renderer.consume_line("let x = 1;", false);
        let visible = strip_ansi_for_test(&out);

        assert!(visible.starts_with("  1 │let x = 1;"), "{visible:?}");
    }

    #[test]
    fn nested_code_block_streaming_preview_does_not_double_emit_block_indent() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "40") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.consume_line("  ```rust", false);

        let streamed = renderer
            .write_chunk_for_test("      if len", false)
            .unwrap();
        let visible = strip_ansi_for_test(&streamed);

        assert!(
            visible.starts_with("      if len"),
            "streamed preview should render the source line verbatim once, got {visible:?}"
        );
        assert!(
            !visible.starts_with("            "),
            "block_indent must not be emitted twice during realtime preview, got {visible:?}"
        );
        assert_eq!(renderer.line_preview_height(), 1);
    }

    #[test]
    fn nested_code_block_preview_height_matches_final_render_height() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "14") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let _ = renderer.consume_line("  ```rust", false);

        renderer
            .write_chunk_for_test("      if len_is_long", false)
            .unwrap();
        let streamed_height = renderer.line_preview_height();

        let final_out = renderer.consume_line("      if len_is_long", true);
        let move_up = format!("\x1b[{streamed_height}A\r\x1b[0J");
        assert!(
            final_out.contains(&move_up),
            "final rewrite must move the cursor up by exactly the streamed preview height \
             ({streamed_height}); got {final_out:?}"
        );
    }

    /// Minimal VT100 grid for streaming previews and cursor-up repainting.
    /// Handles CJK widths, CRLF, cursor-up, erase-to-end, and skips complete SGR
    /// sequences including truecolor parameters. Wide characters wrap early if
    /// only one column remains, matching terminal auto-wrap behavior.
    struct VtGrid {
        width: usize,
        rows: Vec<Vec<char>>,
        row: usize,
        col: usize,
    }

    impl VtGrid {
        fn new(width: usize) -> Self {
            Self {
                width,
                rows: vec![vec![' '; width]],
                row: 0,
                col: 0,
            }
        }

        fn ensure_row(&mut self, r: usize) {
            while self.rows.len() <= r {
                self.rows.push(vec![' '; self.width]);
            }
        }

        fn newline(&mut self) {
            self.row += 1;
            self.col = 0;
            self.ensure_row(self.row);
        }

        fn put(&mut self, ch: char) {
            let w = terminal_cell_width(ch);
            if w == 0 {
                return;
            }
            if self.col + w > self.width {
                self.newline();
            }
            self.ensure_row(self.row);
            self.rows[self.row][self.col] = ch;
            for k in 1..w {
                if self.col + k < self.width {
                    self.rows[self.row][self.col + k] = '\0';
                }
            }
            self.col += w;
        }

        fn feed(&mut self, s: &str) {
            let mut chars = s.chars().peekable();
            while let Some(ch) = chars.next() {
                match ch {
                    '\n' => self.newline(),
                    '\r' => self.col = 0,
                    '\x1b' => {
                        if chars.peek() == Some(&'[') {
                            chars.next();
                            let mut num = String::new();
                            let mut final_byte = '\0';
                            for c in chars.by_ref() {
                                if ('@'..='~').contains(&c) {
                                    final_byte = c;
                                    break;
                                }
                                num.push(c);
                            }
                            let n: usize = num.parse().unwrap_or(0);
                            match final_byte {
                                'A' => self.row = self.row.saturating_sub(n.max(1)),
                                'J' => {
                                    // 0J: clear from the cursor to the end of the screen.
                                    for c in self.col..self.width {
                                        self.rows[self.row][c] = ' ';
                                    }
                                    let start = self.row + 1;
                                    self.rows.truncate(start.max(1));
                                    self.ensure_row(self.row);
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => self.put(ch),
                }
            }
        }

        fn screen(&self) -> Vec<String> {
            self.rows
                .iter()
                .map(|r| {
                    r.iter()
                        .filter(|c| **c != '\0')
                        .collect::<String>()
                        .trim_end()
                        .to_string()
                })
                .collect()
        }

        fn border_columns_by_row(&self) -> Vec<Vec<usize>> {
            self.rows
                .iter()
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter_map(|(idx, ch)| {
                            matches!(
                                ch,
                                '┌' | '┬' | '┐' | '├' | '┼' | '┤' | '└' | '┴' | '┘' | '│'
                            )
                            .then_some(idx)
                        })
                        .collect()
                })
                .collect()
        }
    }

    fn render_full_stream(markdown: &str, dimmed: bool) -> String {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let mut bytes = String::new();
        for ch in markdown.chars() {
            let mut buf = [0u8; 4];
            bytes.push_str(
                &renderer
                    .write_chunk_for_test(ch.encode_utf8(&mut buf), dimmed)
                    .unwrap(),
            );
        }
        bytes.push_str(&renderer.flush_pending_for_test().unwrap());
        bytes
    }

    fn render_full_block(markdown: &str, dimmed: bool) -> String {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let mut bytes = renderer.write_block_for_test(markdown, dimmed).unwrap();
        bytes.push_str(&renderer.flush_pending_for_test().unwrap());
        bytes
    }

    #[test]
    fn long_review_keeps_visible_text_and_wrapping_in_stream_and_block_output() {
        let _guard = env_guard();
        let markdown = "1. **[P1] `read_file` 仍会读取整行，长内容需要限制内存。**\n\n   证据: `src/bin/ai/tools/service/file.rs:42`，建议分块读取并保留完整内容。\n\n2. **[P2] 嵌套样式** 后的正文不应变亮。";
        for cols in [24, 80] {
            unsafe { std::env::set_var("COLUMNS", cols.to_string()) };
            let mut streamed = VtGrid::new(cols);
            streamed.feed(&render_full_stream(markdown, false));
            let mut blocked = VtGrid::new(cols);
            blocked.feed(&render_full_block(markdown, false));
            // Streamed mode may defer paragraph spacing until it sees the next
            // content line. Compare nonempty rows so this test isolates the
            // invariant relevant to palette changes: ANSI colors cannot alter
            // visible text or terminal wrapping.
            let streamed_rows = streamed
                .screen()
                .into_iter()
                .filter(|row| !row.is_empty())
                .collect::<Vec<_>>();
            let blocked_rows = blocked
                .screen()
                .into_iter()
                .filter(|row| !row.is_empty())
                .collect::<Vec<_>>();
            assert_eq!(streamed_rows, blocked_rows, "terminal width: {cols}");
            let text = blocked_rows.join("");
            assert!(text.contains("read_file"));
            // Continuation rows repeat the source indentation, so compare the
            // path with row-leading whitespace ignored.
            let compact: String = text.chars().filter(|ch| !ch.is_whitespace()).collect();
            assert!(
                compact.contains("src/bin/ai/tools/service/file.rs:42"),
                "wrapped text lost the path: {text:?}"
            );
            assert!(!text.contains("**"));
            assert!(!text.contains("38;2;"));
        }
    }

    #[test]
    fn long_prose_is_hard_wrapped_to_terminal_width() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "40") };
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let inputs = [
            "Q1: reaper 会不会误删“刚被复用”的会话——不成立，符合设计。poll (command_session.rs:455) 入口第一行就是 reap_idle() (:456)，之后才 lookup。",
            "## 这是一个很长的标题，用来确认标题也会按终端宽度拆分，而不是交给终端软换行。",
            "> 这是一段很长的引用，用来确认引用正文的续行会保持对齐，同时不会超过终端宽度。",
            "- 这是一个很长的列表项，用来确认列表正文的续行会保持悬挂缩进，同时不会超过终端宽度。",
        ];
        for input in inputs {
            let out = renderer.consume_line(input, false);
            let visible = strip_ansi_for_test(&out);
            let lines: Vec<_> = visible.lines().collect();
            assert!(!lines.is_empty(), "no output for {input:?}");
            for line in &lines {
                let width = terminal_display_width(line);
                assert!(
                    width <= 40,
                    "line exceeds terminal width ({width} > 40): {line:?}\nfull output:\n{visible}"
                );
            }
        }
        let prose = strip_ansi_for_test(&renderer.consume_line(inputs[0], false));
        assert!(prose.lines().count() > 1, "long prose stayed on one row: {prose:?}");
        assert!(prose.contains("reap_idle()"));
        assert!(prose.contains("command_session.rs:455"));
    }

    #[test]
    fn streamed_cjk_table_has_no_residual_fragments_on_screen() {
        let _guard = env_guard();

        let md = "\
下面是一个对照表，用来说明不同协议的默认 Endpoint 与典型后端服务的对应关系：
| 协议 | 默认 Endpoint | 典型后端 |
| --- | --- | --- |
| Compatible | dashscope.aliyuncs.com/compatible-mode | 阿里云百炼（DashScope）的 OpenAI 兼容模式 |
| OpenAi | api.openai.com/v1/chat/completions | OpenAI 官方 API |
";
        let para = "下面是一个对照表，用来说明不同协议的默认 Endpoint 与典型后端服务的对应关系：";

        for cols in [80usize, 72, 64, 60, 56, 52, 48] {
            unsafe { std::env::set_var("COLUMNS", cols.to_string()) };

            let stream = render_full_stream(md, false);
            let mut grid = VtGrid::new(cols);
            grid.feed(&stream);
            let screen = grid.screen();
            let joined: String = screen.join("");

            // The lead-in paragraph above the table must be preserved intact (cursor-up must not clear past its bounds).
            // The terminal may wrap by column width, so join all lines and compare against the original with newlines removed.
            let para_joined: String = para.chars().filter(|c| !c.is_whitespace()).collect();
            let screen_joined: String = joined.chars().filter(|c| !c.is_whitespace()).collect();
            assert!(
                screen_joined.contains(&para_joined),
                "COLUMNS={cols}: leading paragraph was clobbered:\n{}",
                screen.join("\n")
            );

            // The table area must not retain raw markdown preview fragments (bare `|`, as opposed to box-drawing `│`).
            // Residue means the cursor-up line count does not match the rendered line count and the preview was not fully overwritten.
            for line in &screen {
                if line.is_empty() || para.contains(line.trim()) {
                    continue;
                }
                assert!(
                    !line.contains('|'),
                    "COLUMNS={cols}: residual raw markdown pipe: {line:?}\nfull screen:\n{}",
                    screen.join("\n")
                );
            }
        }
    }

    #[test]
    fn table_placeholder_shows_while_buffering_then_clears_on_final_screen() {
        let _guard = env_guard();

        let md = "\
前言。
| 协议 | 默认 Endpoint |
| --- | --- |
| OpenAi | api.openai.com |
后记。
";
        for cols in [80usize, 60, 48] {
            unsafe { std::env::set_var("COLUMNS", cols.to_string()) };

            let stream = render_full_stream(md, false);
            // The buffering placeholder must appear in the raw output stream (no blank period while the table is generated).
            assert!(
                stream.contains("生成表格中"),
                "COLUMNS={cols}: placeholder should appear in the raw stream"
            );

            // But on the final screen after terminal rendering, the placeholder must be fully cleared with no residue.
            let mut grid = VtGrid::new(cols);
            grid.feed(&stream);
            let screen = grid.screen();
            for line in &screen {
                assert!(
                    !line.contains("生成表格中"),
                    "COLUMNS={cols}: placeholder leaked onto final screen: {line:?}\n{}",
                    screen.join("\n")
                );
            }
            // The finished boxed table and the surrounding text are all present.
            let joined = screen.join("\n");
            assert!(joined.contains('│'), "COLUMNS={cols}: missing box table");
            assert!(
                joined.contains("后记"),
                "COLUMNS={cols}: trailing text lost"
            );
        }
    }

    #[test]
    fn table_is_buffered_silently_and_flushed_once_without_cursor_up() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        renderer.bol = true;

        let header = renderer.consume_line("| Header | Value |", false);
        assert!(
            strip_ansi_for_test(&header).contains("生成表格中"),
            "header row should emit the single-line placeholder; got {header:?}"
        );
        assert_eq!(renderer.consume_line("| --- | --- |", false), "");
        assert_eq!(renderer.consume_line("| foo | bar |", false), "");

        // End of stream: first clear the placeholder with a definite 1-line cursor-up, then draw the finished boxed table once.
        // The only allowed cursor-up is `\x1b[1A` (placeholder clearing); there is never a multi-line rewrite by table height.
        let flushed = renderer.flush_pending_for_test().unwrap();
        assert!(
            flushed.starts_with("\x1b[1A\r\x1b[0J"),
            "flush must first clear the 1-line placeholder deterministically; got {flushed:?}"
        );
        let after_clear = &flushed["\x1b[1A\r\x1b[0J".len()..];
        assert!(
            !after_clear.contains("A\r\x1b[0J"),
            "table itself must be rendered once, not via cursor-up rewrite; got {flushed:?}"
        );
        let visible = strip_ansi_for_test(&flushed);
        assert!(
            visible.contains("Header") && visible.contains("foo") && visible.contains('│'),
            "flushed output must contain the full box-drawn table; got {visible:?}"
        );
    }

    #[test]
    fn heading_followed_by_cjk_table_leaves_no_raw_header_fragment() {
        let _guard = env_guard();

        let md = "\
## 常用选项

| 选项 | 作用 |
| --- | --- |
| -b a | 对所有行编号（包括空行），等价于 `cat -n` |
| -b t | 仅对非空行编号（默认行为） |
";

        for cols in [96usize, 80, 72, 64] {
            unsafe { std::env::set_var("COLUMNS", cols.to_string()) };

            let stream = render_full_stream(md, false);
            let mut grid = VtGrid::new(cols);
            grid.feed(&stream);
            let screen = grid.screen();

            assert!(
                !screen.iter().any(|line| line.contains("| 选项 | 作用 |")),
                "COLUMNS={cols}: raw table header leaked onto final screen:\n{}",
                screen.join("\n")
            );
        }
    }

    #[test]
    fn streamed_single_column_table_renders_as_table() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "64") };

        let md = "\
| 函数签名 |
| --- |
| `processOrder(orderId: string)` |
";
        let stream = render_full_stream(md, false);
        let mut grid = VtGrid::new(64);
        grid.feed(&stream);
        let screen = grid.screen();
        let joined = screen.join("\n");

        assert!(joined.contains('┌'), "{joined}");
        assert!(joined.contains('│'), "{joined}");
        assert!(
            !joined.contains("| 函数签名 |"),
            "raw single-column markdown table leaked:\n{joined}"
        );
    }

    #[test]
    fn table_literal_inside_inline_code_does_not_swallow_the_following_markdown() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "96") };

        // Regression: `<table` inside an inline code span matched like an HTML table opening tag,
        // so every following line was buffered into `html_table_buf` and finally dumped as raw
        // source — the heading kept its `###` and the markdown table below stayed unrendered.
        let md = "\
`html.rs:30` `line.to_lowercase().contains(\"<table\")`：无条件整行小写拷贝分配。

### 子标题

| 优先级 | 位置 |
| --- | --- |
| P0 | normalize.rs:87 |
";

        for (path, stream) in [
            ("stream", render_full_stream(md, false)),
            ("block", render_full_block(md, false)),
        ] {
            let mut grid = VtGrid::new(96);
            grid.feed(&stream);
            let screen = grid.screen().join("\n");

            assert!(
                !screen.contains("### 子标题"),
                "{path}: raw heading leaked:\n{screen}"
            );
            assert!(
                !screen.contains("| 优先级 | 位置 |"),
                "{path}: raw markdown table leaked:\n{screen}"
            );
            assert!(screen.contains("子标题"), "{path}: heading missing:\n{screen}");
            assert!(screen.contains('│'), "{path}: table not rendered:\n{screen}");
        }
    }

    #[test]
    fn html_table_buffering_only_starts_on_a_real_table_tag() {
        for line in [
            "`contains(\"<table\")` 是裸子串匹配",
            "用 `<table>` 标签包裹",
            "table_start = \"<table\"",
        ] {
            let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
            let _ = renderer.consume_line(line, false);
            assert!(
                !renderer.in_html_table,
                "{line:?} must not open an HTML table buffer"
            );
        }

        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let _ = renderer.consume_line("  <table border=1>", false);
        assert!(
            renderer.in_html_table,
            "a real tag must still start buffering"
        );
    }

    #[test]
    fn unclosed_html_table_fallback_keeps_raw_source_and_ends_on_a_fresh_row() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test("<table>\n<tr><td>1</td></tr>\n", false)
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = strip_ansi_for_test(&output);
        assert!(
            visible.contains("<table>"),
            "raw source must survive:\n{visible:?}"
        );
        assert!(
            visible.contains("<tr><td>1</td></tr>"),
            "raw rows must survive:\n{visible:?}"
        );
        assert!(
            visible.ends_with('\n'),
            "fallback must end its line so the input box anchors below the output:\n{visible:?}"
        );
    }

    #[test]
    fn block_render_bare_table_without_leading_pipe_uses_box_table() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "96") };

        let md = "\
对，除了模型层面的差异，其他全部一致。我逐项确认过：

维度 | 是否一致 | 说明
--- | --- | ---
tracing/telemetry 上报 | 一致 | 同一批 telemetry publisher
make_llm_call_publisher | 一致 | 同一条 on_call complete callback
";

        let stream = render_full_block(md, false);
        let mut grid = VtGrid::new(96);
        grid.feed(&stream);
        let screen = grid.screen();
        let joined = screen.join("\n");

        assert!(joined.contains('┌'), "{joined}");
        assert!(joined.contains('│'), "{joined}");
        assert!(joined.contains("tracing/telemetry 上报"), "{joined}");
        assert!(
            !joined.contains("维度 | 是否一致 | 说明"),
            "raw bare-table header leaked:\n{joined}"
        );
        assert!(
            !joined.contains("--- | --- | ---"),
            "raw bare-table separator leaked:\n{joined}"
        );
    }

    #[test]
    fn streamed_bare_table_without_leading_pipe_leaves_no_raw_header() {
        // Bare headers are echoed before the first pipe reveals a possible table.
        // Reclaim that preview before drawing the table so its raw header is not duplicated.
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "96") };

        let md = "\
对，除了模型层面的差异，其他全部一致。我逐项确认过：

维度 | 是否一致 | 说明
--- | --- | ---
tracing/telemetry 上报 | 一致 | 同一批 telemetry publisher
make_llm_call_publisher | 一致 | 同一条 on_call complete callback
";

        let stream = render_full_stream(md, false);
        let mut grid = VtGrid::new(96);
        grid.feed(&stream);
        let screen = grid.screen();
        let joined = screen.join("\n");

        assert!(joined.contains('┌'), "{joined}");
        assert!(joined.contains('│'), "{joined}");
        assert!(joined.contains("tracing/telemetry 上报"), "{joined}");
        // The lead-in paragraph must be preserved.
        assert!(
            joined.contains("其他全部一致"),
            "leading paragraph clobbered:\n{joined}"
        );
        // Raw markdown of the bare header/separator row (bare `|`) must not remain on screen.
        for line in &screen {
            if line.is_empty() || line.contains('│') {
                continue;
            }
            assert!(
                !line.contains('|'),
                "residual raw markdown pipe in streamed bare table: {line:?}\nfull screen:\n{joined}"
            );
        }
    }

    #[test]
    fn streamed_table_rewrite_clears_terminal_wrapped_previous_render() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "24") };

        let md = "\
        | 时间 | 代码位置 | 动作 |
        | --- | --- | --- |
        | 45.059 | aida/tools/data/df_to_chart.py:620 SimpleDfToChartTool.run | jinja 触发，goal=render_to_chart |
        | 45.060-081 | aeolus_llm/service/ada/renderers/viz_data.py:300 | 推断列类型，自动划分 dimension/metric |
";

        let stream = render_full_stream(md, false);
        let mut grid = VtGrid::new(24);
        grid.feed(&stream);
        let screen = grid.screen();
        let joined = screen.join("\n");
        // Continuation column blocks use ├ instead of ┌ for the top border, so count column blocks by the └ bottom border
        let table_count = joined.matches('└').count();
        let expected_table_count = table_column_ranges("", 3).len();

        assert_eq!(
            table_count, expected_table_count,
            "table rewrite should leave exactly the expected split column blocks on screen, got {table_count}, expected {expected_table_count}:\n{joined}"
        );
    }

    #[test]
    fn streamed_table_with_emoji_presentation_does_not_duplicate_header() {
        let _guard = env_guard();

        let md = "\
## 与 master / 线上兼容性评估

| 改动 | 兼容性 | 风险 |
| --- | --- | --- |
| _escape_sql_identifier_inner (v2) | ✅ 向后兼容 | 极低。正常字段名/ID 输出不变，只有包含特殊字符时才转义 |
| parse_where_clause | ✅ 向后兼容 | 低。仅在解析失败时回退，不影响正常路径 |
| build_query 组装逻辑 | ⚠️ 需回归 | 中。列顺序变化可能影响依赖隐式顺序的调用方 |
";
        for cols in [
            120usize, 110, 100, 96, 90, 88, 84, 80, 76, 72, 68, 64, 60, 56, 52, 48, 44, 40,
        ] {
            unsafe { std::env::set_var("COLUMNS", cols.to_string()) };
            let stream = render_full_stream(md, false);
            let mut grid = VtGrid::new(cols);
            grid.feed(&stream);
            let screen = grid.screen();
            let joined = screen.join("\n");

            let header_count = screen
                .iter()
                .filter(|line| {
                    line.contains("改动") && line.contains("兼容性") && line.contains("风险")
                })
                .count();
            let top_border_count = joined.matches('┌').count();
            let expected_tables = table_column_ranges("", 3).len();
            assert_eq!(
                header_count, expected_tables,
                "COLUMNS={cols}: header should appear once per split table (expected {expected_tables}), got {header_count}:\n{joined}"
            );
            assert_eq!(
                top_border_count, expected_tables,
                "COLUMNS={cols}: expected {expected_tables} top borders, got {top_border_count}:\n{joined}"
            );
        }
    }

    #[test]
    fn streamed_comparison_table_keeps_border_columns_aligned() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "96") };

        let md = "\
| | Skill 路由（已移除） | Agent 路由（已移除） |
| --- | --- | --- |
| 代码机制 | skill_runtime.rs -> prepare_skill_for_turn 仅保留显式 activate_skill | agent_routing.rs 自动路由已整体移除，agent 由显式 agent 字段或默认路由选择 |
";

        let stream = render_full_stream(md, false);
        let mut grid = VtGrid::new(96);
        grid.feed(&stream);
        let screen = grid.screen();
        let table_border_cols = grid
            .border_columns_by_row()
            .into_iter()
            .filter(|cols| !cols.is_empty())
            .collect::<Vec<_>>();
        let expected_border_cols = table_border_cols.first().expect("table top border").clone();

        assert!(
            table_border_cols.len() >= 4,
            "expected rendered table lines:\n{}",
            screen.join("\n")
        );
        for border_cols in table_border_cols {
            assert_eq!(
                border_cols,
                expected_border_cols,
                "table border columns drifted:\nfull screen:\n{}",
                screen.join("\n")
            );
        }
    }

    #[test]
    fn streamed_single_column_long_json_row_rewrites_without_raw_preview_residue() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "72") };

        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let mut stream = String::new();
        let md = "\
| 事件载荷 |
| --- |
| {\"event\":\"order.completed\",\"payload\":{\"orderId\":\"ORD-20260703-000001\",\"status\":\"paid\",\"items\":[{\"sku\":\"long-sku-code-001\",\"quantity\":2}],\"traceId\":\"trace-abcdefghijklmnopqrstuvwxyz\"}} |
";

        for ch in md.chars() {
            let mut buf = [0u8; 4];
            stream.push_str(
                &renderer
                    .write_chunk_for_test(ch.encode_utf8(&mut buf), false)
                    .unwrap(),
            );
        }
        // The table is the last content, so a flush is needed to draw the finished boxed table at once.
        stream.push_str(&renderer.flush_pending_for_test().unwrap());

        let mut grid = VtGrid::new(72);
        grid.feed(&stream);
        let screen = grid.screen();
        let joined = screen.join("\n");

        assert!(joined.contains('┌'), "{joined}");
        assert!(joined.contains("事件载荷"), "{joined}");
        for line in &screen {
            assert!(
                !line.contains('|'),
                "raw markdown table preview leaked after row rewrite: {line:?}\n{}",
                screen.join("\n")
            );
            if line.contains("event") || line.contains("payload") || line.contains("trace") {
                assert!(
                    line.starts_with('│'),
                    "JSON table content must stay inside the rendered table: {line:?}\n{}",
                    screen.join("\n")
                );
            }
        }
    }

    #[test]
    fn confirmed_table_row_is_buffered_not_streamed_before_newline() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "72") };

        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let mut stream = String::new();
        for chunk in ["| 事件载荷 |\n", "| --- |\n", "| {\"event\":\"order"] {
            stream.push_str(&renderer.write_chunk_for_test(chunk, false).unwrap());
        }

        let mut grid = VtGrid::new(72);
        grid.feed(&stream);
        let screen = grid.screen();
        for line in &screen {
            assert!(
                !line.contains("event"),
                "partial table row must stay buffered, not streamed to screen: {line:?}"
            );
            assert!(
                !line.contains('|'),
                "no raw markdown pipe preview should reach the screen: {line:?}"
            );
        }
    }

    #[test]
    fn multi_column_table_with_overlong_code_span_stays_within_terminal_width() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "80") };

        let renderer = MarkdownStreamRenderer::new_with_tty(true);
        let header = vec![
            "函数签名".to_string(),
            "说明".to_string(),
            "返回值".to_string(),
        ];
        let align = vec![TableAlign::Left; 3];
        let rows = vec![vec![
            "`async processOrder(orderId: string, options?: { retry?: number; timeout?: number; callback?: (result: OrderResult) => void; metadata?: Record<string, string> }) => Promise<OrderResult>`".to_string(),
            "异步处理订单。该函数会依次执行：校验订单、锁定库存、调用支付网关、写入流水、释放锁、发送通知。".to_string(),
            "`{ success, data, error, traceId }`".to_string(),
        ]];

        let rendered = renderer.render_table_block("", &header, &align, &rows);
        assert!(!rendered.is_empty());
        for line in rendered.lines() {
            let visible = crate::ai::stream::extract::strip_ansi_codes(line);
            let width = terminal_display_width(visible.as_str());
            assert!(
                width <= 80,
                "rendered table line exceeds terminal width ({width}):\n{visible}"
            );
            assert!(
                visible.starts_with(['┌', '├', '└', '│']),
                "table line should not be a wrapped continuation:\n{visible}"
            );
        }
    }

    #[test]
    fn overwide_table_splits_into_column_blocks_that_fit_terminal_width() {
        let _guard = env_guard();
        unsafe { std::env::set_var("COLUMNS", "80") };

        let renderer = MarkdownStreamRenderer::new_with_tty(true);
        let header = (0..20).map(|idx| format!("列{idx}")).collect::<Vec<_>>();
        let align = vec![TableAlign::Left; 20];
        let rows = vec![vec![
            "alpha beta gamma".to_string(),
            "delta epsilon zeta".to_string(),
            "eta theta iota".to_string(),
            "kappa lambda mu".to_string(),
            "nu xi omicron".to_string(),
            "pi rho sigma".to_string(),
            "tau upsilon phi".to_string(),
            "chi psi omega".to_string(),
            "一二三四五六".to_string(),
            "七八九十十一".to_string(),
            "long-token-abcdefghij".to_string(),
            "long-token-klmnopqrst".to_string(),
            "long-token-uvwxyz".to_string(),
            "markdown `code span`".to_string(),
            "**bold value**".to_string(),
            "plain value".to_string(),
            "another value".to_string(),
            "more value".to_string(),
            "tail value".to_string(),
            "final value".to_string(),
        ]];

        let rendered = renderer.render_table_block("", &header, &align, &rows);
        // Continuation column blocks use ├ instead of ┌ for the top border; the └ bottom border confirms the column split
        let bottom_count = rendered.matches('└').count();

        assert!(
            bottom_count > 1,
            "overwide table should be split into multiple column blocks:\n{rendered}"
        );
        for line in rendered.lines().filter(|line| !line.is_empty()) {
            let visible = crate::ai::stream::extract::strip_ansi_codes(line);
            let width = terminal_display_width(visible.as_str());
            assert!(
                width <= 80,
                "split table line exceeds terminal width ({width}):\n{visible}\n\n{rendered}"
            );
        }
    }

    #[test]
    fn display_math_is_buffered_and_flushed_without_raw_tex_preview() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test(
                "  $$\n  \\begin{aligned}\n  x &= 1 | 2 \\\\ y &= 2\n  \\end{aligned}\n  $$\n",
                false,
            )
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        assert!(!visible.contains("$$"), "got: {visible}");
        assert!(!visible.contains("\\begin"), "got: {visible}");
        assert!(!visible.contains('&'), "got: {visible}");
        assert!(visible.contains('|'), "got: {visible}");
        assert_eq!(visible.matches('x').count(), 1, "got: {visible}");
        assert_eq!(visible.matches('y').count(), 1, "got: {visible}");
        for line in visible.lines().filter(|line| line.contains(['x', 'y'])) {
            assert!(line.starts_with("  "), "got: {visible}");
        }
    }

    #[test]
    fn unmatched_display_closer_does_not_open_a_math_block() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let _ = renderer.consume_line("\\]", false);
        assert!(renderer.math_block_delimiter.is_none());
    }

    #[test]
    fn flush_includes_unterminated_math_block_final_line() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer.write_block_for_test("$$\nx^2", false).unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        assert!(visible.contains("x²"), "got: {visible}");
        assert!(!visible.contains("x^2"), "got: {visible}");
    }

    #[test]
    fn latex_fenced_block_renders_as_math_without_code_box() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test(
                "```latex\nx = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}\n```\n",
                false,
            )
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        // Fenced latex blocks render as math, not as a code box.
        assert!(!visible.contains("```"), "got: {visible}");
        assert!(!visible.contains("latex"), "got: {visible}");
        assert!(!visible.contains('╭'), "got: {visible}");
        assert!(!visible.contains("\\frac"), "got: {visible}");
        assert!(visible.contains("(-b ± √(b² - 4ac))/2a"), "got: {visible}");
    }

    #[test]
    fn latex_fence_closes_only_on_matching_bare_fence() {
        // The math fenced path shares the code-block closer rule: a bare fence
        // of the wrong char or a shorter run is formula content, and only a
        // bare fence matching the opener (same char, run >= opener run)
        // terminates the block. Regression: any bare fence used to close it,
        // leaking the remaining lines out as markdown (and opening a bogus
        // code box from the trailing longer fence).
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test("````latex\n\\frac{1}{2}\n```\n~~~\n````\n", false)
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        assert!(visible.contains("1/2"), "got: {visible}");
        // Neither inner fence line terminated the block, so no code box opens.
        assert!(!visible.contains('╭'), "got: {visible}");
        assert!(!visible.contains('╰'), "got: {visible}");
    }

    #[test]
    fn latex_fence_renders_binomial_and_chain_rule_without_raw_tex() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test(
                "```latex\n\\frac{dy}{dx} = \\frac{dy}{du} \\cdot \\frac{du}{dx}\n```\n\n```latex\n(a + b)^n = \\sum_{k=0}^{n} \\binom{n}{k} a^{n-k} b^k\n```\n",
                false,
            )
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        assert!(visible.contains("dy/dx = dy/du · du/dx"), "got: {visible}");
        assert!(
            visible.contains("(a + b)ⁿ = ∑ₖ₌₀ⁿ C(n, k) aⁿ⁻ᵏ bᵏ"),
            "got: {visible}"
        );
        assert!(!visible.contains("\\binom"), "got: {visible}");
    }

    #[test]
    fn streamed_latex_fence_rewrites_to_compact_math_without_placeholder_rows() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(true);
        let mut stream = String::new();
        for chunk in [
            "1. 勾股定理\n",
            "```latex\n",
            "a^2 + b^2 = c^2\n",
            "```\n",
            "2. 定积分\n",
        ] {
            stream.push_str(&renderer.write_chunk_for_test(chunk, false).unwrap());
        }

        let mut grid = VtGrid::new(80);
        grid.feed(&stream);
        let screen = grid.screen();
        let title_row = screen
            .iter()
            .position(|line| line.contains("勾股定理"))
            .unwrap();
        let formula_row = screen
            .iter()
            .position(|line| line.contains("a² + b² = c²"))
            .unwrap();
        let next_title_row = screen
            .iter()
            .position(|line| line.contains("定积分"))
            .unwrap();

        assert_eq!(formula_row, title_row + 1, "screen: {}", screen.join("\n"));
        assert_eq!(
            next_title_row,
            formula_row + 1,
            "screen: {}",
            screen.join("\n")
        );
        let visible = screen.join("\n");
        assert!(!visible.contains("```"), "screen: {visible}");
    }

    #[test]
    fn tex_and_math_fence_aliases_render_as_math() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test(
                "```tex\ne^{i\\pi} + 1 = 0\n```\n~~~math\nf(x) = \\frac{1}{2}\n~~~\n",
                false,
            )
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        assert!(!visible.contains("```"), "got: {visible}");
        assert!(!visible.contains("~~~"), "got: {visible}");
        assert!(!visible.contains('╭'), "got: {visible}");
        assert!(!visible.contains("\\frac"), "got: {visible}");
        assert!(visible.contains('π'), "got: {visible}");
        assert!(visible.contains("1/2"), "got: {visible}");
    }

    #[test]
    fn latex_fenced_aligned_environment_renders_as_block() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test(
                "```latex\n\\begin{aligned}\nx &= 1 \\\\ y &= 2\n\\end{aligned}\n```\n",
                false,
            )
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        assert!(!visible.contains("```"), "got: {visible}");
        assert!(!visible.contains("\\begin"), "got: {visible}");
        assert!(visible.contains('x'), "got: {visible}");
        assert!(visible.contains('y'), "got: {visible}");
    }

    #[test]
    fn unterminated_latex_fence_flushes_rendered_math_at_end() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let mut output = renderer
            .write_block_for_test("```latex\nx^2\n", false)
            .unwrap();
        output.push_str(&renderer.flush_pending_for_test().unwrap());

        let visible = crate::ai::stream::extract::strip_ansi_codes(&output);
        assert!(visible.contains("x²"), "got: {visible}");
        assert!(!visible.contains("x^2"), "got: {visible}");
    }

    #[test]
    fn non_math_fence_still_renders_code_box() {
        let mut renderer = MarkdownStreamRenderer::new_with_tty(false);
        let out = renderer
            .write_block_for_test("```rust\nfn main() {}\n```\n", false)
            .unwrap();
        let visible = crate::ai::stream::extract::strip_ansi_codes(&out);
        assert!(visible.contains('╭'), "got: {visible}");
        assert!(visible.contains("rust"), "got: {visible}");
    }

    #[test]
    fn serve_term_cols_override_drives_row_width() {
        // The reported width wins over every local probe: a serve turn child
        // renders the rows its client displays, while the child's own stdout
        // is a pipe and no local probe can see that terminal.
        assert_eq!(
            super::width::raw_terminal_cols_with(Some(12345)),
            12345
        );
        assert_ne!(super::width::raw_terminal_cols_with(None), 12345);

        let _guard = env_guard();
        // Use a large override value to distinguish it from the usual local width.
        unsafe { std::env::set_var("A_SERVE_TERM_COLS", "9999") };
        // Only a serve turn child reads the variable: a process that merely
        // inherited it keeps its own probe.
        crate::ai::background::set_serve_child_for_test(false);
        let inherited = super::width::raw_terminal_cols();
        crate::ai::background::set_serve_child_for_test(true);
        let long_command = format!("  │ $ {}", "ls -la /home/user/.sessions/".repeat(4));
        let clamped = clamp_line_to_terminal_row_with_reserve(&long_command, 30);
        let cols = super::width::raw_terminal_cols();
        // Clean up before asserting: a failed assertion must not leave the
        // override behind for the other tests in this binary.
        unsafe { std::env::remove_var("A_SERVE_TERM_COLS") };
        crate::ai::background::set_serve_child_for_test(false);

        assert_ne!(
            inherited, 9999,
            "an inherited width must not bend a local layout"
        );
        assert_eq!(cols, 9999);
        assert!(
            !clamped.ends_with('…'),
            "the reported width must keep the command readable: {clamped}"
        );
    }
