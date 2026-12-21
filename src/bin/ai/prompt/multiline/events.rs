use std::{
    fs, io,
    path::{Path, PathBuf},
};

use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use tui_textarea::{CursorMove, Input, TextArea};
use uuid::Uuid;

use super::{
    MultilineHistoryState,
    completion_panel::{
        CompletionPanel, PendingTabCompletion, apply_multiline_completion,
        confirm_completion_selection, dismiss_completion_panel, move_completion_selection,
    },
};
use crate::clipboardw::{image_content, string_content};

pub(in crate::ai::prompt::multiline) enum EventLoopAction {
    Continue,
    Submit(Option<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::ai::prompt::multiline) enum RecentTextInputSource {
    KeyPress,
    Paste,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::ai::prompt::multiline) struct RecentTextInput {
    text: String,
    source: RecentTextInputSource,
}

pub(in crate::ai::prompt::multiline) fn handle_multiline_event(
    event: Event,
    textarea: &mut TextArea<'_>,
    history: &mut MultilineHistoryState,
    status_msg: &mut Option<String>,
    pending_tab_completion: &mut Option<PendingTabCompletion>,
    completion_panel: &mut Option<CompletionPanel>,
    recent_text_input: &mut Option<RecentTextInput>,
    session_image_dir: &Path,
) -> io::Result<EventLoopAction> {
    match event {
        Event::Paste(pasted) => {
            if should_skip_duplicate_text_input(
                recent_text_input,
                &pasted,
                RecentTextInputSource::Paste,
            ) {
                return Ok(EventLoopAction::Continue);
            }
            dismiss_completion_panel(pending_tab_completion, completion_panel);
            match save_clipboard_images(session_image_dir) {
                Ok(paths) if !paths.is_empty() => {
                    recent_text_input.take();
                    for path in paths {
                        let placeholder = image_placeholder(&path);
                        insert_text(textarea, &placeholder);
                    }
                }
                _ => {
                    insert_text(textarea, &pasted);
                }
            }
            Ok(EventLoopAction::Continue)
        }
        Event::Key(key) => {
            *status_msg = None;
            if matches!(key.kind, KeyEventKind::Release) {
                return Ok(EventLoopAction::Continue);
            }
            if should_skip_non_ascii_repeat_or_duplicate_press(recent_text_input, key) {
                return Ok(EventLoopAction::Continue);
            }
            if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
                return Ok(EventLoopAction::Continue);
            }

            if !matches!((key.code, key.modifiers), (KeyCode::Tab, modifiers) if modifiers.is_empty())
                && !matches!(
                    (key.code, key.modifiers),
                    (KeyCode::Up, modifiers)
                        | (KeyCode::Down, modifiers)
                        | (KeyCode::Enter, modifiers)
                        | (KeyCode::Esc, modifiers)
                        if modifiers.is_empty() && completion_panel.is_some()
                )
            {
                dismiss_completion_panel(pending_tab_completion, completion_panel);
            }

            match (key.code, key.modifiers) {
                (KeyCode::Up, modifiers) if modifiers.is_empty() && completion_panel.is_some() => {
                    move_completion_selection(completion_panel, -1);
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::Down, modifiers)
                    if modifiers.is_empty() && completion_panel.is_some() =>
                {
                    move_completion_selection(completion_panel, 1);
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::Enter, modifiers)
                    if modifiers.is_empty() && completion_panel.is_some() =>
                {
                    let selection = confirm_completion_selection(
                        textarea,
                        pending_tab_completion,
                        completion_panel,
                    );
                    *status_msg = selection.status;
                    if let Some(submit) = selection.submit {
                        Ok(EventLoopAction::Submit(Some(submit)))
                    } else {
                        Ok(EventLoopAction::Continue)
                    }
                }
                (KeyCode::Esc, modifiers) if modifiers.is_empty() && completion_panel.is_some() => {
                    dismiss_completion_panel(pending_tab_completion, completion_panel);
                    Ok(EventLoopAction::Continue)
                }
                (code, modifiers) if is_submit_key(code, modifiers) => {
                    let content = textarea_content(textarea);
                    let trimmed = content.trim_end_matches('\n').to_string();
                    let empty = trimmed.trim().is_empty();
                    // A bare Escape on an empty box is easy to press by accident
                    // (e.g. to dismiss a completion); never let it end the
                    // conversation. Deliberate submit keys (Alt+Enter / F2) and
                    // Ctrl+C remain the explicit exit paths.
                    if empty && code == KeyCode::Esc && modifiers == KeyModifiers::NONE {
                        Ok(EventLoopAction::Continue)
                    } else {
                        Ok(EventLoopAction::Submit(if empty {
                            None
                        } else {
                            Some(trimmed)
                        }))
                    }
                }
                (KeyCode::Char('v'), modifiers) if modifiers.contains(KeyModifiers::CONTROL) => {
                    match save_clipboard_images(session_image_dir) {
                        Ok(paths) if !paths.is_empty() => {
                            for path in paths {
                                let placeholder = image_placeholder(&path);
                                insert_text(textarea, &placeholder);
                            }
                            return Ok(EventLoopAction::Continue);
                        }
                        _ => {
                            let clipboard_text = string_content::get_clipboard_content();
                            if !clipboard_text.is_empty() {
                                insert_text(textarea, &clipboard_text);
                                return Ok(EventLoopAction::Continue);
                            }
                        }
                    }
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                    Err(io::Error::new(io::ErrorKind::Interrupted, "Ctrl+C"))
                }
                (KeyCode::Tab, modifiers) if modifiers.is_empty() => {
                    *status_msg = apply_multiline_completion(
                        textarea,
                        pending_tab_completion,
                        completion_panel,
                    );
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::F(8), _) => {
                    replace_textarea_content(textarea, "");
                    recent_text_input.take();
                    *status_msg = Some("Cleared all input.".to_string());
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::F(9), _) => {
                    let lines = textarea.lines();
                    let mut last_answer_start = None;
                    for (i, line) in lines.iter().enumerate() {
                        if line.starts_with("assistant:")
                            || line.starts_with("AI:")
                            || line.starts_with("Assistant:")
                        {
                            last_answer_start = Some(i);
                        }
                    }
                    let answer = if let Some(start) = last_answer_start {
                        lines[start..].join("\n")
                    } else {
                        lines.join("\n")
                    };
                    let _ = string_content::set_clipboard_content(&answer);
                    *status_msg = Some("Copied to clipboard!".to_string());
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::F(10), _) => {
                    let content = textarea_content(textarea);
                    let _ = string_content::set_clipboard_content(&content);
                    *status_msg = Some("Copied to clipboard!".to_string());
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::Backspace | KeyCode::Delete, modifiers)
                    if modifiers.contains(KeyModifiers::SUPER) =>
                {
                    delete_current_line(textarea);
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::Backspace, modifiers) if modifiers.is_empty() => {
                    // Handle Backspace explicitly: delete the previous character by character (not byte by byte),
                    // ensuring multi-byte Unicode characters such as CJK are deleted correctly.
                    // tui-textarea-2 v0.10.2 may fail to backspace Chinese under some terminal/IME combinations.
                    backspace_delete_char(textarea);
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::Delete, modifiers) if modifiers.is_empty() => {
                    delete_char_forward(textarea);
                    Ok(EventLoopAction::Continue)
                }
                (KeyCode::Char('u'), modifiers)
                    if modifiers.contains(KeyModifiers::CONTROL)
                        || modifiers.contains(KeyModifiers::SUPER) =>
                {
                    delete_current_line(textarea);
                    Ok(EventLoopAction::Continue)
                }
                _ => {
                    let handled = match (key.code, key.modifiers) {
                        (KeyCode::Up, modifiers)
                            if modifiers.is_empty() && textarea.cursor().0 == 0 =>
                        {
                            if let Some(content) = history.previous(&textarea_content(textarea)) {
                                replace_textarea_content(textarea, &content);
                                true
                            } else {
                                false
                            }
                        }
                        (KeyCode::Down, modifiers)
                            if modifiers.is_empty()
                                && textarea.cursor().0 + 1 >= textarea.lines().len() =>
                        {
                            if let Some(content) = history.next() {
                                replace_textarea_content(textarea, &content);
                                true
                            } else {
                                false
                            }
                        }
                        (KeyCode::Char('p'), KeyModifiers::CONTROL) => {
                            if let Some(content) = history.previous(&textarea_content(textarea)) {
                                replace_textarea_content(textarea, &content);
                                true
                            } else {
                                false
                            }
                        }
                        (KeyCode::Char('n'), KeyModifiers::CONTROL) => {
                            if let Some(content) = history.next() {
                                replace_textarea_content(textarea, &content);
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };

                    if handled {
                        textarea.move_cursor(CursorMove::Bottom);
                        textarea.move_cursor(CursorMove::End);
                        return Ok(EventLoopAction::Continue);
                    }

                    remember_trackable_key_press(recent_text_input, key);
                    textarea.input(Input::from(key));
                    Ok(EventLoopAction::Continue)
                }
            }
        }
        Event::Resize(_, _) => {
            recent_text_input.take();
            *completion_panel = None;
            Ok(EventLoopAction::Continue)
        }
        _ => {
            recent_text_input.take();
            Ok(EventLoopAction::Continue)
        }
    }
}

fn normalize_trackable_text_input(text: &str) -> Option<String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let char_count = normalized.chars().count();
    if normalized.is_empty()
        || normalized.contains('\n')
        || char_count > 16
        || !normalized.chars().any(|ch| !ch.is_ascii())
    {
        return None;
    }
    Some(normalized)
}

fn should_skip_duplicate_text_input(
    recent_text_input: &mut Option<RecentTextInput>,
    text: &str,
    source: RecentTextInputSource,
) -> bool {
    let Some(normalized) = normalize_trackable_text_input(text) else {
        recent_text_input.take();
        return false;
    };

    if recent_text_input
        .as_ref()
        .map(|last| last.text == normalized && last.source != source)
        .unwrap_or(false)
    {
        recent_text_input.take();
        return true;
    }

    *recent_text_input = Some(RecentTextInput {
        text: normalized,
        source,
    });
    false
}

fn should_skip_non_ascii_repeat_or_duplicate_press(
    recent_text_input: &mut Option<RecentTextInput>,
    key: KeyEvent,
) -> bool {
    let KeyCode::Char(ch) = key.code else {
        recent_text_input.take();
        return false;
    };
    let Some(normalized) = normalize_trackable_text_input(&ch.to_string()) else {
        recent_text_input.take();
        return false;
    };

    if matches!(key.kind, KeyEventKind::Repeat) {
        return true;
    }

    if matches!(key.kind, KeyEventKind::Press)
        && recent_text_input
            .as_ref()
            .map(|last| last.text == normalized && last.source == RecentTextInputSource::Paste)
            .unwrap_or(false)
    {
        recent_text_input.take();
        return true;
    }

    false
}

fn remember_trackable_key_press(recent_text_input: &mut Option<RecentTextInput>, key: KeyEvent) {
    let KeyCode::Char(ch) = key.code else {
        recent_text_input.take();
        return;
    };
    if !matches!(key.kind, KeyEventKind::Press) {
        return;
    }
    let Some(normalized) = normalize_trackable_text_input(&ch.to_string()) else {
        recent_text_input.take();
        return;
    };
    *recent_text_input = Some(RecentTextInput {
        text: normalized,
        source: RecentTextInputSource::KeyPress,
    });
}

fn textarea_content(textarea: &TextArea<'_>) -> String {
    textarea.lines().join("\n")
}

fn replace_textarea_content(textarea: &mut TextArea<'_>, content: &str) {
    let lines = content.split('\n').map(|line| line.to_string()).collect();
    *textarea = TextArea::new(lines);
}

fn delete_current_line(textarea: &mut TextArea<'_>) {
    let (row, col) = textarea.cursor();
    let mut lines = textarea.lines().to_vec();
    if lines.len() <= 1 {
        textarea.set_lines(vec![String::new()], (0, 0));
        return;
    }
    let remove_at = row.min(lines.len() - 1);
    lines.remove(remove_at);
    let new_row = remove_at.min(lines.len() - 1);
    let new_col = col.min(lines[new_row].len());
    textarea.set_lines(lines, (new_row, new_col));
}

/// Handles Backspace explicitly: deletes the character before the cursor by character (not byte).
/// Uses chars() so multi-byte Unicode characters such as CJK are deleted correctly,
/// bypassing the failure of tui-textarea-2 v0.10.2 to backspace Chinese under some terminal/IME combinations.
fn backspace_delete_char(textarea: &mut TextArea<'_>) {
    let (row, col) = textarea.cursor();
    let mut lines = textarea.lines().to_vec();

    if col > 0 {
        let line = &mut lines[row];
        let mut chars: Vec<char> = line.chars().collect();
        if col <= chars.len() {
            chars.remove(col - 1);
            *line = chars.into_iter().collect();
            textarea.set_lines(lines, (row, col - 1));
        }
    } else if row > 0 {
        // TextArea cursor columns count characters, so a byte length would
        // place the cursor incorrectly after joining Unicode lines.
        let prev_line_char_count = lines[row - 1].chars().count();
        let merged = format!("{}{}", lines[row - 1], lines[row]);
        lines[row - 1] = merged;
        lines.remove(row);
        let new_row = row - 1;
        let new_col = prev_line_char_count;
        textarea.set_lines(lines, (new_row, new_col));
    }
}

/// Handles the Delete key explicitly: deletes the character after the cursor by character.
fn delete_char_forward(textarea: &mut TextArea<'_>) {
    let (row, col) = textarea.cursor();
    let mut lines = textarea.lines().to_vec();
    let line_len = lines[row].chars().count();

    if col < line_len {
        let line = &mut lines[row];
        let mut chars: Vec<char> = line.chars().collect();
        chars.remove(col);
        *line = chars.into_iter().collect();
        textarea.set_lines(lines, (row, col));
    } else if row + 1 < lines.len() {
        let next_line = lines.remove(row + 1);
        lines[row].push_str(&next_line);
        textarea.set_lines(lines, (row, col));
    }
}

fn insert_text(textarea: &mut TextArea<'_>, text: &str) {
    if text.is_empty() {
        return;
    }

    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    if !normalized.contains('\n') {
        textarea.insert_str(&normalized);
        return;
    }

    let lines: Vec<&str> = normalized.split('\n').collect();
    for (idx, line) in lines.iter().enumerate() {
        if !line.is_empty() {
            textarea.insert_str(line);
        }
        if idx + 1 < lines.len() {
            let enter = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);
            textarea.input(Input::from(enter));
        }
    }
}

/// Generate a compact but clear placeholder for pasted images.
/// Shows only the filename (not full path) to keep it readable in the editor.
fn image_placeholder(path: &Path) -> String {
    let filename = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "image.png".to_string());
    // Format: [[image:paste-xxxx.png]] — short enough to read at a glance,
    // still uniquely identifies the saved asset.
    format!("[[image:{}]]", filename)
}

fn save_clipboard_images(dir: &Path) -> io::Result<Vec<PathBuf>> {
    fs::create_dir_all(dir)?;
    let mut paths = Vec::new();

    let path = dir.join(format!("paste-{}.png", Uuid::new_v4()));
    match image_content::save_to_file(path.to_string_lossy().as_ref()) {
        Ok(()) => {
            paths.push(path);
        }
        Err(_e) => {
            return Ok(paths);
        }
    }

    Ok(paths)
}

fn is_submit_key(
    code: crossterm::event::KeyCode,
    modifiers: crossterm::event::KeyModifiers,
) -> bool {
    matches!(
        (code, modifiers),
        (KeyCode::Esc, KeyModifiers::NONE)
            | (KeyCode::Enter, KeyModifiers::ALT)
            | (KeyCode::F(2), KeyModifiers::NONE)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn apply_event(
        textarea: &mut TextArea<'_>,
        recent_text_input: &mut Option<RecentTextInput>,
        event: Event,
    ) {
        let mut history = MultilineHistoryState::new(Vec::new());
        let mut status_msg = None;
        let mut pending_tab_completion = None;
        let mut completion_panel = None;
        let action = handle_multiline_event(
            event,
            textarea,
            &mut history,
            &mut status_msg,
            &mut pending_tab_completion,
            &mut completion_panel,
            recent_text_input,
            Path::new("/tmp"),
        )
        .unwrap();
        assert!(matches!(action, EventLoopAction::Continue));
    }

    #[test]
    fn submit_key_recognizes_ctrl_d() {
        assert!(!is_submit_key(KeyCode::Char('d'), KeyModifiers::CONTROL));
        assert!(!is_submit_key(KeyCode::Char('d'), KeyModifiers::NONE));
    }

    #[test]
    fn submit_key_recognizes_esc() {
        assert!(is_submit_key(KeyCode::Esc, KeyModifiers::NONE));
        assert!(!is_submit_key(KeyCode::Esc, KeyModifiers::SHIFT));
    }

    #[test]
    fn escape_on_empty_box_does_not_exit() {
        let mut textarea = TextArea::default();
        let mut history = MultilineHistoryState::new(Vec::new());
        let mut status_msg = None;
        let mut pending_tab_completion = None;
        let mut completion_panel = None;
        let mut recent_text_input = None;

        let action = handle_multiline_event(
            Event::Key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
            &mut textarea,
            &mut history,
            &mut status_msg,
            &mut pending_tab_completion,
            &mut completion_panel,
            &mut recent_text_input,
            Path::new("/tmp"),
        )
        .unwrap();
        assert!(matches!(action, EventLoopAction::Continue));

        // Whitespace-only counts as empty too.
        insert_text(&mut textarea, "   ");
        let action = handle_multiline_event(
            Event::Key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
            &mut textarea,
            &mut history,
            &mut status_msg,
            &mut pending_tab_completion,
            &mut completion_panel,
            &mut recent_text_input,
            Path::new("/tmp"),
        )
        .unwrap();
        assert!(matches!(action, EventLoopAction::Continue));

        // A populated box still submits on Escape.
        insert_text(&mut textarea, "hello");
        let action = handle_multiline_event(
            Event::Key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
            &mut textarea,
            &mut history,
            &mut status_msg,
            &mut pending_tab_completion,
            &mut completion_panel,
            &mut recent_text_input,
            Path::new("/tmp"),
        )
        .unwrap();
        assert!(matches!(
            action,
            EventLoopAction::Submit(Some(text)) if text == "   hello"
        ));
    }

    #[test]
    fn chinese_ime_press_release_does_not_insert_twice() {
        let mut textarea = TextArea::default();
        let mut recent_text_input = None;

        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('中'),
                KeyModifiers::NONE,
                KeyEventKind::Press,
            )),
        );
        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('中'),
                KeyModifiers::NONE,
                KeyEventKind::Release,
            )),
        );

        assert_eq!(textarea.lines(), &["中".to_string()]);
    }

    #[test]
    fn non_ascii_key_repeat_is_ignored_to_avoid_ime_duplicates() {
        let mut textarea = TextArea::default();
        let mut recent_text_input = None;

        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('哈'),
                KeyModifiers::NONE,
                KeyEventKind::Press,
            )),
        );
        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('哈'),
                KeyModifiers::NONE,
                KeyEventKind::Repeat,
            )),
        );

        assert_eq!(textarea.lines(), &["哈".to_string()]);
    }

    #[test]
    fn ascii_key_repeat_still_inserts_repeated_character() {
        let mut textarea = TextArea::default();
        let mut recent_text_input = None;

        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('a'),
                KeyModifiers::NONE,
                KeyEventKind::Press,
            )),
        );
        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('a'),
                KeyModifiers::NONE,
                KeyEventKind::Repeat,
            )),
        );

        assert_eq!(textarea.lines(), &["aa".to_string()]);
    }

    #[test]
    fn chinese_paste_then_key_press_is_deduped() {
        let mut textarea = TextArea::default();
        let mut recent_text_input = None;

        assert!(!should_skip_duplicate_text_input(
            &mut recent_text_input,
            "中",
            RecentTextInputSource::Paste,
        ));
        insert_text(&mut textarea, "中");
        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('中'),
                KeyModifiers::NONE,
                KeyEventKind::Press,
            )),
        );

        assert_eq!(textarea.lines(), &["中".to_string()]);
    }

    #[test]
    fn chinese_key_press_then_paste_is_deduped() {
        let mut textarea = TextArea::default();
        let mut recent_text_input = None;

        apply_event(
            &mut textarea,
            &mut recent_text_input,
            Event::Key(KeyEvent::new_with_kind(
                KeyCode::Char('中'),
                KeyModifiers::NONE,
                KeyEventKind::Press,
            )),
        );
        assert!(should_skip_duplicate_text_input(
            &mut recent_text_input,
            "中",
            RecentTextInputSource::Paste,
        ));

        assert_eq!(textarea.lines(), &["中".to_string()]);
    }

    #[test]
    fn backspace_deletes_cjk_char_correctly() {
        let mut textarea = TextArea::from(vec!["你好世界".to_string()]);
        textarea.set_lines(vec!["你好世界".to_string()], (0, 2)); // cursor between the 2nd and 3rd characters

        backspace_delete_char(&mut textarea);

        assert_eq!(textarea.lines(), &["你世界".to_string()]);
        assert_eq!(textarea.cursor(), (0, 1));
    }

    #[test]
    fn backspace_at_line_start_merges_with_previous_line() {
        let mut textarea = TextArea::from(vec!["第一行".to_string(), "第二行".to_string()]);
        textarea.set_lines(vec!["第一行".to_string(), "第二行".to_string()], (1, 0)); // cursor at the start of the second line

        backspace_delete_char(&mut textarea);

        assert_eq!(textarea.lines(), &["第一行第二行".to_string()]);
        assert_eq!(textarea.cursor(), (0, 3));
    }

    #[test]
    fn delete_forward_removes_cjk_char_after_cursor() {
        let mut textarea = TextArea::from(vec!["你好世界".to_string()]);
        textarea.set_lines(vec!["你好世界".to_string()], (0, 1)); // cursor between the 1st and 2nd characters

        delete_char_forward(&mut textarea);

        assert_eq!(textarea.lines(), &["你世界".to_string()]);
        assert_eq!(textarea.cursor(), (0, 1));
    }

    #[test]
    fn backspace_event_deletes_mixed_text() {
        let mut textarea = TextArea::from(vec!["hello你好world".to_string()]);
        textarea.set_lines(vec!["hello你好world".to_string()], (0, 7)); // cursor between the 7th and 8th characters

        backspace_delete_char(&mut textarea);

        assert_eq!(textarea.lines(), &["hello你world".to_string()]);
        assert_eq!(textarea.cursor(), (0, 6));
    }
}
