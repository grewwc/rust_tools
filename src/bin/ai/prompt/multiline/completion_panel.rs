use tui_textarea::TextArea;

use super::super::completion::{CommandCompleter, CompletionCandidate};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::ai::prompt::multiline) struct PendingTabCompletion {
    row: usize,
    col: usize,
    token_start: usize,
    line: String,
    candidates: Vec<CompletionCandidate>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::ai::prompt::multiline) struct CompletionPanel {
    pub(in crate::ai::prompt::multiline) items: Vec<CompletionCandidate>,
    pub(in crate::ai::prompt::multiline) selected_index: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::ai::prompt::multiline) struct CompletionConfirmResult {
    pub(in crate::ai::prompt::multiline) status: Option<String>,
    pub(in crate::ai::prompt::multiline) submit: Option<String>,
}

fn replace_current_line_range(
    textarea: &mut TextArea<'_>,
    row: usize,
    start: usize,
    end: usize,
    replacement: &str,
) {
    let mut lines = textarea.lines().to_vec();
    if row >= lines.len() {
        return;
    }
    let line = &lines[row];
    let start = start.min(line.len());
    let end = end.min(line.len()).max(start);
    let mut new_line = String::with_capacity(line.len() + replacement.len());
    new_line.push_str(&line[..start]);
    new_line.push_str(replacement);
    new_line.push_str(&line[end..]);
    lines[row] = new_line;
    textarea.set_lines(lines, (row, start + replacement.len()));
}

fn build_multiline_completion_context(textarea: &TextArea<'_>) -> Option<PendingTabCompletion> {
    let (row, col) = textarea.cursor();
    let lines = textarea.lines();
    let line = lines.get(row)?.to_string();
    let (token_start, candidates) = CommandCompleter::complete_for_line(&line, col);
    Some(PendingTabCompletion {
        row,
        col,
        token_start,
        line,
        candidates,
    })
}

fn should_open_popup_on_first_tab(ctx: &PendingTabCompletion) -> bool {
    let trimmed = ctx.line[..ctx.col].trim();
    // `/model` (including its `effort` subcommand), `/effort`, worker backends,
    // and serve-chat `/resume` all pick one value from a fixed candidate list,
    // so the first Tab opens the panel directly instead of the
    // silent-first-then-popup flow used for ambiguous completions.
    // Match literal ASCII spaces here; candidate generation accepts broader whitespace.
    let worker_models = trimmed
        .strip_prefix("/use ")
        .or_else(|| trimmed.strip_prefix(":use "))
        .or_else(|| trimmed.strip_prefix("/subagent "))
        .or_else(|| trimmed.strip_prefix(":subagent "))
        .is_some_and(|rest| {
            let name = rest.split_once(' ').map_or(rest, |(name, _)| name);
            crate::ai::tools::task_tools::backends::backend_registry()
                .use_id(name)
                .is_some_and(|backend| backend.resolve().descriptor().supports_model_pick)
        });
    (matches!(trimmed, "/model" | ":model")
        || trimmed.starts_with("/model ")
        || trimmed.starts_with(":model ")
        || matches!(trimmed, "/effort" | ":effort")
        || trimmed.starts_with("/effort ")
        || trimmed.starts_with(":effort ")
        || worker_models
        || matches!(trimmed, "/resume")
        || trimmed.starts_with("/resume "))
        || is_skill_reference_trigger(trimmed)
        || crate::ai::history::reply_reference::completion_prefix(&ctx.line[..ctx.col]).is_some()
}

/// Skill references open the first-Tab panel using the candidate parser
/// so popup triggers stay consistent with supported skill token syntax.
fn is_skill_reference_trigger(trimmed: &str) -> bool {
    let last_token = trimmed.split_whitespace().next_back().unwrap_or("");
    let Some(rest) = last_token.strip_prefix('@') else {
        return false;
    };
    crate::ai::prompt::completion::skill_token_filters(rest).is_some()
}

fn should_submit_immediately(line: &str) -> bool {
    let trimmed = line.trim();
    if !(trimmed.starts_with("/model ") || trimmed.starts_with(":model ")) {
        return false;
    }
    let mut tokens = trimmed.split_whitespace();
    let _ = tokens.next(); // skip `/model`
    let Some(second) = tokens.next() else {
        return false;
    };
    // Informational subcommands require an explicit submit after selection.
    if matches!(second, "current" | "help" | "list") {
        return false;
    }
    // `effort` alone (query) is OK; with a level it is also OK;
    // but when the user selects only "effort" itself, the next step still needs a level,
    // so a third token after `effort` is required before submitting.
    if second == "effort" {
        return tokens.next().is_some();
    }
    true
}

pub(in crate::ai::prompt::multiline) fn move_completion_selection(
    panel: &mut Option<CompletionPanel>,
    delta: isize,
) {
    let Some(panel) = panel.as_mut() else {
        return;
    };
    if panel.items.is_empty() {
        panel.selected_index = 0;
        return;
    }
    let item_count = panel.items.len() as isize;
    panel.selected_index = (panel.selected_index as isize + delta).rem_euclid(item_count) as usize;
}

pub(in crate::ai::prompt::multiline) fn confirm_completion_selection(
    textarea: &mut TextArea<'_>,
    pending: &mut Option<PendingTabCompletion>,
    completion_panel: &mut Option<CompletionPanel>,
) -> CompletionConfirmResult {
    let Some((row, token_start, col)) = pending
        .as_ref()
        .map(|ctx| (ctx.row, ctx.token_start, ctx.col))
    else {
        *completion_panel = None;
        return CompletionConfirmResult {
            status: None,
            submit: None,
        };
    };
    let Some(panel) = completion_panel.as_ref() else {
        return CompletionConfirmResult {
            status: None,
            submit: None,
        };
    };
    let Some(selected) = panel.items.get(panel.selected_index).cloned() else {
        return CompletionConfirmResult {
            status: None,
            submit: None,
        };
    };
    replace_current_line_range(textarea, row, token_start, col, &selected.replacement);
    *pending = None;
    *completion_panel = None;
    let final_line = textarea
        .lines()
        .get(row)
        .cloned()
        .unwrap_or_else(String::new);
    CompletionConfirmResult {
        status: Some(format!("已选择 {}", selected.replacement)),
        submit: should_submit_immediately(&final_line).then_some(final_line),
    }
}

pub(in crate::ai::prompt::multiline) fn dismiss_completion_panel(
    pending: &mut Option<PendingTabCompletion>,
    completion_panel: &mut Option<CompletionPanel>,
) {
    *pending = None;
    *completion_panel = None;
}

pub(in crate::ai::prompt::multiline) fn apply_multiline_completion(
    textarea: &mut TextArea<'_>,
    pending: &mut Option<PendingTabCompletion>,
    completion_panel: &mut Option<CompletionPanel>,
) -> Option<String> {
    let Some(ctx) = build_multiline_completion_context(textarea) else {
        *pending = None;
        *completion_panel = None;
        return Some("没有可补全的内容".to_string());
    };
    if ctx.candidates.is_empty() {
        *pending = None;
        *completion_panel = None;
        return Some("没有匹配的命令补全".to_string());
    }

    if ctx.candidates.len() == 1
        && crate::ai::history::reply_reference::completion_prefix(&ctx.line[..ctx.col]).is_none()
    {
        replace_current_line_range(
            textarea,
            ctx.row,
            ctx.token_start,
            ctx.col,
            &ctx.candidates[0].replacement,
        );
        *pending = None;
        *completion_panel = None;
        return Some(format!("已补全为 {}", ctx.candidates[0].replacement));
    }

    let repeated_tab = pending.as_ref() == Some(&ctx);
    if !repeated_tab && !should_open_popup_on_first_tab(&ctx) {
        *pending = Some(ctx.clone());
        *completion_panel = None;
        return None;
    }

    *pending = Some(ctx.clone());
    *completion_panel = Some(CompletionPanel {
        items: ctx.candidates.clone(),
        selected_index: 0,
    });
    Some(format!("发现 {} 个候选", ctx.candidates.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tui_textarea::CursorMove;

    #[test]
    fn multiline_completion_completes_canonical_agent_command() {
        let mut textarea = TextArea::new(vec!["/agen".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;

        let status = apply_multiline_completion(&mut textarea, &mut pending, &mut panel).unwrap();

        assert_eq!(textarea.lines(), vec!["/agent"]);
        assert!(pending.is_none());
        assert!(panel.is_none());
        assert_eq!(status, "已补全为 /agent");
    }

    #[test]
    fn model_completion_opens_popup_on_first_tab() {
        let current = crate::ai::model_names::all()
            .first()
            .map(|m| crate::ai::model_names::model_handle(m))
            .expect("model registry is empty");
        CommandCompleter::set_current_model_hint(&current);

        let mut textarea = TextArea::new(vec!["/model".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;

        let status = apply_multiline_completion(&mut textarea, &mut pending, &mut panel).unwrap();

        assert!(status.contains("发现"));
        let panel = panel.expect("panel should open on first tab");
        assert!(!panel.items.is_empty());
        assert_eq!(panel.selected_index, 0);
        assert_eq!(panel.items[0].replacement, format!("/model {current}"));
        assert!(panel.items[0].display.contains("current"));
    }

    #[test]
    fn traecli_model_completion_opens_popup_without_trailing_space() {
        crate::ai::tools::task_tools::with_traecli_model_names_for_test(
            vec!["GPT-6.1-Sol".to_string(), "GPT-6-Astra".to_string()],
            || {
                let mut textarea = TextArea::new(vec!["/use traecli".to_string()]);
                textarea.move_cursor(CursorMove::End);
                let mut pending = None;
                let mut panel = None;

                let status =
                    apply_multiline_completion(&mut textarea, &mut pending, &mut panel).unwrap();

                assert!(status.contains("发现"));
                let panel = panel.expect("TraeCLI models should open on the first tab");
                let replacements: Vec<_> = panel
                    .items
                    .iter()
                    .map(|candidate| candidate.replacement.as_str())
                    .collect();
                assert_eq!(replacements, ["traecli GPT-6.1-Sol", "traecli GPT-6-Astra"]);
            },
        );
    }

    #[test]
    fn worker_model_completion_preserves_head_whitespace_and_tab_flow() {
        crate::ai::tools::task_tools::with_traecli_model_names_for_test(
            vec!["Worker-A".to_string(), "Worker-B".to_string()],
            || {
                for (line, popup_on_first_tab) in [
                    ("/use traecli", true),
                    (":use traecli", true),
                    ("/use traecli Worker", true),
                    ("/use traecli  Worker", true),
                    (" \t/use traecli \t", true),
                    ("/use  traecli", false),
                    ("/use\ttraecli", false),
                    (":use  traecli", false),
                    (":use\ttraecli", false),
                    ("/use traecli\tWorker", false),
                ] {
                    let mut textarea = TextArea::new(vec![line.to_string()]);
                    textarea.move_cursor(CursorMove::End);
                    let mut pending = None;
                    let mut panel = None;

                    let first = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);
                    assert_eq!(first.is_some(), popup_on_first_tab, "{line:?}");
                    assert_eq!(panel.is_some(), popup_on_first_tab, "{line:?}");
                    assert!(pending.is_some(), "{line:?}");
                    assert_eq!(textarea.lines(), &[line.to_string()]);

                    let second =
                        apply_multiline_completion(&mut textarea, &mut pending, &mut panel);
                    assert_eq!(second.as_deref(), Some("发现 2 个候选"), "{line:?}");
                    assert_eq!(panel.as_ref().unwrap().items.len(), 2, "{line:?}");
                    assert_eq!(textarea.lines(), &[line.to_string()]);
                }
            },
        );
    }

    #[test]
    fn effort_shortcut_opens_popup_on_first_tab() {
        let mut textarea = TextArea::new(vec!["/effort ".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;

        let status = apply_multiline_completion(&mut textarea, &mut pending, &mut panel).unwrap();

        assert!(status.contains("发现"));
        let panel = panel.expect("panel should open on first tab");
        assert_eq!(panel.items.len(), 8);
        assert!(panel.items.iter().any(|item| item.replacement == "high"));
        assert!(panel.items.iter().any(|item| item.replacement == "auto"));
    }

    #[test]
    fn serve_resume_opens_popup_on_first_tab() {
        // Shares the global serve-session cache with the `prompt::completion`
        // resume tests; serialize on the same lock.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_serve_session_candidates(vec![
            ("b2b23f0c-1".to_string(), "fix login bug".to_string()),
            ("aa11bb22-2".to_string(), "write docs".to_string()),
        ]);

        let mut textarea = TextArea::new(vec!["/resume ".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;

        let status = apply_multiline_completion(&mut textarea, &mut pending, &mut panel).unwrap();

        assert!(status.contains("发现"));
        let panel = panel.expect("serve-chat /resume should list sessions on the first tab");
        assert_eq!(panel.items.len(), 2);
        assert_eq!(panel.items[0].replacement, "1");
        assert!(panel.items[0].display.contains("fix login bug"));
        CommandCompleter::set_serve_session_candidates(Vec::new());
    }

    #[test]
    fn multiline_completion_lists_candidates_for_subcommands() {
        let mut textarea = TextArea::new(vec!["/agent ".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;
        let first = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);
        assert!(first.is_none());
        let status = apply_multiline_completion(&mut textarea, &mut pending, &mut panel).unwrap();

        assert!(status.contains("发现"));
        let items = panel.as_ref().map(|panel| panel.items.clone()).unwrap();
        assert!(items.iter().any(|item| item.replacement == "help"));
        assert!(items.iter().any(|item| item.replacement == "auto"));
    }

    #[test]
    fn completion_panel_selection_moves_with_arrow_navigation() {
        let mut panel = Some(CompletionPanel {
            items: vec![
                CompletionCandidate {
                    display: "/agents".to_string(),
                    replacement: "/agents".to_string(),
                },
                CompletionCandidate {
                    display: "/agent".to_string(),
                    replacement: "/agent".to_string(),
                },
                CompletionCandidate {
                    display: "/help".to_string(),
                    replacement: "/help".to_string(),
                },
            ],
            selected_index: 0,
        });

        move_completion_selection(&mut panel, 1);
        assert_eq!(panel.as_ref().map(|panel| panel.selected_index), Some(1));

        move_completion_selection(&mut panel, 10);
        assert_eq!(panel.as_ref().map(|panel| panel.selected_index), Some(2));

        move_completion_selection(&mut panel, 1);
        assert_eq!(panel.as_ref().map(|panel| panel.selected_index), Some(0));

        move_completion_selection(&mut panel, -1);
        assert_eq!(panel.as_ref().map(|panel| panel.selected_index), Some(2));
    }

    #[test]
    fn completion_panel_enter_confirms_selected_candidate() {
        let mut textarea = TextArea::new(vec!["/usage ".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;

        let _ = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);
        let _ = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);

        let result = confirm_completion_selection(&mut textarea, &mut pending, &mut panel);

        assert_eq!(textarea.lines(), vec!["/usage today"]);
        assert!(pending.is_none());
        assert!(panel.is_none());
        assert_eq!(result.submit, None);
        assert_eq!(result.status.as_deref(), Some("已选择 today"));
    }

    #[test]
    fn model_panel_confirmation_submits_immediately() {
        let current = crate::ai::model_names::all()
            .first()
            .map(|m| crate::ai::model_names::model_handle(m))
            .expect("model registry is empty");
        CommandCompleter::set_current_model_hint(&current);

        let mut textarea = TextArea::new(vec!["/model".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;
        let _ = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);

        let result = confirm_completion_selection(&mut textarea, &mut pending, &mut panel);

        assert_eq!(result.submit, Some(format!("/model {current}")));
        assert_eq!(textarea.lines(), vec![format!("/model {current}")]);
    }

    #[test]
    fn dismiss_completion_panel_clears_panel_without_changing_input() {
        let mut textarea = TextArea::new(vec!["/model".to_string()]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;

        let _ = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);
        let _ = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);

        dismiss_completion_panel(&mut pending, &mut panel);

        assert_eq!(textarea.lines(), vec!["/model"]);
        assert!(pending.is_none());
        assert!(panel.is_none());
    }

    #[test]
    fn multiline_completion_lists_file_reference_candidates() {
        let dir = std::env::temp_dir().join(format!("ai-multi-complete-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("screen.png");
        let other = dir.join("script.rs");
        std::fs::write(&image, b"fake").unwrap();
        std::fs::write(&other, b"fn main() {}").unwrap();

        let mut textarea = TextArea::new(vec![format!("@{}", dir.join("scr").display())]);
        textarea.move_cursor(CursorMove::End);
        let mut pending = None;
        let mut panel = None;

        let first = apply_multiline_completion(&mut textarea, &mut pending, &mut panel);

        assert!(first.is_none());
        assert!(pending.is_some());
        assert!(panel.is_none());

        let status = apply_multiline_completion(&mut textarea, &mut pending, &mut panel).unwrap();
        assert!(status.contains("发现"));
        let items = panel.as_ref().map(|panel| panel.items.clone()).unwrap();
        assert!(
            items
                .iter()
                .any(|item| item.replacement == format!("@{}", image.display()))
        );
        assert!(
            items
                .iter()
                .any(|item| item.replacement == format!("@{}", other.display()))
        );
    }
}

#[cfg(test)]
mod reply_reference_tests {
    use super::*;
    use tui_textarea::CursorMove;
    #[test]
    fn reply_reference_first_tab_opens_preview_for_single_and_multiple_candidates() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for candidates in [
            vec![(42, "first reply preview".into())],
            vec![
                (42, "first reply preview".into()),
                (43, "second reply preview".into()),
            ],
        ] {
            let count = candidates.len();
            CommandCompleter::set_reply_candidates(candidates);
            let mut textarea = TextArea::new(vec!["Explain @reply:".into()]);
            textarea.move_cursor(CursorMove::End);
            let mut pending = None;
            let mut panel = None;
            assert!(
                apply_multiline_completion(&mut textarea, &mut pending, &mut panel)
                    .unwrap()
                    .contains("发现")
            );
            assert_eq!(textarea.lines(), ["Explain @reply:"]);
            let preview = panel.as_ref().expect("the first Tab displays a panel");
            assert_eq!(preview.items.len(), count);
            assert!(preview.items[0].display.contains("first reply preview"));
            assert_eq!(preview.items[0].replacement, "@reply:m42");
            let result = confirm_completion_selection(&mut textarea, &mut pending, &mut panel);
            assert_eq!(textarea.lines(), ["Explain @reply:m42"]);
            assert!(result.submit.is_none());
        }
        CommandCompleter::set_reply_candidates(Vec::new());
    }
}
