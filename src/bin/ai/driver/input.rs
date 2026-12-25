use std::error::Error;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use regex::RegexBuilder;

use crate::ai::history;
use crate::ai::theme::{self, BOLD, RESET};
use crate::ai::types::{App, QuestionContext};
use crate::clipboardw::string_content;
use aios_kernel::flock::is_sqlite_path;

use super::history_rewind::{
    HistoryRewindTarget, count_real_users, parse_history_rewind_target, real_user_ordinal_entries,
};

use crate::ai::{files, prompt::trim_trailing_newline};
use crate::pdfw::{PdfParseError, PdfParseOptions, parse_pdf};

const HISTORY_PREVIEW_DEFAULT_COUNT: usize = 6;
/// Count used by `/history full`: a deliberately small cap, because that mode
/// prints whole message bodies instead of summaries.
const HISTORY_PREVIEW_FULL_COUNT: usize = 20;
/// Upper bound for one history preview.
///
/// A bare `/history` is a quick peek (`HISTORY_PREVIEW_DEFAULT_COUNT`), but a
/// role-filtered query wants every match, so it defaults to this cap. An
/// explicit `/history N` is clamped to it, which keeps the count a request can
/// never outgrow.
const HISTORY_PREVIEW_MAX_COUNT: usize = 2000;
const HISTORY_PREVIEW_MAX_CHARS: usize = 160;

fn print_history_help() {
    println!(
        "/history usage:\n  /history [N]           Show last N messages (default: {default}, max: {max})\n  /history full          Show full messages (up to {full})\n  /history user/assistant/tool/system\n                         Filter by role (up to {max} matching messages)\n  /history u<N>          Replay the assistant reply to user message u<N>\n  /history grep <keyword>  Search messages by keyword\n  /history rewind u<N>   Remove user message u<N> and everything after it\n  /history rewind last   Remove latest user message and everything after it\n  /history rewind grep <keyword>\n                         Rewind the only user message matching keyword\n  /history export [path] Export to file\n  /history copy          Copy to clipboard\n  /history last          Replay the last assistant message with markdown rendering\n  /history replay        Replay the last turn's assistant conclusion (text only)\n  /history <session> [N] Show last N messages of another session (no switch)\n  /history @<session> ... Explicitly select a session whose id conflicts with a command\n  /history <session> last [N]\n                         Replay the Nth recent assistant message of another session with markdown rendering\n  /history <session> replay\n                         Replay the last assistant conclusion of another session\n  /history help            Show this help",
        default = HISTORY_PREVIEW_DEFAULT_COUNT,
        max = HISTORY_PREVIEW_MAX_COUNT,
        full = HISTORY_PREVIEW_FULL_COUNT,
    );
}

/// Clear any pending input from stdin to prevent stray Enter keys
/// from interrupting the next input prompt.
///
/// Uses `tcflush` instead of flipping stdin to `O_NONBLOCK` for the drain:
/// file-status flags belong to the open file description, which a terminal
/// shares between fds 0 and 1, so a temporary `O_NONBLOCK` here would also make
/// concurrent render writes fail with `EAGAIN`. Flushing needs no mode change
/// and cannot block on a partial line the way a canonical-mode read would.
/// `TCIFLUSH` also discards a partially typed canonical-mode line, matching the
/// contract of clearing pending input before the next prompt.
pub(crate) fn clear_stdin_buffer() {
    use std::io::IsTerminal;
    if !io::stdin().is_terminal() {
        return;
    }

    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;

        let fd = io::stdin().as_raw_fd();
        // SAFETY: `fd` is an open tty; TCIFLUSH only discards queued input.
        unsafe { libc::tcflush(fd, libc::TCIFLUSH) };
    }
}

/// Re-assert blocking mode on the terminal output fds before a foreground turn renders.
///
/// `O_NONBLOCK` lives on the open file description, and a terminal usually hands
/// the process fds 0-2 that share one description. A component that flips stdin
/// non-blocking for its own reads therefore also flips stdout, after which a full
/// pty output buffer turns the next render write into `EAGAIN`
/// ("Resource temporarily unavailable (os error 35)") and the stream path
/// reports the whole request as failed. Rendering wants normal terminal
/// backpressure, so each turn clears a stale flag once before writing. Only tty
/// fds are touched: a pipe never shares the terminal's description, and its
/// non-blocking state (if any) belongs to whoever set it.
pub(crate) fn ensure_stdout_blocking() {
    #[cfg(unix)]
    for fd in [libc::STDOUT_FILENO, libc::STDERR_FILENO] {
        clear_nonblocking_if_tty(fd);
    }
}

/// Clear `O_NONBLOCK` on `fd` when it is a terminal; leave other fds untouched.
#[cfg(unix)]
fn clear_nonblocking_if_tty(fd: libc::c_int) {
    // SAFETY: plain flag query/update on a standard fd; isatty only inspects it.
    unsafe {
        if libc::isatty(fd) != 1 {
            return;
        }
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags >= 0 && flags & libc::O_NONBLOCK != 0 {
            let _ = libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_NONBLOCK);
        }
    }
}

pub(super) enum Submission {
    Question(QuestionContext),
    Proxy(String),
}

pub(super) fn prepare_submission(
    app: &mut App,
    input: String,
    allow_proxy: bool,
) -> Result<Submission, Box<dyn Error>> {
    if allow_proxy && app.proxy_mode.is_some() && super::proxy::should_relay(&input) {
        // Relay the original text before native references or skills are resolved.
        return Ok(Submission::Proxy(input));
    }
    Ok(Submission::Question(finalize_question(app, input, 0)?))
}

pub(super) fn next_question(app: &mut App) -> Result<Option<Submission>, Box<dyn Error>> {
    if !app.cli.args.is_empty() {
        let base_question = app.cli.args.join(" ");
        app.cli.args.clear();
        if handle_local_command(app, &base_question)? {
            crate::ai::driver::signal::request_shutdown(app.shutdown.as_ref());
            return Ok(None);
        }
        return prepare_submission(app, base_question, false).map(Some);
    }

    // Serve-spawned turn children consume their prompt from the CLI args and
    // must not fall through to the interactive stdin prompt afterwards: the
    // daemon keeps the child's stdin pipe open (the remote-confirm slot) until
    // the child is reaped, so a blocking read here would never see EOF, the
    // daemon would never reap the child or complete the turn, and the serve
    // client would stay stuck on a stop button it can never release. Exit
    // cleanly instead, mirroring the EOF path below. Non-serve processes are
    // unaffected (`is_serve_child` is only set by serve-spawned children).
    if crate::ai::background::is_serve_child() {
        app.ignore_next_prompt_interrupt = false;
        crate::ai::driver::signal::request_shutdown(app.shutdown.as_ref());
        return Ok(None);
    }

    let ctx = loop {
        super::proxy::exit_if_backend_changed(app);
        match prompt_user(app) {
            Ok(v) => {
                app.ignore_next_prompt_interrupt = false;
                let Some(input) = v else {
                    break None;
                };
                if super::proxy::try_handle_command(app, &input)?
                    || handle_local_command(app, &input)?
                {
                    continue;
                }
                match prepare_submission(app, input.clone(), true) {
                    Ok(submission) => break Some(submission),
                    Err(err) => {
                        if let Some(editor) = app.prompt_editor.as_mut() {
                            editor.set_prefill(input);
                            editor.set_status_message(err.to_string());
                        }
                        eprintln!("[Error] {err}");
                        continue;
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                if app.ignore_next_prompt_interrupt {
                    app.ignore_next_prompt_interrupt = false;
                    clear_stdin_buffer();
                    continue;
                }
                println!("Exit.");
                crate::ai::driver::signal::request_sigint_shutdown(app.shutdown.as_ref());
                return Ok(None);
            }
            Err(_) if app.shutdown.load(Ordering::Relaxed) => {
                return Ok(None);
            }
            Err(err) => return Err(err.into()),
        }
    };
    let Some(ctx) = ctx else {
        app.ignore_next_prompt_interrupt = false;
        crate::ai::driver::signal::request_shutdown(app.shutdown.as_ref());
        return Ok(None);
    };
    Ok(Some(ctx))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LocalCommand {
    ShowHistory(HistoryPreviewOptions),
    HelpHistory,
    ExportHistory(HistoryPreviewOptions, Option<PathBuf>),
    CopyHistory(HistoryPreviewOptions),
    RewindHistory(HistoryRewindTarget),
    RenderHistoryMessageAt(usize),
    RenderHistoryUserReply(usize),
    ReplayHistory,
    ShowOtherSessionHistory {
        session_id: String,
        options: HistoryPreviewOptions,
    },
    ExportOtherSessionHistory {
        session_id: String,
        options: HistoryPreviewOptions,
        path: Option<PathBuf>,
    },
    CopyOtherSessionHistory {
        session_id: String,
        options: HistoryPreviewOptions,
    },
    ReplayOtherSessionHistory {
        session_id: String,
    },
    RenderOtherSessionMessageAt {
        session_id: String,
        nth_back: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HistoryRoleFilter {
    All,
    User,
    Assistant,
    Tool,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HistoryPreviewOptions {
    count: usize,
    role_filter: HistoryRoleFilter,
    full: bool,
    grep: Option<String>,
}

#[derive(Debug, Clone)]
struct HistoryPreviewItem {
    message: history::Message,
    user_ordinal: Option<usize>,
    message_id: Option<i64>,
    archive_only: bool,
    /// Persisted `source_model` metadata, identifying the producing model for
    /// assistant messages. Legacy or unattributed messages may have no value.
    source_model: Option<String>,
}

fn handle_local_command(app: &mut App, input: &str) -> io::Result<bool> {
    match handle_local_command_inner(app, input) {
        Ok(v) => Ok(v),
        Err(e) => {
            eprintln!("local command error: {e}");
            Ok(true)
        }
    }
}

fn handle_local_command_inner(app: &mut App, input: &str) -> Result<bool, Box<dyn Error>> {
    let Some(command) = parse_local_command(input)? else {
        return Ok(false);
    };

    match command {
        LocalCommand::ShowHistory(options) => {
            println!("{}", render_history_preview(app, options)?);
        }
        LocalCommand::RenderHistoryMessageAt(nth_back) => {
            render_history_message_at(app, nth_back)?;
        }
        LocalCommand::RenderHistoryUserReply(user_ordinal) => {
            render_history_user_reply(app, user_ordinal)?;
        }
        LocalCommand::ReplayHistory => {
            println!("{}", render_history_replay(app)?);
        }
        LocalCommand::ShowOtherSessionHistory {
            session_id,
            options,
        } => {
            let (resolved_id, history_file) = resolve_other_session_history_file(app, &session_id)?;
            println!(
                "{}",
                render_history_preview_for_path(Some(&resolved_id), &history_file, options)?
            );
        }
        LocalCommand::ExportOtherSessionHistory {
            session_id,
            options,
            path,
        } => {
            let (resolved_id, history_file) = resolve_other_session_history_file(app, &session_id)?;
            let path = path.unwrap_or_else(|| default_other_session_export_path(&resolved_id));
            let rendered =
                render_history_preview_for_path(Some(&resolved_id), &history_file, options)?;
            fs::write(&path, rendered)?;
            println!(
                "[history] Exported session {resolved_id} to {}",
                path.display()
            );
        }
        LocalCommand::CopyOtherSessionHistory {
            session_id,
            options,
        } => {
            let (resolved_id, history_file) = resolve_other_session_history_file(app, &session_id)?;
            let rendered =
                render_history_preview_for_path(Some(&resolved_id), &history_file, options)?;
            string_content::set_clipboard_content(&rendered)?;
            println!("[history] Copied session {resolved_id} preview to clipboard.");
        }
        LocalCommand::ReplayOtherSessionHistory { session_id } => {
            let (resolved_id, history_file) = resolve_other_session_history_file(app, &session_id)?;
            println!(
                "{}",
                render_history_replay_for_path(Some(&resolved_id), &history_file)?
            );
        }
        LocalCommand::RenderOtherSessionMessageAt {
            session_id,
            nth_back,
        } => {
            let (resolved_id, history_file) = resolve_other_session_history_file(app, &session_id)?;
            render_other_session_message_at(&resolved_id, &history_file, nth_back)?;
        }
        LocalCommand::HelpHistory => {
            print_history_help();
        }
        LocalCommand::ExportHistory(options, output_path) => {
            let path = output_path.unwrap_or_else(|| default_history_export_path(app));
            let rendered = render_history_preview(app, options)?;
            fs::write(&path, rendered)?;
            println!("[history] Exported to {}", path.display());
        }
        LocalCommand::CopyHistory(options) => {
            let rendered = render_history_preview(app, options)?;
            string_content::set_clipboard_content(&rendered)?;
            println!("[history] Copied preview to clipboard.");
        }
        LocalCommand::RewindHistory(target) => {
            let plan = plan_history_rewind(app, target)?;
            if plan.removed_messages == 0 {
                show_prompt_status_or_print(app, "[history] Nothing to rewind.");
                return Ok(true);
            }
            let confirm = crate::commonw::prompt::prompt_yes_or_no_interruptible(&format!(
                "Rewind from user input u{} and remove {} message(s)? (y/n): ",
                plan.user_ordinal, plan.removed_messages
            ));
            if confirm != Some(true) {
                show_prompt_status_or_print(app, "canceled by user.");
                return Ok(true);
            }
            let message = apply_history_rewind(app, plan)?;
            show_prompt_status_or_print(app, message);
        }
    }
    Ok(true)
}

fn parse_local_command(input: &str) -> Result<Option<LocalCommand>, Box<dyn Error>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let normalized = if let Some(rest) = trimmed.strip_prefix('/') {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(':') {
        rest
    } else {
        return Ok(None);
    };
    let mut parts = normalized.split_whitespace();
    let Some(command) = parts.next() else {
        return Ok(None);
    };
    match command {
        "history" => parse_history_local_command(parts.collect::<Vec<_>>().as_slice()),
        _ => Ok(None),
    }
}

fn parse_history_local_command(args: &[&str]) -> Result<Option<LocalCommand>, Box<dyn Error>> {
    if args.first().copied() == Some("rewind") {
        return parse_history_rewind_target(&args[1..])
            .map(|target| Some(LocalCommand::RewindHistory(target)))
            .map_err(|error| error.into());
    }
    if let Some(&first) = args.first()
        && let Some(session_id) = first.strip_prefix('@')
    {
        if session_id.is_empty() {
            return Err("missing session id after `@`".into());
        }
        return parse_other_session_history_command(session_id.to_string(), &args[1..]).map(Some);
    }
    if let Some(&first) = args.first()
        && let Some(raw) = first.strip_prefix('u').or_else(|| first.strip_prefix('U'))
        && !raw.is_empty()
        && raw.bytes().all(|byte| byte.is_ascii_digit())
    {
        if args.len() > 1 {
            return Err("`/history u<N>` takes no additional arguments".into());
        }
        let user_ordinal = raw
            .parse::<usize>()
            .map_err(|_| format!("invalid user message selector: {first}"))?;
        if user_ordinal == 0 {
            return Err("user ordinal must be >= 1".into());
        }
        return Ok(Some(LocalCommand::RenderHistoryUserReply(user_ordinal)));
    }
    if let Some(&first) = args.first()
        && is_history_session_selector(first)
    {
        return parse_other_session_history_command(first.to_string(), &args[1..]).map(Some);
    }
    // `/history last [N]`: replay the Nth most recent assistant conclusion
    // message (1 = latest) through the markdown renderer.
    if args.first().copied() == Some("last") {
        let nth_back = match args.get(1) {
            None => 1,
            Some(&raw) => raw.parse::<usize>().map_err(|_| {
                "`/history last` expects an optional positive number, e.g. /history last 3"
                    .to_string()
            })?,
        };
        if nth_back == 0 {
            return Err("`/history last` index must be >= 1".into());
        }
        if args.len() > 2 {
            return Err("`/history last` takes at most one argument".into());
        }
        return Ok(Some(LocalCommand::RenderHistoryMessageAt(nth_back)));
    }
    // `/history replay`: replay the most recent assistant conclusion text only
    // (no tool/thinking steps).
    if args.first().copied() == Some("replay") {
        if args.len() > 1 {
            return Err("`/history replay` takes no arguments".into());
        }
        return Ok(Some(LocalCommand::ReplayHistory));
    }
    let (options, action) = parse_history_preview_options(args)?;
    Ok(Some(match action {
        HistoryAction::Show => LocalCommand::ShowHistory(options),
        HistoryAction::Help => LocalCommand::HelpHistory,
        HistoryAction::Export(path) => {
            LocalCommand::ExportHistory(options, path.map(PathBuf::from))
        }
        HistoryAction::Copy => LocalCommand::CopyHistory(options),
    }))
}

/// True when `token` can start a cross-session `/history <session-id> ...`
/// selector. Reserved preview keywords and bare numbers keep their existing
/// current-session meaning, so `/history last 3` and `/history 10` never
/// become a session lookup; anything else is treated as a session-id
/// candidate and validated on resolve.
fn is_history_session_selector(token: &str) -> bool {
    if token.trim().is_empty() {
        return false;
    }
    if token.parse::<usize>().is_ok() {
        return false;
    }
    !matches!(
        token,
        "full"
            | "user"
            | "assistant"
            | "tool"
            | "system"
            | "grep"
            | "rewind"
            | "export"
            | "copy"
            | "last"
            | "replay"
            | "help"
    )
}

/// Parses `/history <session-id> ...` without touching the current session.
/// `last [N]` replays the Nth most recent assistant conclusion with markdown
/// rendering (same as `/history last [N]`); other forms select a message
/// preview to show, export, or copy. Text-only replay uses the explicit `replay` form.
/// Mutations are rejected here so cross-session history stays read-only.
fn parse_other_session_history_command(
    session_id: String,
    rest: &[&str],
) -> Result<LocalCommand, Box<dyn Error>> {
    if rest.first().copied() == Some("replay") {
        if rest.len() > 1 {
            return Err("`/history <session> replay` takes no arguments".into());
        }
        return Ok(LocalCommand::ReplayOtherSessionHistory { session_id });
    }
    if rest.first().copied() == Some("rewind") {
        return Err(
            "cross-session history is read-only; `/history rewind` only affects the current session"
                .into(),
        );
    }
    if rest.first().copied() == Some("last") {
        let nth_back = match rest.len() {
            1 => 1,
            2 => rest[1]
                .parse::<usize>()
                .map_err(|_| {
                    "`/history <session> last` expects an optional positive number, e.g. /history <session> last 3"
                })?,
            _ => return Err("`/history <session> last` takes at most one argument".into()),
        };
        if nth_back < 1 {
            return Err("`/history <session> last` index must be >= 1".into());
        }
        return Ok(LocalCommand::RenderOtherSessionMessageAt {
            session_id,
            nth_back,
        });
    }
    let (options, action) = parse_history_preview_options(rest)?;
    Ok(match action {
        HistoryAction::Show => LocalCommand::ShowOtherSessionHistory {
            session_id,
            options,
        },
        HistoryAction::Help => LocalCommand::HelpHistory,
        HistoryAction::Export(path) => LocalCommand::ExportOtherSessionHistory {
            session_id,
            options,
            path: path.map(PathBuf::from),
        },
        HistoryAction::Copy => LocalCommand::CopyOtherSessionHistory {
            session_id,
            options,
        },
    })
}

/// Resolves a `/history <session-id>` selector to its persisted history file.
/// Accepts an exact id, the `current` alias, or a unique id prefix; anything
/// else reports a missing or ambiguous selector, listing matching prefixes
/// when ambiguous. (`last` stays a current-session replay verb.)
fn resolve_other_session_history_file(
    app: &App,
    selector: &str,
) -> Result<(String, PathBuf), Box<dyn Error>> {
    use crate::ai::history::SessionStore;

    let store = SessionStore::new(app.config.history_file.as_path());
    let selector = selector.trim();
    if selector == "current" {
        return Ok((
            app.session_id.clone(),
            store.session_history_file(&app.session_id),
        ));
    }
    if let Err(error) = SessionStore::validate_session_id(selector) {
        return Err(format!("invalid session id '{selector}': {error}").into());
    }
    if store.session_exists(selector)? {
        let path = store.session_history_file(selector);
        return Ok((selector.to_string(), path));
    }
    let matches = store
        .list_sessions()?
        .into_iter()
        .filter(|session| session.id.starts_with(selector))
        .collect::<Vec<_>>();
    match matches.len() {
        0 => Err(format!("session '{selector}' not found; list sessions with /sessions").into()),
        1 => {
            let id = matches[0].id.clone();
            let path = store.session_history_file(&id);
            Ok((id, path))
        }
        _ => {
            let mut hint = matches
                .iter()
                .take(5)
                .map(|session| session.id.clone())
                .collect::<Vec<_>>()
                .join(", ");
            if matches.len() > 5 {
                hint.push_str(", ...");
            }
            Err(format!(
                "session prefix '{selector}' matches {} sessions: {hint}",
                matches.len()
            )
            .into())
        }
    }
}

fn default_other_session_export_path(session_id: &str) -> PathBuf {
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(format!("history-{session_id}.txt"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HistoryAction {
    Show,
    Help,
    Export(Option<String>),
    Copy,
}

fn parse_history_preview_options(
    args: &[&str],
) -> Result<(HistoryPreviewOptions, HistoryAction), Box<dyn Error>> {
    let mut options = HistoryPreviewOptions {
        count: HISTORY_PREVIEW_DEFAULT_COUNT,
        role_filter: HistoryRoleFilter::All,
        full: false,
        grep: None,
    };
    let mut action = HistoryAction::Show;
    let mut idx = 0usize;
    // A bare `/history` is a quick peek; a role-filtered query wants every
    // match, so it defaults to the cap unless `full` or an explicit count has
    // set the preview size during parsing.
    let mut role_filtered = false;
    let mut explicit_count = false;

    while idx < args.len() {
        match args[idx] {
            "full" => {
                options.full = true;
                options.count = HISTORY_PREVIEW_FULL_COUNT;
                idx += 1;
            }
            "user" => {
                options.role_filter = HistoryRoleFilter::User;
                role_filtered = true;
                idx += 1;
            }
            "assistant" => {
                options.role_filter = HistoryRoleFilter::Assistant;
                role_filtered = true;
                idx += 1;
            }
            "tool" => {
                options.role_filter = HistoryRoleFilter::Tool;
                role_filtered = true;
                idx += 1;
            }
            "system" => {
                options.role_filter = HistoryRoleFilter::System;
                role_filtered = true;
                idx += 1;
            }
            "grep" => {
                let keyword = args[idx + 1..].join(" ");
                if keyword.trim().is_empty() {
                    return Err("`/history grep` requires a keyword".into());
                }
                options.grep = Some(keyword);
                break;
            }
            "export" => {
                action = HistoryAction::Export(args.get(idx + 1).map(|s| (*s).to_string()));
                break;
            }
            "copy" => {
                action = HistoryAction::Copy;
                break;
            }
            "help" => {
                action = HistoryAction::Help;
                break;
            }
            raw => {
                options.count = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid /history argument: {raw}"))?
                    .clamp(1, HISTORY_PREVIEW_MAX_COUNT);
                explicit_count = true;
                idx += 1;
                continue;
            }
        }
    }

    if !explicit_count && role_filtered && !options.full {
        options.count = HISTORY_PREVIEW_MAX_COUNT;
    }
    Ok((options, action))
}

fn render_history_preview(
    app: &App,
    options: HistoryPreviewOptions,
) -> Result<String, Box<dyn Error>> {
    let grep = options.grep.clone();
    let full = options.full;
    let label = match options.role_filter {
        HistoryRoleFilter::All => "message(s)",
        HistoryRoleFilter::User => "user message(s)",
        HistoryRoleFilter::Assistant => "assistant message(s)",
        HistoryRoleFilter::Tool => "tool message(s)",
        HistoryRoleFilter::System => "system message(s)",
    };
    let grep_suffix = options
        .grep
        .as_deref()
        .map(|grep| format!(" matching \"{}\"", grep))
        .unwrap_or_default();
    let shown = collect_history_messages(app, options)?;
    if shown.is_empty() {
        return Ok("[history] No recent messages.".to_string());
    }

    let total = shown.len();
    let mut out = format!(
        "[history] Showing {} recent {}{}:\n",
        total, label, grep_suffix
    );
    for (idx, item) in shown.iter().enumerate() {
        let content = if full {
            highlight_history_keyword(
                &searchable_history_content(&item.message.content),
                grep.as_deref(),
            )
        } else {
            summarize_history_content(
                &item.message.content,
                HISTORY_PREVIEW_MAX_CHARS,
                grep.as_deref(),
            )
        };
        let marker =
            if item.archive_only && matches!(item.message.role.as_str(), "user" | "assistant") {
                " (archive-only; unavailable for reply references)".to_string()
            } else {
                item.user_ordinal
                    .map(|ordinal| format!(" (u{ordinal})"))
                    .unwrap_or_default()
            };
        // Attribute assistant content to the model that produced it; user and
        // tool rows carry the then-active model too, which would be misleading.
        let marker = if history::reply_reference::assistant_body(&item.message).is_some() {
            format!(
                "{marker}{}",
                item.message_id
                    .map(|id| format!(" (m{id})"))
                    .unwrap_or_default()
            )
        } else {
            marker
        };
        let model_tag = if item.message.role == "assistant" {
            item.source_model
                .as_deref()
                .map(|model| format!(" (model: {model})"))
                .unwrap_or_default()
        } else {
            String::new()
        };
        out.push_str(&format!(
            "{}. [{}] {}{}{}\n",
            idx + 1,
            item.message.role,
            content,
            marker,
            model_tag,
        ));
    }
    Ok(out.trim_end().to_string())
}

pub(crate) fn last_assistant_conclusion_text(app: &App) -> Result<Option<String>, Box<dyn Error>> {
    Ok(assistant_conclusion_text_at(app, 1)?.map(|(text, _)| text))
}

/// Find the `nth_back`-most-recent assistant conclusion (1 = most recent):
/// an assistant message with no tool calls and non-empty text content. Returns
/// the text together with its persisted `source_model` provenance (when known),
/// so replay paths can attribute the rendered content to its producing model.
pub(crate) fn assistant_conclusion_text_at(
    app: &App,
    nth_back: usize,
) -> Result<Option<(String, Option<String>)>, Box<dyn Error>> {
    let history_file = active_history_path(app);
    let messages = history::build_message_arr_with_models(&history_file)?;
    let mut seen = 0usize;
    Ok(messages.iter().rev().find_map(|(message, source_model)| {
        if message.role != "assistant" {
            return None;
        }
        let has_tool_calls = message
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty());
        if has_tool_calls {
            return None;
        }
        let text = history::reply_reference::assistant_body(message)?;
        seen += 1;
        (seen == nth_back).then_some((text, source_model.clone()))
    }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HistoryUserReplyLookup {
    Found(String, Option<String>),
    UserNotFound,
    ReplyNotFound,
}

fn is_real_history_user(message: &history::Message) -> bool {
    message.role == "user" && !history::is_runtime_synthetic_user_message(message)
}

fn history_user_reply_at_path(
    history_file: &Path,
    target_ordinal: usize,
) -> Result<HistoryUserReplyLookup, Box<dyn Error>> {
    let messages = history::build_message_arr_with_models(history_file)?;
    let mut user_ordinal = 0usize;
    let mut target_found = false;
    let mut reply = None;

    for (message, source_model) in messages {
        if is_real_history_user(&message) {
            if target_found {
                break;
            }
            user_ordinal += 1;
            target_found = user_ordinal == target_ordinal;
            continue;
        }
        if !target_found || message.role != "assistant" {
            continue;
        }
        if message
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty())
        {
            continue;
        }
        if let Some(text) = history::reply_reference::assistant_body(&message) {
            reply = Some((text, source_model));
        }
    }

    Ok(match (target_found, reply) {
        (_, Some((text, source_model))) => HistoryUserReplyLookup::Found(text, source_model),
        (true, None) => HistoryUserReplyLookup::ReplyNotFound,
        (false, None) => HistoryUserReplyLookup::UserNotFound,
    })
}

/// `/history last [N]`: replay the Nth most recent assistant conclusion
/// message (1 = latest), rendered through the terminal markdown renderer.
fn render_history_message_at(app: &App, nth_back: usize) -> Result<(), Box<dyn Error>> {
    if let Ok(Some(id)) =
        history::reply_reference::conclusion_at(&active_history_path(app), None, nth_back)
    {
        println!("[history] Assistant reply (m{id})");
    }
    match assistant_conclusion_text_at(app, nth_back)? {
        Some((text, source_model)) => {
            // Label the replay with the model that produced it (display-only;
            // the replayed body itself stays untouched).
            if let Some(model) = source_model {
                println!("[history] This message was produced by model: {model}");
            }
            // Apply the current display-only postprocessor, as for live turns.
            let text = super::turn_runtime::postprocess_terminal_text(text);
            crate::ai::stream::render_markdown_block(&text)?;
            Ok(())
        }
        None => {
            println!(
                "[history] No assistant conclusion found at index {nth_back} in recent history."
            );
            Ok(())
        }
    }
}

/// `/history u<N>`: replay the final assistant conclusion associated with the
/// selected user row, stopping at the next user row that `/history user` would
/// number. Tool-call steps and empty assistant messages are not conclusions.
fn render_history_user_reply(app: &App, user_ordinal: usize) -> Result<(), Box<dyn Error>> {
    let history_file = active_history_path(app);
    if let Ok(Some(id)) =
        history::reply_reference::conclusion_at(&history_file, Some(user_ordinal), 1)
    {
        println!("[history] Assistant reply (m{id})");
    }
    match history_user_reply_at_path(&history_file, user_ordinal)? {
        HistoryUserReplyLookup::Found(text, source_model) => {
            match source_model {
                Some(model) => println!(
                    "[history] Assistant reply to user message u{user_ordinal} (model: {model}):"
                ),
                None => println!("[history] Assistant reply to user message u{user_ordinal}:"),
            }
            let text = super::turn_runtime::postprocess_terminal_text(text);
            crate::ai::stream::render_markdown_block(&text)?;
        }
        HistoryUserReplyLookup::UserNotFound => {
            println!("[history] User message u{user_ordinal} was not found.");
        }
        HistoryUserReplyLookup::ReplyNotFound => {
            println!("[history] No assistant conclusion found for user message u{user_ordinal}.");
        }
    }
    Ok(())
}

/// `/history <session> last [N]`: replay the Nth most recent assistant
/// conclusion from another session, rendered through the same terminal
/// markdown renderer as `/history last [N]`.
fn render_other_session_message_at(
    session_id: &str,
    history_file: &Path,
    nth_back: usize,
) -> Result<(), Box<dyn Error>> {
    if let Ok(Some(id)) = history::reply_reference::conclusion_at(history_file, None, nth_back) {
        println!("[history] Assistant reply (m{id})");
    }
    match assistant_conclusion_text_at_path(history_file, nth_back)? {
        Some((text, source_model)) => {
            match source_model {
                Some(model) => println!(
                    "[history] Session {session_id} message was produced by model: {model}"
                ),
                None => println!("[history] Session {session_id} message (last {nth_back}):"),
            }
            let text = super::turn_runtime::postprocess_terminal_text(text);
            crate::ai::stream::render_markdown_block(&text)?;
            Ok(())
        }
        None => {
            println!(
                "[history] No assistant conclusion found at index {nth_back} in session {session_id}."
            );
            Ok(())
        }
    }
}

/// Render `/history replay` as the latest assistant conclusion text, skipping
/// tool-call messages and reasoning, even if the latest turn has no conclusion.
fn render_history_replay(app: &App) -> Result<String, Box<dyn Error>> {
    Ok(match last_assistant_conclusion_text(app)? {
        Some(text) => text,
        None => "[history] No assistant conclusion found in recent history.".to_string(),
    })
}

/// Renders a history preview from an explicit history file. `session_label`
/// is `None` for the current session and `Some(id)` for cross-session reads,
/// so the header always states which session is shown.
fn render_history_preview_for_path(
    session_label: Option<&str>,
    history_file: &Path,
    options: HistoryPreviewOptions,
) -> Result<String, Box<dyn Error>> {
    let grep = options.grep.clone();
    let full = options.full;
    let label = match options.role_filter {
        HistoryRoleFilter::All => "message(s)",
        HistoryRoleFilter::User => "user message(s)",
        HistoryRoleFilter::Assistant => "assistant message(s)",
        HistoryRoleFilter::Tool => "tool message(s)",
        HistoryRoleFilter::System => "system message(s)",
    };
    let grep_suffix = options
        .grep
        .as_deref()
        .map(|grep| format!(" matching \"{}\"", grep))
        .unwrap_or_default();
    let shown = collect_history_messages_for_path(history_file, options)?;
    if shown.is_empty() {
        return Ok(match session_label {
            Some(id) => format!("[history] No recent messages in session {id}."),
            None => "[history] No recent messages.".to_string(),
        });
    }
    let total = shown.len();
    // Keep the exact current-session wording, and append the session scope
    // for cross-session reads.
    let mut out = match session_label {
        Some(id) => format!(
            "[history] Showing {} recent {}{} in session {}:\n",
            total, label, grep_suffix, id
        ),
        None => format!(
            "[history] Showing {} recent {}{}:\n",
            total, label, grep_suffix
        ),
    };
    for (idx, item) in shown.iter().enumerate() {
        let content = if full {
            highlight_history_keyword(
                &searchable_history_content(&item.message.content),
                grep.as_deref(),
            )
        } else {
            summarize_history_content(
                &item.message.content,
                HISTORY_PREVIEW_MAX_CHARS,
                grep.as_deref(),
            )
        };
        let marker =
            if item.archive_only && matches!(item.message.role.as_str(), "user" | "assistant") {
                " (archive-only; unavailable for reply references)".to_string()
            } else {
                item.user_ordinal
                    .map(|ordinal| format!(" (u{ordinal})"))
                    .unwrap_or_default()
            };
        let marker = if history::reply_reference::assistant_body(&item.message).is_some() {
            format!(
                "{marker}{}",
                item.message_id
                    .map(|id| format!(" (m{id})"))
                    .unwrap_or_default()
            )
        } else {
            marker
        };
        let model_tag = if item.message.role == "assistant" {
            item.source_model
                .as_deref()
                .map(|model| format!(" (model: {model})"))
                .unwrap_or_default()
        } else {
            String::new()
        };
        out.push_str(&format!(
            "{}. [{}] {}{}{}\n",
            idx + 1,
            item.message.role,
            content,
            marker,
            model_tag,
        ));
    }
    Ok(out.trim_end().to_string())
}

/// Reads the `nth_back`-most-recent assistant conclusion from an explicit history file.
fn assistant_conclusion_text_at_path(
    history_file: &Path,
    nth_back: usize,
) -> Result<Option<(String, Option<String>)>, Box<dyn Error>> {
    let messages = history::build_message_arr_with_models(history_file)?;
    let mut seen = 0usize;
    Ok(messages.iter().rev().find_map(|(message, source_model)| {
        if message.role != "assistant" {
            return None;
        }
        let has_tool_calls = message
            .tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty());
        if has_tool_calls {
            return None;
        }
        let text = history::reply_reference::assistant_body(message)?;
        seen += 1;
        (seen == nth_back).then_some((text, source_model.clone()))
    }))
}

fn render_history_replay_for_path(
    session_label: Option<&str>,
    history_file: &Path,
) -> Result<String, Box<dyn Error>> {
    Ok(match assistant_conclusion_text_at_path(history_file, 1)? {
        Some((text, _)) => match session_label {
            Some(id) => format!("[history] Latest assistant conclusion in session {id}:\n{text}"),
            None => text,
        },
        None => match session_label {
            Some(id) => format!("[history] No assistant conclusion found in session {id}."),
            None => "[history] No assistant conclusion found in recent history.".to_string(),
        },
    })
}

fn collect_history_messages_for_path(
    history_file: &Path,
    options: HistoryPreviewOptions,
) -> Result<Vec<HistoryPreviewItem>, Box<dyn Error>> {
    let messages = history::reply_reference::history_view(history_file)?;
    let mut user_ordinal = 0usize;
    let filtered = messages
        .into_iter()
        .filter_map(|(message, source_model, message_id)| {
            let is_real_user = is_real_history_user(&message);
            let archive_only = is_sqlite_path(history_file) && message_id.is_none();
            let ordinal = if is_real_user && !archive_only {
                user_ordinal += 1;
                Some(user_ordinal)
            } else {
                None
            };
            let role_matches = match options.role_filter {
                HistoryRoleFilter::All => true,
                HistoryRoleFilter::User => is_real_user,
                HistoryRoleFilter::Assistant => message.role == "assistant",
                HistoryRoleFilter::Tool => message.role == "tool",
                HistoryRoleFilter::System => crate::ai::history::is_system_like_role(&message.role),
            };
            role_matches.then_some(HistoryPreviewItem {
                message,
                user_ordinal: ordinal,
                message_id,
                archive_only,
                source_model,
            })
        })
        .filter(|item| {
            options.grep.as_deref().is_none_or(|needle| {
                let haystack =
                    searchable_history_content(&item.message.content).to_ascii_lowercase();
                haystack.contains(&needle.to_ascii_lowercase())
            })
        })
        .collect::<Vec<_>>();
    let shown = if filtered.len() > options.count {
        filtered[filtered.len() - options.count..].to_vec()
    } else {
        filtered
    };
    Ok(shown)
}

fn collect_history_messages(
    app: &App,
    options: HistoryPreviewOptions,
) -> Result<Vec<HistoryPreviewItem>, Box<dyn Error>> {
    let history_file = active_history_path(app);
    let messages = history::reply_reference::history_view(&history_file)?;
    let mut user_ordinal = 0usize;
    let filtered = messages
        .into_iter()
        .filter_map(|(message, source_model, message_id)| {
            let is_real_user = is_real_history_user(&message);
            let archive_only = is_sqlite_path(&history_file) && message_id.is_none();
            let ordinal = if is_real_user && !archive_only {
                user_ordinal += 1;
                Some(user_ordinal)
            } else {
                None
            };
            let role_matches = match options.role_filter {
                HistoryRoleFilter::All => true,
                HistoryRoleFilter::User => is_real_user,
                HistoryRoleFilter::Assistant => message.role == "assistant",
                HistoryRoleFilter::Tool => message.role == "tool",
                HistoryRoleFilter::System => crate::ai::history::is_system_like_role(&message.role),
            };
            role_matches.then_some(HistoryPreviewItem {
                message,
                user_ordinal: ordinal,
                message_id,
                archive_only,
                source_model,
            })
        })
        .filter(|item| {
            options.grep.as_deref().is_none_or(|needle| {
                let haystack =
                    searchable_history_content(&item.message.content).to_ascii_lowercase();
                haystack.contains(&needle.to_ascii_lowercase())
            })
        })
        .collect::<Vec<_>>();
    let shown = if filtered.len() > options.count {
        filtered[filtered.len() - options.count..].to_vec()
    } else {
        filtered
    };
    Ok(shown)
}

#[derive(Debug, Clone)]
struct HistoryRewindPlan {
    user_ordinal: usize,
    keep_messages: usize,
    legacy_keep_messages: Option<Vec<history::Message>>,
    removed_messages: usize,
    preview: String,
}

fn plan_history_rewind(
    app: &App,
    target: HistoryRewindTarget,
) -> Result<HistoryRewindPlan, Box<dyn Error>> {
    let history_file = active_history_path(app);
    let resolve = |messages: &[history::Message]| {
        let ordinal = resolve_rewind_target(messages, target)?;
        let (index, preview) = find_user_message_by_ordinal(messages, ordinal)
            .ok_or_else(|| format!("user input u{ordinal} not found"))?;
        Ok((index, (ordinal, preview)))
    };
    let (keep_messages, total_messages, (user_ordinal, preview), legacy_keep_messages) =
        if is_sqlite_path(&history_file) {
            let (keep, total, resolved) =
                history::with_rewind_user_messages_sqlite(&history_file, resolve)?;
            (keep, total, resolved, None)
        } else {
            let mut messages = history::build_message_arr(usize::MAX, &history_file)?;
            let (index, resolved) = resolve(&messages)?;
            let total = messages.len();
            messages.truncate(index);
            (index, total, resolved, Some(messages))
        };
    Ok(HistoryRewindPlan {
        user_ordinal,
        removed_messages: total_messages.saturating_sub(keep_messages),
        keep_messages,
        legacy_keep_messages,
        preview,
    })
}

fn apply_history_rewind(app: &mut App, plan: HistoryRewindPlan) -> Result<String, Box<dyn Error>> {
    let history_file = active_history_path(app);
    let ledger_messages = match plan.legacy_keep_messages {
        Some(messages) => messages,
        None => history::read_rewind_ledger_messages_sqlite(&history_file, plan.keep_messages)?,
    };
    history::truncate_history_messages(&history_file, plan.keep_messages)?;
    history::invalidate_context_history_cache_for(&history_file);
    crate::ai::driver::commands::session::clear_session_local_runtime_state(app);
    crate::ai::driver::commands::session::reset_stale_patch_targets_from_messages(
        app,
        &ledger_messages,
    )?;
    // Clear explicit tool activation so the removed turn cannot leak enable_tools state.
    crate::ai::tools::enable_tools::clear_explicitly_enabled_tools(&app.session_id);
    Ok(format!(
        "[history] Rewound from u{}: {} · removed {} message(s); kept {} message(s).",
        plan.user_ordinal, plan.preview, plan.removed_messages, plan.keep_messages
    ))
}

fn show_prompt_status_or_print(app: &mut App, message: impl Into<String>) {
    let message = message.into();
    if let Some(editor) = app.prompt_editor.as_mut() {
        editor.set_status_message(message);
    } else {
        println!("{message}");
    }
}

fn resolve_rewind_target(
    messages: &[history::Message],
    target: HistoryRewindTarget,
) -> Result<usize, Box<dyn Error>> {
    match target {
        HistoryRewindTarget::UserOrdinal(ordinal) => Ok(ordinal),
        HistoryRewindTarget::LatestUser => {
            let count = count_real_users(messages, is_real_history_user);
            if count == 0 {
                Err("no user input found in history".into())
            } else {
                Ok(count)
            }
        }
        HistoryRewindTarget::Grep(keyword) => {
            let needle = keyword.to_ascii_lowercase();
            let mut matches = Vec::new();
            for (ordinal, _, message) in real_user_ordinal_entries(messages, is_real_history_user) {
                let text = searchable_history_content(&message.content);
                if text.to_ascii_lowercase().contains(&needle) {
                    matches.push((ordinal, text));
                }
            }
            match matches.len() {
                0 => Err(format!("no user input matching {:?}", keyword).into()),
                1 => Ok(matches[0].0),
                _ => {
                    let mut msg = format!(
                        "{} user inputs match {:?}; use /history rewind u<N>:\n",
                        matches.len(),
                        keyword
                    );
                    for (ordinal, text) in matches.into_iter().take(8) {
                        msg.push_str(&format!(
                            "  u{} {}\n",
                            ordinal,
                            truncate_for_terminal(
                                &text.split_whitespace().collect::<Vec<_>>().join(" "),
                                120
                            )
                        ));
                    }
                    Err(msg.trim_end().to_string().into())
                }
            }
        }
    }
}

fn find_user_message_by_ordinal(
    messages: &[history::Message],
    target_ordinal: usize,
) -> Option<(usize, String)> {
    for (ordinal, idx, message) in real_user_ordinal_entries(messages, is_real_history_user) {
        if ordinal == target_ordinal {
            let preview = truncate_for_terminal(
                &searchable_history_content(&message.content)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                120,
            );
            return Some((idx, preview));
        }
    }
    None
}

fn active_history_path(app: &App) -> std::path::PathBuf {
    if !app.session_history_file.as_os_str().is_empty() {
        app.session_history_file.clone()
    } else {
        app.config.history_file.clone()
    }
}

fn summarize_history_content(
    value: &serde_json::Value,
    max_chars: usize,
    grep: Option<&str>,
) -> String {
    let raw = searchable_history_content(value);
    let single_line = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let truncated = truncate_for_terminal(&single_line, max_chars);
    highlight_history_keyword(&truncated, grep)
}

fn searchable_history_content(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts)
            if parts.iter().any(|part| {
                part.get("kind").and_then(serde_json::Value::as_str) == Some("message")
            }) =>
        {
            history::value_to_string(value)
        }
        other => {
            let mut redacted = other.clone();
            history::redact_inline_image_data(&mut redacted);
            serde_json::to_string(&redacted).unwrap_or_else(|_| "<non-string content>".to_string())
        }
    }
}

fn truncate_for_terminal(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let mut out = String::new();
    for (idx, ch) in value.chars().enumerate() {
        if idx >= max_chars {
            break;
        }
        out.push(ch);
    }
    out.push_str("...");
    out
}

fn highlight_history_keyword(value: &str, grep: Option<&str>) -> String {
    let Some(needle) = grep.map(str::trim).filter(|needle| !needle.is_empty()) else {
        return value.to_string();
    };
    let Ok(pattern) = RegexBuilder::new(&regex::escape(needle))
        .case_insensitive(true)
        .build()
    else {
        return value.to_string();
    };

    pattern
        .replace_all(value, |caps: &regex::Captures| {
            // Highlight follows the active theme (`accent.marked`) instead of a
            // fixed 16-color escape, so a search hit looks the same in every
            // palette.
            format!(
                "{BOLD}{}{}{RESET}",
                theme::current().accent_marked,
                &caps[0]
            )
        })
        .into_owned()
}

fn default_history_export_path(app: &App) -> PathBuf {
    let file_name = if app.session_id.trim().is_empty() {
        "history-export.txt".to_string()
    } else {
        format!("history-{}.txt", app.session_id)
    };
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(file_name)
}

pub(in crate::ai) const IMAGE_PLACEHOLDER_PREFIX: &str = "[[image:";
pub(in crate::ai) const IMAGE_PLACEHOLDER_SUFFIX: &str = "]]";

/// Names or paths referenced by `[[image:name]]` placeholders in `prompt`,
/// in order of first appearance, deduplicated. The prompt itself is left
/// untouched. Serve-chat clients reuse this to upload pasted images with the
/// turn: a remote server shares no filesystem with the client, so the files
/// must travel inside the request; the server stages them under the same
/// names before running, and the existing placeholder resolution then finds
/// them unchanged.
pub(in crate::ai) fn inline_image_filenames(prompt: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = prompt;
    while let Some(start) = rest.find(IMAGE_PLACEHOLDER_PREFIX) {
        let search_start = start + IMAGE_PLACEHOLDER_PREFIX.len();
        let Some(end_rel) = rest[search_start..].find(IMAGE_PLACEHOLDER_SUFFIX) else {
            break;
        };
        let name = rest[search_start..search_start + end_rel]
            .trim()
            .to_string();
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
        rest = &rest[search_start + end_rel + IMAGE_PLACEHOLDER_SUFFIX.len()..];
    }
    names
}

fn extract_at_file_references(question: &mut String) -> crate::ai::types::FileParseResult {
    let mut parsed = crate::ai::types::FileParseResult::default();
    let mut rewritten = String::with_capacity(question.len());
    let chars: Vec<char> = question.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        if chars[i] != '@' || !at_ref_can_start(&chars, i) {
            rewritten.push(chars[i]);
            i += 1;
            continue;
        }

        let Some((next_index, raw_path)) = parse_at_ref_candidate(&chars, i) else {
            rewritten.push(chars[i]);
            i += 1;
            continue;
        };

        let Some(path) = normalize_existing_ref_path(&raw_path) else {
            rewritten.push(chars[i]);
            i += 1;
            continue;
        };

        files::classify_file_reference(&mut parsed, &path);
        if !parsed.text_files.iter().any(|candidate| candidate == &path)
            && !parsed
                .image_files
                .iter()
                .any(|candidate| candidate == &path)
            && !parsed
                .binary_files
                .iter()
                .any(|candidate| candidate == &path)
        {
            rewritten.push(chars[i]);
            i += 1;
            continue;
        }

        i = next_index;
    }

    *question = rewritten;
    parsed
}

/// Extract and remove `@skills:<name>` / `@skill:<name>` references (user
/// skill selections) from the input. Returns the selected names, deduplicated
/// case-insensitively. Extracted tokens are deleted from `question` so they
/// never reach the model text; the live talk-card path uses this too so
/// room-delivered mentions force-activate exactly like user input.
pub(crate) fn extract_forced_skill_references(question: &mut String) -> Vec<String> {
    let chars: Vec<char> = question.chars().collect();
    let mut rewritten = String::with_capacity(question.len());
    let mut i = 0usize;
    let mut selected: Vec<String> = Vec::new();

    while i < chars.len() {
        if chars[i] != '@' || !at_ref_can_start(&chars, i) {
            rewritten.push(chars[i]);
            i += 1;
            continue;
        }

        // Read the non-whitespace token after `@`.
        let mut idx = i + 1;
        let mut token = String::new();
        while idx < chars.len() && !chars[idx].is_whitespace() {
            token.push(chars[idx]);
            idx += 1;
        }

        let lower = token.to_ascii_lowercase();
        let name = lower
            .strip_prefix("skills:")
            .or_else(|| lower.strip_prefix("skill:"));
        let prefix_len = if lower.starts_with("skills:") {
            "skills:".len()
        } else {
            "skill:".len()
        };
        if name.is_some_and(|n| !n.is_empty()) {
            // Slice the skill name with its original casing (consistent with how it is displayed when matched against the manifest).
            let raw_name: String = token.chars().skip(prefix_len).collect();
            if !selected.iter().any(|n| n.eq_ignore_ascii_case(&raw_name)) {
                selected.push(raw_name);
            }
            i = idx;
            continue;
        }

        rewritten.push(chars[i]);
        i += 1;
    }

    if !selected.is_empty() {
        // Trim outer whitespace left after removing skill references.
        *question = rewritten.trim().to_string();
    }
    selected
}

fn at_ref_can_start(chars: &[char], index: usize) -> bool {
    if index == 0 {
        return true;
    }
    let prev = chars[index - 1];
    prev.is_whitespace() || matches!(prev, '(' | '[' | '{' | '"' | '\'')
}

fn parse_at_ref_candidate(chars: &[char], at_index: usize) -> Option<(usize, String)> {
    let start = at_index + 1;
    if start >= chars.len() {
        return None;
    }

    let quote = chars[start];
    if quote == '"' || quote == '\'' {
        let mut idx = start + 1;
        let mut value = String::new();
        while idx < chars.len() && chars[idx] != quote {
            value.push(chars[idx]);
            idx += 1;
        }
        if idx >= chars.len() || value.trim().is_empty() {
            return None;
        }
        return Some((idx + 1, value));
    }

    let mut idx = start;
    let mut value = String::new();
    while idx < chars.len() && !chars[idx].is_whitespace() {
        value.push(chars[idx]);
        idx += 1;
    }
    if value.is_empty() {
        return None;
    }
    Some((idx, value))
}

fn normalize_existing_ref_path(raw: &str) -> Option<String> {
    let mut candidate = raw.trim().to_string();
    while !candidate.is_empty() {
        let expanded = crate::commonw::utils::expanduser(&candidate).to_string();
        if fs::metadata(&expanded).is_ok() {
            return Some(expanded);
        }
        let Some(last) = candidate.chars().last() else {
            break;
        };
        if !matches!(last, ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '}') {
            break;
        }
        candidate.pop();
    }
    None
}

fn extract_inline_image_paths(question: &mut String) -> Vec<String> {
    let mut images = extract_inline_image_placeholders(question);
    images.retain(|path| !path.is_empty());
    images
}

/// Remove complete placeholders and return their paths, including empty paths for validation.
pub(super) fn extract_inline_image_placeholders(question: &mut String) -> Vec<String> {
    let mut images = Vec::new();
    let mut spans = Vec::new();
    let mut offset = 0;
    // Removing a placeholder can join literal brackets into a new marker.
    while let Some(start_rel) = question[offset..].find(IMAGE_PLACEHOLDER_PREFIX) {
        let start = offset + start_rel;
        let search_start = start + IMAGE_PLACEHOLDER_PREFIX.len();
        let Some(end_rel) = question[search_start..].find(IMAGE_PLACEHOLDER_SUFFIX) else {
            break;
        };
        let end = search_start + end_rel;
        images.push(question[search_start..end].trim().to_string());
        offset = end + IMAGE_PLACEHOLDER_SUFFIX.len();
        spans.push(start..offset);
    }
    if spans.is_empty() {
        return images;
    }

    let mut rewritten = String::with_capacity(question.len());
    let mut last_end = 0;
    for span in spans {
        rewritten.push_str(&question[last_end..span.start]);
        last_end = span.end;
    }
    rewritten.push_str(&question[last_end..]);
    *question = rewritten;
    images
}

/// The placeholder for a pasted image keeps only the file name (`paste-xxxx.png`, readable in an editor),
/// while the actual file lives in the `<session>.assets/` directory. This maps such bare file names back to
/// the session assets directory to get a readable absolute path; an existing absolute/relative path is kept as-is.
fn resolve_inline_image_path(raw: &str, assets_dir: &Path) -> String {
    if Path::new(raw).is_file() {
        return raw.to_string();
    }
    // Only map "bare file names" (no path separator) into the assets directory, avoiding changes to paths the user gave explicitly.
    if !raw.contains('/') && !raw.contains('\\') {
        let candidate = assets_dir.join(raw);
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    raw.to_string()
}

/// Copies images into the active session before the turn is persisted. The
/// immutable copies, rather than a caller's mutable paths, are used for the
/// current request and every later history replay. A source that already is one
/// of these immutable snapshots (e.g. a digest's original image path opened again)
/// is reused instead of copied a second time.
/// `pub(crate)` because the foreground subagent runner attaches caller-provided
/// images to a sub-agent's first turn; the sub-agent path skips
/// `finalize_question`, so it must capture the files itself before the turn
/// is persisted. The `read_file` image followup captures its images here too.
pub(crate) fn snapshot_image_attachments(
    images: Vec<String>,
    assets_dir: &Path,
) -> Result<Vec<String>, Box<dyn Error>> {
    let snapshots_dir = assets_dir.join("attachments");
    fs::create_dir_all(&snapshots_dir)?;
    let snapshots_root = snapshots_dir.canonicalize()?;
    images
        .into_iter()
        .map(|source| {
            if let Ok(existing) = Path::new(&source).canonicalize()
                && existing.starts_with(&snapshots_root)
            {
                return Ok(existing.to_string_lossy().into_owned());
            }
            let name = Path::new(&source)
                .file_name()
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| std::ffi::OsStr::new("image"));
            let destination_dir = snapshots_dir.join(uuid::Uuid::new_v4().to_string());
            fs::create_dir_all(&destination_dir)?;
            let destination = destination_dir.join(name);
            fs::copy(&source, &destination)?;
            Ok(destination.to_string_lossy().into_owned())
        })
        .collect()
}

/// Prepare inline images for input paths that do not run `finalize_question`.
/// Capture before acknowledging queued input so failures remain retryable.
pub(super) fn prepare_inline_image_attachments(
    question: &mut String,
    assets_dir: &Path,
) -> Result<Vec<String>, Box<dyn Error>> {
    let images = extract_inline_image_paths(question);
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let resolved = images
        .into_iter()
        .map(|raw| resolve_inline_image_path(&raw, assets_dir))
        .collect();
    snapshot_image_attachments(resolved, assets_dir)
}

fn apply_text_files_prefix(
    attachments: &mut String,
    text_files: &[String],
) -> Result<(), Box<dyn Error>> {
    if text_files.is_empty() {
        return Ok(());
    }
    let prefix = files::text_file_contents(text_files)?;
    if !prefix.is_empty() {
        if !attachments.is_empty() && !attachments.ends_with('\n') {
            attachments.push('\n');
        }
        attachments.push_str(&prefix);
    }
    Ok(())
}

fn is_pdf_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
}

fn split_pdf_files(files: Vec<String>) -> (Vec<String>, Vec<String>) {
    let mut pdfs = Vec::new();
    let mut unsupported = Vec::new();
    for file in files {
        if is_pdf_path(&file) {
            pdfs.push(file);
        } else {
            unsupported.push(file);
        }
    }
    (pdfs, unsupported)
}

fn build_pdf_text_prefix(pdfs: &[String]) -> String {
    let mut prefix = String::new();
    for path in pdfs {
        let display_name = Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        prefix.push_str("File: ");
        prefix.push_str(display_name);
        prefix.push('\n');

        match parse_pdf(path, PdfParseOptions::default()) {
            Ok(parsed) => {
                let text = parsed.text.as_deref().map(str::trim).unwrap_or_default();
                if text.is_empty() {
                    prefix.push_str("[Attached PDF contains no extractable text]\n");
                } else {
                    prefix.push_str(text);
                    prefix.push('\n');
                }
            }
            Err(PdfParseError::OpenFailed(_)) => {
                prefix.push_str("[Attached PDF could not be read]\n");
            }
            Err(PdfParseError::ParseFailed(_) | PdfParseError::ExtractTextFailed(_)) => {
                prefix.push_str("[Attached PDF text extraction failed]\n");
            }
        }
        prefix.push('\n');
    }
    prefix
}

fn handle_binary_files(
    attachments: &mut String,
    binary_files: Vec<String>,
) -> Result<(), Box<dyn Error>> {
    if binary_files.is_empty() {
        return Ok(());
    }

    let (pdfs, unsupported) = split_pdf_files(binary_files);
    if !pdfs.is_empty() {
        let prefix = build_pdf_text_prefix(&pdfs);
        if !prefix.trim().is_empty() {
            if !attachments.is_empty() && !attachments.ends_with('\n') {
                attachments.push('\n');
            }
            attachments.push_str(&prefix);
        }
    }

    if !unsupported.is_empty() {
        return Err(format!("unsupported binary files: {}", unsupported.join(", ")).into());
    }
    Ok(())
}

fn finalize_question(
    app: &mut App,
    mut question: String,
    history_count: usize,
) -> Result<QuestionContext, Box<dyn Error>> {
    let input_draft = question.clone();
    let reply_selectors = history::reply_reference::extract_selectors(&mut question)?;
    let input_draft = (!reply_selectors.is_empty()).then_some(input_draft);
    // Explicit skill and reply selectors must be removed before file parsing.
    let forced_skills = extract_forced_skill_references(&mut question);
    if !forced_skills.is_empty() {
        app.forced_skills = forced_skills;
        app.forced_skill_source = Some(crate::ai::types::ForcedSkillSource::InlineReference);
    }
    let inline_files = extract_at_file_references(&mut question);
    let mut inline_images = extract_inline_image_paths(&mut question);
    let mut attachments_text = String::new();
    apply_text_files_prefix(&mut attachments_text, &inline_files.text_files)?;
    // Text-extractable references (text files + PDFs) are folded into
    // `attachments_text` instead of being inlined into the question itself,
    // so the persisted user message keeps a provenance boundary (reference
    // parts with name/path) rather than content that could be mistaken for
    // the user's own words.
    if !inline_files.image_files.is_empty() {
        inline_images.extend(inline_files.image_files);
    }
    handle_binary_files(&mut attachments_text, inline_files.binary_files)?;
    if let Some(files) = app.pending_files.take() {
        let parsed = files::parse_files(&files);
        apply_text_files_prefix(&mut attachments_text, &parsed.text_files)?;
        if !parsed.image_files.is_empty() {
            inline_images.extend(parsed.image_files);
        }
        handle_binary_files(&mut attachments_text, parsed.binary_files)?;
    }
    // Images belong to this turn only; resolve placeholders in session assets.
    let assets_dir = {
        use crate::ai::history::SessionStore;
        let store = SessionStore::new(app.config.history_file.as_path());
        store.session_assets_dir(&app.session_id)
    };
    let resolved_images = inline_images
        .into_iter()
        .map(|raw| resolve_inline_image_path(&raw, assets_dir.as_path()))
        .collect();
    app.attached_image_files = snapshot_image_attachments(resolved_images, assets_dir.as_path())?;

    Ok(QuestionContext {
        question,
        attachments_text,
        reply_selectors,
        input_draft,
        history_count,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        HISTORY_PREVIEW_DEFAULT_COUNT, HISTORY_PREVIEW_FULL_COUNT, HISTORY_PREVIEW_MAX_COUNT,
        HistoryAction, HistoryPreviewOptions, HistoryRewindTarget, HistoryRoleFilter,
        HistoryUserReplyLookup, LocalCommand, apply_history_rewind, assistant_conclusion_text_at,
        collect_history_messages_for_path, extract_at_file_references,
        extract_forced_skill_references, finalize_question, highlight_history_keyword,
        history_user_reply_at_path, inline_image_filenames, last_assistant_conclusion_text,
        parse_history_preview_options, parse_local_command, plan_history_rewind,
        render_history_preview, render_history_replay, resolve_inline_image_path,
        searchable_history_content, summarize_history_content, truncate_for_terminal,
    };
    use crate::ai::{
        history::{self, Message, append_history_messages, append_history_messages_for_model},
        theme::{self, BOLD, RESET},
        types::{
            AgentContext, App, AppConfig, FunctionDefinition, SkillBiasMemory, ToolDefinition,
        },
    };
    use aios_kernel::flock::is_sqlite_path;
    use aios_kernel::primitives::{DaemonKind, DaemonState};
    use serde_json::Value;
    use std::path::PathBuf;
    use std::sync::{Arc, atomic::AtomicBool};
    use uuid::Uuid;

    /// The turn-start reassert must restore terminal backpressure without touching
    /// fds whose non-blocking state belongs to someone else (pipes).
    #[cfg(unix)]
    #[test]
    fn clear_nonblocking_touches_tty_fds_only() {
        let mut master: libc::c_int = -1;
        let mut slave: libc::c_int = -1;
        // SAFETY: openpty initializes both fds on success.
        let rc = unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            eprintln!("skipping: no pty available");
            return;
        }
        // SAFETY: plain flag query/update and close on fds owned here.
        unsafe {
            let flags = libc::fcntl(slave, libc::F_GETFL);
            assert!(flags >= 0);
            assert_eq!(
                libc::fcntl(slave, libc::F_SETFL, flags | libc::O_NONBLOCK),
                0
            );
            super::clear_nonblocking_if_tty(slave);
            assert_eq!(
                libc::fcntl(slave, libc::F_GETFL) & libc::O_NONBLOCK,
                0,
                "a tty output fd must be restored to blocking mode"
            );

            let mut fds: [libc::c_int; 2] = [0; 2];
            assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
            let pipe_flags = libc::fcntl(fds[1], libc::F_GETFL);
            assert!(pipe_flags >= 0);
            assert_eq!(
                libc::fcntl(fds[1], libc::F_SETFL, pipe_flags | libc::O_NONBLOCK),
                0
            );
            super::clear_nonblocking_if_tty(fds[1]);
            assert_ne!(
                libc::fcntl(fds[1], libc::F_GETFL) & libc::O_NONBLOCK,
                0,
                "non-tty fds keep their flags"
            );
            libc::close(fds[0]);
            libc::close(fds[1]);
            libc::close(master);
            libc::close(slave);
        }
    }

    #[test]
    fn inline_image_filenames_lists_placeholders_in_order_deduped() {
        let prompt = "look [[image:paste-a.png]] and [[image:paste-b.png]] \
            plus [[image:paste-a.png]] again [[image:/abs/x.png]] [[image:]] [[image:broken";
        assert_eq!(
            inline_image_filenames(prompt),
            vec![
                "paste-a.png".to_string(),
                "paste-b.png".to_string(),
                "/abs/x.png".to_string(),
            ]
        );
        assert!(inline_image_filenames("no placeholders here").is_empty());
    }

    #[test]
    fn resolve_inline_image_remaps_bare_filename_to_assets_dir() {
        let dir = std::env::temp_dir().join(format!("ai-img-resolve-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let file_name = "paste-abc.png";
        let full = dir.join(file_name);
        std::fs::write(&full, b"x").unwrap();

        // A bare file name should map to the real path in the assets directory.
        let resolved = resolve_inline_image_path(file_name, &dir);
        assert_eq!(resolved, full.to_string_lossy());

        // A non-existent file name is kept as-is (no invented path).
        let missing = resolve_inline_image_path("paste-missing.png", &dir);
        assert_eq!(missing, "paste-missing.png");

        // An existing absolute path is kept as-is.
        let abs = resolve_inline_image_path(&full.to_string_lossy(), &dir);
        assert_eq!(abs, full.to_string_lossy());

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn any_model_name() -> String {
        crate::ai::model_names::all()
            .first()
            .map(|m| m.name.clone())
            .expect("model registry is empty")
    }

    #[test]
    fn extract_forced_skill_reference_strips_token_and_returns_name() {
        let mut q = "请帮我 @skills:code-review 看看这段代码".to_string();
        let names = extract_forced_skill_references(&mut q);
        assert_eq!(names, vec!["code-review"]);
        assert!(!q.contains("@skills:"));
        assert!(q.contains("请帮我"));
        assert!(q.contains("看看这段代码"));
    }

    #[test]
    fn extract_forced_skill_reference_supports_singular_and_keeps_case() {
        let mut q = "@skill:MySkill do it".to_string();
        let names = extract_forced_skill_references(&mut q);
        assert_eq!(names, vec!["MySkill"]);
        assert_eq!(q, "do it");
    }

    #[test]
    fn extract_forced_skill_reference_ignores_midword_and_bare() {
        // An `@` inside a word is not a boundary and must not count as a skill reference.
        let mut q = "email@skills:foo".to_string();
        assert!(extract_forced_skill_references(&mut q).is_empty());
        // A bare `@skills` (without `:name`) is not an explicit selection.
        let mut q2 = "@skills".to_string();
        assert!(extract_forced_skill_references(&mut q2).is_empty());
    }

    #[test]
    fn extract_forced_skill_references_accumulates_multiple_and_dedupes() {
        // Multiple references accumulate, preserving order and deduplicating.
        let mut q =
            "@skills:code-review @skills:docs-review @skills:Code-Review 帮我看看".to_string();
        let names = extract_forced_skill_references(&mut q);
        assert_eq!(names, vec!["code-review", "docs-review"]);
        assert_eq!(q, "帮我看看");
    }

    fn any_vl_model_name() -> String {
        crate::ai::model_names::all()
            .iter()
            .find(|m| m.is_vl)
            .map(|m| m.name.clone())
            .unwrap_or_else(any_model_name)
    }

    fn test_app() -> App {
        let client = reqwest::Client::builder().build().unwrap();
        App {
            cli: crate::ai::cli::ParsedCli::default(),
            config: AppConfig {
                api_key: String::new(),
                base_history_file: PathBuf::new(),
                history_file: PathBuf::new(),
                endpoint: String::new(),
                vl_default_model: any_vl_model_name(),
                history_max_chars: 12000,
                history_keep_last: 8,
                history_summary_max_chars: 4000,
                intent_model: None,
            },
            session_id: String::new(),
            session_history_file: PathBuf::new(),
            active_persona: crate::ai::persona::default_persona(),
            client,
            current_model: any_model_name(),
            current_agent: "build".to_string(),
            session_default_subagent_backend: Default::default(),
            session_default_subagent_worker_models: Default::default(),
            session_default_kernel_subagent_model: None,
            session_default_skills: Vec::new(),
            current_agent_manifest: None,
            pending_files: None,
            forced_skills: Vec::new(),
            forced_skill_source: None,
            scoped_preflight_required: Vec::new(),
            pending_skill_continuation: None,
            forced_question: None,
            attached_image_files: Vec::new(),
            shutdown: Arc::new(AtomicBool::new(false)),
            streaming: Arc::new(AtomicBool::new(false)),
            cancel_stream: Arc::new(AtomicBool::new(false)),
            ignore_next_prompt_interrupt: false,
            prompt_editor: None,
            agent_context: None,
            last_skill_bias: None,
            os: crate::ai::driver::new_local_kernel(),
            agent_reload_counter: None,
            observers: vec![Box::new(
                crate::ai::driver::thinking::ThinkingOrchestrator::new(),
            )],
            last_known_prompt_tokens: None,
            last_known_cached_prompt_tokens: None,
            goal_mode: None,
            proxy_mode: None,
            last_turn_had_tool_calls: false,
            last_turn_interrupted: false,
            prune_marks: Default::default(),
            turn_reasoning_items: Default::default(),
            turn_tool_errors: Default::default(),
            stale_patch_targets: Default::default(),
            tool_middlewares: Vec::new(),
            llm_middlewares: Vec::new(),
            hooks: Default::default(),
        }
    }

    fn test_message(role: &str, content: &str) -> Message {
        Message {
            role: role.to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn reply_reference_finalize_keeps_question_pure_and_draft_intact() {
        let mut app = test_app();
        let raw = "@reply:m42 @skills:review Explain the answer";
        let ctx = finalize_question(&mut app, raw.to_string(), 0).unwrap();
        assert_eq!(ctx.question.trim(), "Explain the answer");
        assert_eq!(ctx.input_draft.as_deref(), Some(raw));
        assert_eq!(
            ctx.reply_selectors,
            vec![history::reply_reference::ReplySelector::Message(42)]
        );
        assert!(ctx.attachments_text.is_empty());
        assert_eq!(app.forced_skills, vec!["review"]);
        assert!(app.pending_files.is_none());
    }

    #[test]
    fn at_image_reference_is_attached_and_removed_from_question() {
        let path = std::env::temp_dir().join(format!("ai-image-{}.png", Uuid::new_v4()));
        std::fs::write(&path, b"fake").unwrap();

        let mut app = test_app();
        let question = format!("Please inspect @{} now", path.display());
        let ctx = finalize_question(&mut app, question, 6).unwrap();

        assert!(!ctx.question.contains(path.to_string_lossy().as_ref()));
        assert_eq!(app.attached_image_files.len(), 1);
        let snapshot = PathBuf::from(&app.attached_image_files[0]);
        assert!(snapshot.is_file());
        assert_ne!(snapshot, path);
        assert_eq!(snapshot.file_name(), path.file_name());
        assert_eq!(std::fs::read(&snapshot).unwrap(), b"fake");

        std::fs::write(&path, b"changed").unwrap();
        assert_eq!(std::fs::read(&snapshot).unwrap(), b"fake");

        let _ = std::fs::remove_file(&path);
        if let Some(snapshot_dir) = snapshot.parent() {
            let attachments_dir = snapshot_dir.parent().map(|path| path.to_path_buf());
            let _ = std::fs::remove_dir_all(snapshot_dir);
            if let Some(attachments_dir) = attachments_dir {
                let _ = std::fs::remove_dir(attachments_dir);
            }
        }
    }

    #[test]
    fn at_agent_mention_is_not_treated_as_file_reference() {
        let mut question = "@explore check this module".to_string();
        let parsed = extract_at_file_references(&mut question);

        assert!(parsed.text_files.is_empty());
        assert!(parsed.image_files.is_empty());
        assert!(parsed.binary_files.is_empty());
        assert_eq!(question, "@explore check this module");
    }

    #[test]
    fn quoted_at_text_file_reference_is_inlined() {
        let path = std::env::temp_dir().join(format!("ai-note-{}.txt", Uuid::new_v4()));
        std::fs::write(&path, "hello from file").unwrap();

        let mut app = test_app();
        let question = format!("Summarize @\"{}\"", path.display());
        let ctx = finalize_question(&mut app, question, 6).unwrap();

        assert!(
            ctx.attachments_text
                .contains(&format!("[Attached text file: {}]", path.display()))
        );
        assert!(ctx.attachments_text.contains("hello from file"));
        assert!(!ctx.question.contains("hello from file"));
        assert!(!ctx.question.contains(path.to_string_lossy().as_ref()));
    }

    #[test]
    fn large_text_attachment_is_truncated_with_followup_hint() {
        let path = std::env::temp_dir().join(format!("ai-large-note-{}.rs", Uuid::new_v4()));
        let content = (1..=400)
            .map(|idx| format!("fn item_{idx}() {{}}"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, content).unwrap();

        let mut app = test_app();
        let question = format!("Summarize @\"{}\"", path.display());
        let ctx = finalize_question(&mut app, question, 6).unwrap();

        assert!(ctx.attachments_text.contains("Attachment preview only"));
        assert!(ctx.attachments_text.contains("read_file("));
        assert!(!ctx.question.contains(path.to_string_lossy().as_ref()));
    }

    #[test]
    fn pending_files_image_is_attached_for_dash_f_flow() {
        let path = std::env::temp_dir().join(format!("ai-pending-image-{}.png", Uuid::new_v4()));
        std::fs::write(&path, b"fake").unwrap();

        let mut app = test_app();
        app.pending_files = Some(path.to_string_lossy().to_string());
        let ctx = finalize_question(&mut app, "describe this".to_string(), 6).unwrap();

        assert_eq!(ctx.question, "describe this");
        // The pending image is snapshotted into the session assets (immutable
        // copy), mirroring the @reference flow, instead of holding the caller's
        // original temp path.
        assert_eq!(app.attached_image_files.len(), 1);
        let snapshot = PathBuf::from(&app.attached_image_files[0]);
        assert!(snapshot.is_file());
        assert_ne!(snapshot, path);
        assert_eq!(snapshot.file_name(), path.file_name());
        assert_eq!(std::fs::read(&snapshot).unwrap(), b"fake");

        let _ = std::fs::remove_file(&path);
        if let Some(snapshot_dir) = snapshot.parent() {
            let attachments_dir = snapshot_dir.parent().map(|path| path.to_path_buf());
            let _ = std::fs::remove_dir_all(snapshot_dir);
            if let Some(attachments_dir) = attachments_dir {
                let _ = std::fs::remove_dir(attachments_dir);
            }
        }
    }

    #[test]
    fn parse_local_command_supports_history_default_and_custom_count() {
        assert_eq!(
            parse_local_command("/history").unwrap(),
            Some(LocalCommand::ShowHistory(HistoryPreviewOptions {
                count: 6,
                role_filter: HistoryRoleFilter::All,
                full: false,
                grep: None,
            }))
        );
        assert_eq!(
            parse_local_command("/history 3").unwrap(),
            Some(LocalCommand::ShowHistory(HistoryPreviewOptions {
                count: 3,
                role_filter: HistoryRoleFilter::All,
                full: false,
                grep: None,
            }))
        );
        assert_eq!(
            parse_local_command("/history 999").unwrap(),
            Some(LocalCommand::ShowHistory(HistoryPreviewOptions {
                count: 999,
                role_filter: HistoryRoleFilter::All,
                full: false,
                grep: None,
            }))
        );
        assert_eq!(
            parse_local_command(":history user 4").unwrap(),
            Some(LocalCommand::ShowHistory(HistoryPreviewOptions {
                count: 4,
                role_filter: HistoryRoleFilter::User,
                full: false,
                grep: None,
            }))
        );
        assert_eq!(
            parse_local_command("/history grep panic").unwrap(),
            Some(LocalCommand::ShowHistory(HistoryPreviewOptions {
                count: HISTORY_PREVIEW_DEFAULT_COUNT,
                role_filter: HistoryRoleFilter::All,
                full: false,
                grep: Some("panic".to_string()),
            }))
        );
        assert_eq!(
            parse_local_command("/history export dump.txt").unwrap(),
            Some(LocalCommand::ExportHistory(
                HistoryPreviewOptions {
                    count: 6,
                    role_filter: HistoryRoleFilter::All,
                    full: false,
                    grep: None,
                },
                Some(PathBuf::from("dump.txt")),
            ))
        );
        assert_eq!(
            parse_local_command("/history last").unwrap(),
            Some(LocalCommand::RenderHistoryMessageAt(1))
        );
        assert_eq!(
            parse_local_command("/history last 3").unwrap(),
            Some(LocalCommand::RenderHistoryMessageAt(3))
        );
        assert!(parse_local_command("/history last 0").is_err());
        assert!(parse_local_command("/history last x").is_err());
        assert!(parse_local_command("/history last 2 3").is_err());
        assert_eq!(
            parse_local_command("/history u205").unwrap(),
            Some(LocalCommand::RenderHistoryUserReply(205))
        );
        assert_eq!(
            parse_local_command(":history U7").unwrap(),
            Some(LocalCommand::RenderHistoryUserReply(7))
        );
        assert!(parse_local_command("/history u0").is_err());
        assert!(parse_local_command("/history u2 full").is_err());
        assert_eq!(
            parse_local_command("/history copy").unwrap(),
            Some(LocalCommand::CopyHistory(HistoryPreviewOptions {
                count: 6,
                role_filter: HistoryRoleFilter::All,
                full: false,
                grep: None,
            }))
        );
        assert_eq!(
            parse_local_command("/history rewind u3").unwrap(),
            Some(LocalCommand::RewindHistory(
                HistoryRewindTarget::UserOrdinal(3)
            ))
        );
        assert_eq!(
            parse_local_command("/history rewind last").unwrap(),
            Some(LocalCommand::RewindHistory(HistoryRewindTarget::LatestUser))
        );
        assert_eq!(
            parse_local_command("/history rewind grep wrong turn").unwrap(),
            Some(LocalCommand::RewindHistory(HistoryRewindTarget::Grep(
                "wrong turn".to_string()
            )))
        );
        assert!(parse_local_command("/history undo u3").is_err());
        assert_eq!(parse_local_command("hello").unwrap(), None);
    }

    #[test]
    fn parse_history_other_session_targets_another_session_without_switching() {
        assert_eq!(
            parse_local_command("/history abc123").unwrap(),
            Some(LocalCommand::ShowOtherSessionHistory {
                session_id: "abc123".to_string(),
                options: HistoryPreviewOptions {
                    count: 6,
                    role_filter: HistoryRoleFilter::All,
                    full: false,
                    grep: None,
                },
            })
        );
        // Cross-session `last [N]` matches `/history last [N]`: it replays one
        // assistant conclusion with markdown rendering.
        assert_eq!(
            parse_local_command("/history abc123 last 5").unwrap(),
            Some(LocalCommand::RenderOtherSessionMessageAt {
                session_id: "abc123".to_string(),
                nth_back: 5,
            })
        );
        assert_eq!(
            parse_local_command("/history abc123 last").unwrap(),
            Some(LocalCommand::RenderOtherSessionMessageAt {
                session_id: "abc123".to_string(),
                nth_back: 1,
            })
        );
        assert!(parse_local_command("/history abc123 last 0").is_err());
        assert!(parse_local_command("/history abc123 last x").is_err());
        assert!(parse_local_command("/history abc123 last 2 3").is_err());
        assert_eq!(
            parse_local_command("/history abc123 5").unwrap(),
            Some(LocalCommand::ShowOtherSessionHistory {
                session_id: "abc123".to_string(),
                options: HistoryPreviewOptions {
                    count: 5,
                    role_filter: HistoryRoleFilter::All,
                    full: false,
                    grep: None,
                },
            })
        );
        assert_eq!(
            parse_local_command("/history abc123 replay").unwrap(),
            Some(LocalCommand::ReplayOtherSessionHistory {
                session_id: "abc123".to_string(),
            })
        );
        assert!(matches!(
            parse_local_command("/history @u205").unwrap(),
            Some(LocalCommand::ShowOtherSessionHistory { session_id, .. }) if session_id == "u205"
        ));
        assert_eq!(
            parse_local_command("/history @u205 last 2").unwrap(),
            Some(LocalCommand::RenderOtherSessionMessageAt {
                session_id: "u205".to_string(),
                nth_back: 2,
            })
        );
        assert_eq!(
            parse_local_command("/history @u205 replay").unwrap(),
            Some(LocalCommand::ReplayOtherSessionHistory {
                session_id: "u205".to_string(),
            })
        );
        assert!(parse_local_command("/history @").is_err());
        assert!(parse_local_command("/history abc123 rewind u3").is_err());
        // Bare numbers and reserved words keep their current-session meaning.
        assert!(matches!(
            parse_local_command("/history 10").unwrap(),
            Some(LocalCommand::ShowHistory(_))
        ));
        assert_eq!(
            parse_local_command("/history last 3").unwrap(),
            Some(LocalCommand::RenderHistoryMessageAt(3))
        );
    }

    #[test]
    fn parse_history_preview_options_supports_full_and_role_filters() {
        assert_eq!(
            parse_history_preview_options(&["full"]).unwrap(),
            (
                HistoryPreviewOptions {
                    count: HISTORY_PREVIEW_FULL_COUNT,
                    role_filter: HistoryRoleFilter::All,
                    full: true,
                    grep: None,
                },
                HistoryAction::Show,
            )
        );
        assert_eq!(
            parse_history_preview_options(&["assistant", "8"]).unwrap(),
            (
                HistoryPreviewOptions {
                    count: 8,
                    role_filter: HistoryRoleFilter::Assistant,
                    full: false,
                    grep: None,
                },
                HistoryAction::Show,
            )
        );
    }

    #[test]
    fn parse_history_preview_options_caps_counts_at_the_maximum() {
        // A role-filtered query returns every match up to the cap.
        assert_eq!(
            parse_history_preview_options(&["user"]).unwrap().0.count,
            HISTORY_PREVIEW_MAX_COUNT
        );
        assert_eq!(
            parse_history_preview_options(&["assistant"])
                .unwrap()
                .0
                .count,
            HISTORY_PREVIEW_MAX_COUNT
        );
        // `full` keeps its own small count, even combined with a role filter.
        assert_eq!(
            parse_history_preview_options(&["full"]).unwrap().0.count,
            HISTORY_PREVIEW_FULL_COUNT
        );
        assert_eq!(
            parse_history_preview_options(&["user", "full"])
                .unwrap()
                .0
                .count,
            HISTORY_PREVIEW_FULL_COUNT
        );
        // A keyword search is not a role filter: it keeps the quick peek.
        assert_eq!(
            parse_history_preview_options(&["grep", "boom"])
                .unwrap()
                .0
                .count,
            HISTORY_PREVIEW_DEFAULT_COUNT
        );
        // An explicit count wins over the cap default and is clamped to it.
        assert_eq!(
            parse_history_preview_options(&["user", "50"])
                .unwrap()
                .0
                .count,
            50
        );
        assert_eq!(
            parse_history_preview_options(&["999999"]).unwrap().0.count,
            HISTORY_PREVIEW_MAX_COUNT
        );
        // A bare preview stays a quick peek.
        assert_eq!(
            parse_history_preview_options(&[]).unwrap().0.count,
            HISTORY_PREVIEW_DEFAULT_COUNT
        );
    }

    #[test]
    fn summarize_history_content_flattens_and_truncates() {
        let content = Value::String("hello\nfrom\tterminal history".to_string());
        let summarized = summarize_history_content(&content, 12, None);
        assert_eq!(summarized, "hello from t...");
        assert_eq!(truncate_for_terminal("short", 10), "short");
    }

    #[test]
    fn searchable_history_content_redacts_inline_image_payloads() {
        let payload = "U2VjcmV0IGltYWdlIHBheWxvYWQ=".repeat(100);
        let content = serde_json::json!([
            {"type": "text", "text": "look at this"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{payload}")}},
        ]);
        let text = searchable_history_content(&content);
        assert!(!text.contains(&payload));
        assert!(text.contains("data:image/png;base64,<image data redacted>"));
        assert!(text.contains("look at this"));
    }

    #[test]
    fn highlight_history_keyword_marks_matches_with_ansi() {
        let highlighted = highlight_history_keyword("panic in fetch_chat_messages", Some("panic"));
        assert!(highlighted.contains(&format!(
            "{BOLD}{}panic{RESET}",
            theme::current().accent_marked
        )));
    }

    #[test]
    fn highlight_history_keyword_marks_all_matches() {
        let highlighted = highlight_history_keyword("panic then Panic again", Some("panic"));
        assert_eq!(
            highlighted.matches(theme::current().accent_marked).count(),
            2
        );
    }

    #[test]
    fn render_history_preview_reads_recent_session_messages() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-preview-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let messages = vec![
            Message {
                role: "user".to_string(),
                content: Value::String("first question".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".to_string(),
                content: Value::String("first answer".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".to_string(),
                content: Value::String("second question".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let rendered = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 2,
                role_filter: HistoryRoleFilter::All,
                full: false,
                grep: None,
            },
        )
        .unwrap();
        assert!(rendered.contains("[history] Showing 2 recent message(s):"));
        assert!(rendered.contains("[assistant] first answer"));
        assert!(rendered.contains("[user] second question"));
        assert!(!rendered.contains("first question"));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn history_role_filter_returns_every_match_not_only_the_default_peek() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-role-filter-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let messages = (0..12)
            .map(|idx| Message {
                role: "user".to_string(),
                content: Value::String(format!("question {idx}")),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            })
            .collect::<Vec<_>>();
        append_history_messages(&history_path, &messages).unwrap();

        // A filtered query returns every match, not just the short peek.
        let filtered = parse_history_preview_options(&["user"]).unwrap().0;
        let rendered = render_history_preview(&app, filtered).unwrap();
        assert!(rendered.contains("[history] Showing 12 recent user message(s):"));
        assert!(rendered.contains("[user] question 0"));
        assert!(rendered.contains("[user] question 11"));

        // A bare preview stays the short peek.
        let bare = parse_history_preview_options(&[]).unwrap().0;
        let bare_rendered = render_history_preview(&app, bare).unwrap();
        assert!(bare_rendered.contains("[history] Showing 6 recent message(s):"));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn render_history_preview_shows_source_model_for_assistant_messages() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-model-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        append_history_messages_for_model(
            &history_path,
            &[
                test_message("user", "question"),
                test_message("assistant", "answer one"),
            ],
            "glm-5.2-opencode",
        )
        .unwrap();
        append_history_messages_for_model(
            &history_path,
            &[test_message("assistant", "answer two")],
            "gpt-5.5",
        )
        .unwrap();

        let rendered = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 10,
                role_filter: HistoryRoleFilter::All,
                full: false,
                grep: None,
            },
        )
        .unwrap();
        // Assistant content is attributed to the model that produced it; user
        // rows carry the then-active model too, which must not be shown. Assistant
        // rows carry a `(m{id})` reply-reference marker between content and model.
        let row_for = |needle: &str| {
            rendered
                .lines()
                .find(|line| line.contains(needle))
                .unwrap_or_else(|| panic!("no history row containing {needle}:\n{rendered}"))
        };
        let answer_one = row_for("[assistant] answer one");
        let answer_two = row_for("[assistant] answer two");
        assert!(
            answer_one.contains("(model: glm-5.2-opencode)"),
            "{answer_one}"
        );
        assert!(answer_two.contains("(model: gpt-5.5)"), "{answer_two}");
        assert!(
            !rendered
                .lines()
                .any(|line| line.contains("[user]") && line.contains("(model:")),
            "{rendered}"
        );

        // The role filter keeps attribution.
        let assistant_only = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 10,
                role_filter: HistoryRoleFilter::Assistant,
                full: false,
                grep: None,
            },
        )
        .unwrap();
        assert!(assistant_only.contains("(model: gpt-5.5)"));
        assert!(assistant_only.contains("(model: glm-5.2-opencode)"));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn render_history_preview_filters_user_messages() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-filter-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let messages = vec![
            Message {
                role: "user".to_string(),
                content: Value::String("first user".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".to_string(),
                content: Value::String("assistant reply".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".to_string(),
                content: Value::String("second user".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let rendered = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 5,
                role_filter: HistoryRoleFilter::User,
                full: false,
                grep: None,
            },
        )
        .unwrap();
        assert!(rendered.contains("recent user message(s)"));
        assert!(rendered.contains("[user] first user"));
        assert!(rendered.contains("(u1)"));
        assert!(rendered.contains("[user] second user"));
        assert!(rendered.contains("(u2)"));
        assert!(!rendered.contains("assistant reply"));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn render_history_preview_full_preserves_complete_user_message() {
        let history_path = std::env::temp_dir().join(format!(
            "ai-history-full-user-message-{}.sqlite",
            Uuid::new_v4()
        ));
        let mut app = test_app();
        app.session_history_file = history_path.clone();
        let content = format!("first line\n{}\nEND_OF_USER_INPUT", "x".repeat(400));
        append_history_messages(&history_path, &[test_message("user", &content)]).unwrap();

        let preview = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 6,
                role_filter: HistoryRoleFilter::User,
                full: false,
                grep: None,
            },
        )
        .unwrap();
        assert!(!preview.contains("END_OF_USER_INPUT"));
        assert!(preview.contains("..."));

        let full = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 20,
                role_filter: HistoryRoleFilter::User,
                full: true,
                grep: None,
            },
        )
        .unwrap();
        assert!(full.contains(&content));
        assert!(full.contains("END_OF_USER_INPUT (u1)"));
        assert!(!full.contains("..."));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn render_history_preview_expands_archived_user_messages() {
        let root =
            std::env::temp_dir().join(format!("ai-history-archived-preview-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let history_path = root.join("history.sqlite");
        let archive_path = root.join("overflow-history.md");
        std::fs::write(
            &archive_path,
            "# Overflow History Archive\n\n---\n\n## User\n\nfirst archived user input\n\n## Assistant\n\narchived answer\n\n## User\n\nsecond archived user input\n",
        )
        .unwrap();

        let mut app = test_app();
        app.session_history_file = history_path.clone();
        let archive_note = format!(
            "长期记忆归档：更早的原始对话已移出上下文窗口。\n归档文件: {}",
            archive_path.display()
        );
        append_history_messages(
            &history_path,
            &[
                test_message("internal_note", &archive_note),
                // Legacy sessions may persist the same archive back-pointer twice; the
                // full history can only be expanded once.
                test_message("internal_note", &archive_note),
                test_message("user", "current inline user input"),
            ],
        )
        .unwrap();

        let rendered = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 6,
                role_filter: HistoryRoleFilter::User,
                full: false,
                grep: None,
            },
        )
        .unwrap();

        assert!(rendered.contains("Showing 3 recent user message(s)"));
        assert!(rendered.contains(
            "first archived user input (archive-only; unavailable for reply references)"
        ));
        assert!(rendered.contains(
            "second archived user input (archive-only; unavailable for reply references)"
        ));
        assert!(rendered.contains("current inline user input (u1)"));
        assert_eq!(rendered.matches("first archived user input").count(), 1);

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn render_history_replay_returns_last_assistant_conclusion() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-replay-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        // First round: a tool-call step (with tool_calls, empty content) + the final conclusion.
        let tool_step = Message {
            role: "assistant".to_string(),
            content: Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: "call_1".to_string(),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "read_file".to_string(),
                    arguments: "{}".to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: Some("thinking about the file".to_string()),
        };
        let messages = vec![
            test_message("user", "please check the file"),
            tool_step,
            test_message("tool", "file contents here"),
            test_message("assistant", "the final answer is 42"),
            test_message("user", "follow up question"),
            test_message("assistant", "and the follow-up answer"),
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let replayed = render_history_replay(&app).unwrap();
        assert_eq!(replayed, "and the follow-up answer");

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn last_assistant_conclusion_text_preserves_full_markdown_body() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-last-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let markdown = "# Title\n\n- first\n- second\n\n```rust\nfn main() {}\n```".to_string();
        append_history_messages(
            &history_path,
            &[
                test_message("user", "show me the last answer"),
                test_message("assistant", &markdown),
            ],
        )
        .unwrap();

        let replayed = last_assistant_conclusion_text(&app).unwrap();
        assert_eq!(replayed.as_deref(), Some(markdown.as_str()));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn assistant_conclusion_text_at_counts_back_past_tool_steps() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-nth-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let tool_step = Message {
            role: "assistant".to_string(),
            content: Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: "call_1".to_string(),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "read_file".to_string(),
                    arguments: "{}".to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: Some("thinking".to_string()),
        };
        append_history_messages(
            &history_path,
            &[
                test_message("user", "first question"),
                test_message("assistant", "first answer"),
                test_message("user", "second question"),
                tool_step,
                test_message("tool", "file contents"),
                test_message("assistant", "second answer"),
                test_message("user", "third question"),
                test_message("assistant", "third answer"),
            ],
        )
        .unwrap();

        assert_eq!(
            assistant_conclusion_text_at(&app, 1)
                .unwrap()
                .as_ref()
                .map(|(text, _)| text.as_str()),
            Some("third answer")
        );
        assert_eq!(
            assistant_conclusion_text_at(&app, 2)
                .unwrap()
                .as_ref()
                .map(|(text, _)| text.as_str()),
            Some("second answer")
        );
        assert_eq!(
            assistant_conclusion_text_at(&app, 3)
                .unwrap()
                .as_ref()
                .map(|(text, _)| text.as_str()),
            Some("first answer")
        );
        assert_eq!(assistant_conclusion_text_at(&app, 4).unwrap(), None);

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn reply_reference_history_ordinals_match_canonical_after_archive_expansion() {
        let root = std::env::temp_dir().join(format!("reply-reference-history-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("history.sqlite");
        let archive = root.join("overflow-history.md");
        std::fs::write(
            &archive,
            "## User\n\narchived question\n\n## Assistant\n\narchived reply\n",
        )
        .unwrap();
        append_history_messages(
            &path,
            &[
                test_message(
                    "internal_note",
                    &format!(
                        "[archive-pointer-v2]\narchive_file_path: {}",
                        archive.display()
                    ),
                ),
                test_message("user", "canonical question"),
                test_message("assistant", "canonical reply"),
            ],
        )
        .unwrap();
        let frozen = history::reply_reference::freeze(
            &path,
            "s",
            &[history::reply_reference::ReplySelector::User(1)],
        )
        .unwrap();
        let id = frozen[0]["source_message_id"].as_i64().unwrap();
        assert_eq!(
            history_user_reply_at_path(&path, 1).unwrap(),
            HistoryUserReplyLookup::Found("canonical reply".into(), None)
        );
        assert_eq!(
            history::reply_reference::conclusion_at(&path, Some(1), 1).unwrap(),
            Some(id)
        );
        let rendered = super::render_history_preview_for_path(
            None,
            &path,
            HistoryPreviewOptions {
                count: 20,
                role_filter: HistoryRoleFilter::All,
                full: true,
                grep: None,
            },
        )
        .unwrap();
        assert!(rendered.contains("canonical question (u1)"));
        assert!(rendered.contains(&format!("canonical reply (m{id})")));
        for row in rendered
            .lines()
            .filter(|row| row.contains("archived question") || row.contains("archived reply"))
        {
            assert!(row.contains("archive-only; unavailable for reply references"));
            assert!(!row.contains("(m"));
            assert!(!row.contains("(u"));
        }
        assert_eq!(
            history_user_reply_at_path(&path, 2).unwrap(),
            HistoryUserReplyLookup::UserNotFound
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn history_user_reply_selects_final_conclusion_before_next_user() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-user-reply-{}.sqlite", Uuid::new_v4()));
        let tool_step = Message {
            role: "assistant".to_string(),
            content: Value::String("tool preface".to_string()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: "call_1".to_string(),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "read_file".to_string(),
                    arguments: "{}".to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_messages_for_model(
            &history_path,
            &[
                test_message("user", "first question"),
                test_message("assistant", "first answer"),
                test_message("user", "middle question"),
                tool_step,
                test_message("tool", "tool result"),
                test_message("assistant", "draft answer"),
                test_message("assistant", "final middle answer"),
                test_message("user", "later question"),
                test_message("assistant", "later answer"),
                test_message("user", "unanswered question"),
            ],
            "reply-model",
        )
        .unwrap();

        assert_eq!(
            history_user_reply_at_path(&history_path, 2).unwrap(),
            HistoryUserReplyLookup::Found(
                "final middle answer".to_string(),
                Some("reply-model".to_string())
            )
        );
        assert_eq!(
            history_user_reply_at_path(&history_path, 4).unwrap(),
            HistoryUserReplyLookup::ReplyNotFound
        );
        assert_eq!(
            history_user_reply_at_path(&history_path, 5).unwrap(),
            HistoryUserReplyLookup::UserNotFound
        );

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn history_user_ordinals_ignore_runtime_synthetic_messages() {
        let history_path = std::env::temp_dir().join(format!(
            "ai-history-real-user-ordinals-{}.sqlite",
            Uuid::new_v4()
        ));
        let synthetic =
            history::runtime_synthetic_user_message(serde_json::json!("runtime image follow-up"));
        append_history_messages(
            &history_path,
            &[
                test_message("user", "first question"),
                synthetic,
                test_message("assistant", "first answer after follow-up"),
                test_message("user", "second question"),
                test_message("assistant", "second answer"),
            ],
        )
        .unwrap();

        assert_eq!(
            history_user_reply_at_path(&history_path, 1).unwrap(),
            HistoryUserReplyLookup::Found("first answer after follow-up".to_string(), None)
        );
        assert_eq!(
            history_user_reply_at_path(&history_path, 2).unwrap(),
            HistoryUserReplyLookup::Found("second answer".to_string(), None)
        );

        let users = collect_history_messages_for_path(
            &history_path,
            HistoryPreviewOptions {
                count: 20,
                full: false,
                role_filter: HistoryRoleFilter::User,
                grep: None,
            },
        )
        .unwrap();
        assert_eq!(users.len(), 2);
        assert_eq!(users[0].user_ordinal, Some(1));
        assert_eq!(users[1].user_ordinal, Some(2));

        let mut app = test_app();
        app.session_history_file = history_path.clone();
        let rewind = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(2))
            .expect("second real user should resolve");
        assert_eq!(rewind.user_ordinal, 2);
        assert_eq!(rewind.keep_messages, 3);
        assert_eq!(rewind.removed_messages, 2);

        // A synthetic host is neither a grep anchor nor a second user ordinal.
        assert!(
            plan_history_rewind(
                &app,
                HistoryRewindTarget::Grep("runtime image follow-up".into())
            )
            .is_err()
        );
        let rewind = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(1))
            .expect("the real command remains the first rewind anchor");
        assert_eq!(rewind.keep_messages, 0);
        assert_eq!(rewind.removed_messages, 5);
        apply_history_rewind(&mut app, rewind).unwrap();
        assert!(
            history::build_message_arr(usize::MAX, &history_path)
                .unwrap()
                .is_empty()
        );

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn render_history_replay_skips_tool_call_steps_and_picks_prior_conclusion() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-replay-prior-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        // The last round ends at a tool-call step (no conclusion yet); replay should fall back to the previous round's conclusion.
        let tool_step = Message {
            role: "assistant".to_string(),
            content: Value::String(String::new()),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: "call_1".to_string(),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "read_file".to_string(),
                    arguments: "{}".to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        };
        let messages = vec![
            test_message("user", "first question"),
            test_message("assistant", "first conclusion"),
            test_message("user", "second question"),
            tool_step,
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let replayed = render_history_replay(&app).unwrap();
        assert_eq!(replayed, "first conclusion");

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn history_rewind_removes_target_user_and_following_messages() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-rewind-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let messages = vec![
            test_message("user", "first user"),
            test_message("assistant", "first answer"),
            test_message("user", "bad middle user"),
            test_message("assistant", "bad answer"),
            test_message("user", "later user"),
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let before_context = history::build_context_history(
            usize::MAX,
            history_path.as_path(),
            0,
            8,
            4000,
            None,
            None,
        )
        .unwrap();
        assert!(
            before_context
                .iter()
                .any(|message| searchable_history_content(&message.content) == "bad middle user")
        );

        let plan = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(2)).unwrap();
        assert_eq!(plan.user_ordinal, 2);
        assert_eq!(plan.removed_messages, 3);
        apply_history_rewind(&mut app, plan).unwrap();

        let remaining = history::build_message_arr(usize::MAX, history_path.as_path()).unwrap();
        assert_eq!(remaining.len(), 2);
        assert_eq!(
            searchable_history_content(&remaining[0].content),
            "first user"
        );
        assert_eq!(
            searchable_history_content(&remaining[1].content),
            "first answer"
        );
        let after_context = history::build_context_history(
            usize::MAX,
            history_path.as_path(),
            0,
            8,
            4000,
            None,
            None,
        )
        .unwrap();
        assert_eq!(after_context.len(), 2);
        assert!(!after_context.iter().any(|message| {
            let content = searchable_history_content(&message.content);
            content.contains("bad middle") || content.contains("later user")
        }));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn history_rewind_removes_all_following_messages_across_roles() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-rewind-roles-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let messages = vec![
            test_message("user", "keep user"),
            test_message("assistant", "keep assistant"),
            test_message("user", "rewind me"),
            test_message("assistant", "assistant residue"),
            test_message("tool", "tool residue"),
            test_message("system", "system residue"),
            test_message("assistant", "final residue"),
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let plan = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(2)).unwrap();
        assert_eq!(plan.removed_messages, 5);
        apply_history_rewind(&mut app, plan).unwrap();

        let remaining = history::build_message_arr(usize::MAX, history_path.as_path()).unwrap();
        assert_eq!(
            remaining
                .iter()
                .map(|message| (
                    message.role.as_str(),
                    searchable_history_content(&message.content)
                ))
                .collect::<Vec<_>>(),
            vec![
                ("user", "keep user".to_string()),
                ("assistant", "keep assistant".to_string()),
            ]
        );

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn history_rewind_cancels_reflection_daemons_and_clears_runtime_state() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let history_path = std::env::temp_dir().join(format!(
            "ai-history-rewind-runtime-{}.sqlite",
            Uuid::new_v4()
        ));
        let mut app = test_app();
        app.session_history_file = history_path.clone();
        app.session_id = "sess-rewind".to_string();
        app.forced_skills = vec!["demo-skill".to_string()];
        app.forced_question = Some(crate::ai::types::ForcedQuestion::user("follow this branch"));
        app.attached_image_files = vec!["/tmp/demo.png".to_string()];
        app.last_skill_bias = Some(SkillBiasMemory {
            skill_name: "demo-skill".to_string(),
            question: "follow this branch".to_string(),
        });
        app.agent_context = Some(AgentContext {
            tools: vec![ToolDefinition {
                tool_type: "function".to_string(),
                function: FunctionDefinition {
                    name: "read_file".to_string(),
                    description: String::new(),
                    parameters: serde_json::json!({}),
                },
            }],
            ..AgentContext::default()
        });
        crate::ai::tools::enable_tools::set_explicit_enabled_tool_names(vec![
            "mcp_example_doc_create_from_markdown".to_string(),
        ]);

        append_history_messages(
            &history_path,
            &[
                test_message("user", "keep user"),
                test_message("assistant", "keep assistant"),
                test_message("user", "rewind user"),
                test_message("assistant", "assistant residue"),
            ],
        )
        .unwrap();

        let daemon_handle = {
            let mut os = app.os.lock().unwrap();
            let current_pid = os.current_process_id();
            let (handle, _token) = os.daemon_register(
                "self_reflection:sess-rewind".to_string(),
                DaemonKind::Reflection,
                current_pid,
            );
            handle
        };

        let plan = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(2)).unwrap();
        apply_history_rewind(&mut app, plan).unwrap();

        let daemon_state = {
            let os = app.os.lock().unwrap();
            os.daemon_status(daemon_handle)
                .map(|entry| entry.state)
                .expect("daemon should still be registered")
        };
        assert_eq!(daemon_state, DaemonState::Cancelled);
        assert!(app.forced_skills.is_empty());
        assert!(app.forced_question.is_none());
        assert!(app.attached_image_files.is_empty());
        assert!(app.last_skill_bias.is_none());
        assert!(
            app.agent_context
                .as_ref()
                .is_some_and(|ctx| ctx.tools.is_empty())
        );

        let remaining = history::build_message_arr(usize::MAX, history_path.as_path()).unwrap();
        assert_eq!(remaining.len(), 2);
        assert_eq!(
            remaining
                .iter()
                .map(|message| searchable_history_content(&message.content))
                .collect::<Vec<_>>(),
            vec!["keep user".to_string(), "keep assistant".to_string()]
        );

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn history_rewind_sqlite_plan_and_apply_match_full_load_reference() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let dir = std::env::temp_dir().join(format!("ai-rewind-parity-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let call = |id: &str, name: &str, path: &str| crate::ai::types::ToolCall {
            id: id.into(),
            tool_type: "function".into(),
            function: crate::ai::types::FunctionCall {
                name: name.into(),
                arguments: serde_json::json!({"path": path, "patch": "@@\n-old\n+new"}).to_string(),
            },
        };
        let calls = |role, tool_call| Message {
            tool_calls: Some(vec![tool_call]),
            ..test_message(role, "unused body")
        };
        let result = |id: &str, body| Message {
            tool_call_id: Some(id.into()),
            ..test_message("tool", body)
        };
        let failed =
            "Error: apply_patch failed: ambiguous patch: hunk context matches 2 locations.";
        let mut first = test_message(
            "user",
            &format!(
                "[runtime-synthetic-user] Case \"quoted\" \\path\n中文 É {}",
                "x".repeat(130)
            ),
        );
        first.tool_calls = Some(vec![call("user-call", "apply_patch", "/tmp/rewind-c.rs")]);
        let mut reminder = test_message("user", "second shared needle");
        history::attach_request_reminder(&mut reminder, "runtime reminder");
        let multimodal = Message {
            content: serde_json::json!([
                {"type": "text", "text": "parts \"quote\" \\slash\nshared needle"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,hiddenPayload"}}
            ]),
            ..test_message("user", "")
        };
        let mut messages = vec![
            test_message("system", "seed"),
            first,
            calls(
                "assistant",
                call("patch-a", "apply_patch", "/tmp/rewind-a.rs"),
            ),
            result("patch-a", failed),
            result("user-call", failed),
            history::runtime_synthetic_user_message(serde_json::json!(
                "synthetic-only shared needle"
            )),
            reminder,
            calls("assistant", call("read-a", "read_file", "/tmp/rewind-a.rs")),
            result("read-a", "Error: unreadable"),
            multimodal,
            calls("system", call("patch-b", "apply_patch", "/tmp/rewind-b.rs")),
            Message {
                content: serde_json::json!(["not a string result"]),
                ..result("patch-b", "")
            },
            test_message("user", "fourth"),
            result("patch-b", failed),
            result("patch-a", "Successfully patched /tmp/rewind-a.rs"),
            calls(
                "assistant",
                call("write-c", "write_file", "/tmp/rewind-c.rs"),
            ),
            result("write-c", "Successfully wrote to /tmp/rewind-c.rs"),
        ];
        // Pin the multi-match error's count and its first-eight preview limit.
        messages.extend((0..9).map(|_| test_message("user", "many matches")));
        messages.push(history::runtime_synthetic_user_message(serde_json::json!(
            "tail"
        )));

        fn state(path: &std::path::Path) -> Vec<Vec<Vec<rusqlite::types::Value>>> {
            let conn = rusqlite::Connection::open(path).unwrap();
            [
                "SELECT id,role,content,tool_calls,tool_call_id,reasoning_content,source_model FROM messages ORDER BY id",
                "SELECT * FROM context_messages ORDER BY position",
                "SELECT * FROM context_snapshot ORDER BY singleton",
                "SELECT snapshot_id,source_message_id,projection_fingerprint,payload FROM context_snapshot_history ORDER BY snapshot_id",
                "SELECT tool_call_id,execution_signature,succeeded FROM tool_execution_outcomes ORDER BY tool_call_id",
                "SELECT id,assistant_text,reasoning_text,source_model FROM interrupted_stream_diagnostics ORDER BY id",
                "SELECT * FROM skill_activation_events ORDER BY id",
                "SELECT key,value FROM meta WHERE key != 'last_activity_unix_ms' ORDER BY key",
            ]
            .into_iter()
            .map(|sql| {
                let mut stmt = conn.prepare(sql).unwrap();
                let columns = stmt.column_count();
                stmt.query_map([], |row| (0..columns).map(|i| row.get(i)).collect())
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap()
            })
            .collect()
        }

        let targets: &[&[&str]] = &[
            &["u1"],
            &["u2"],
            &["U3"],
            &["4"],
            &["last"],
            &["latest"],
            &["grep", "CASE"],
            &["grep", "\"quoted\""],
            &["grep", "\\path"],
            &["grep", "\n中文"],
            &["grep", "É"],
            &["grep", "é"],
            &["grep", "\\\"quote\\\""],
            &["grep", "\\\\slash\\n"],
            &["grep", "shared", "needle"],
            &["grep", "many", "matches"],
            &["grep", "hiddenPayload"],
            &["grep", "synthetic-only"],
            &["u99"],
        ];
        for extension in ["sqlite", "sqlite.timeout-preserved", "blob"] {
            for covered in [true, false] {
                for args in targets {
                    let path = dir.join(format!("actual.{extension}"));
                    let reference_path = dir.join(format!("reference.{extension}"));
                    for fixture in [&path, &reference_path] {
                        history::replace_history_messages(fixture, &messages).unwrap();
                        if is_sqlite_path(fixture) {
                            let conn = rusqlite::Connection::open(fixture).unwrap();
                            // Gaps prove that keep points count rows rather than subtract IDs.
                            conn.execute_batch(
                                "UPDATE messages SET id = -id; UPDATE messages SET id = -id * 2;",
                            )
                            .unwrap();
                            conn.execute_batch(
                                "DELETE FROM meta WHERE key = 'stale_patch_targets_v1';
                                 INSERT OR REPLACE INTO meta(key,value) VALUES
                                 ('prompt_residency_v1','{}'),('llm_prune_marks_v1','{}');
                                 INSERT OR REPLACE INTO context_messages(position,role,content)
                                 VALUES (0,'internal_note','\"summary\"');",
                            )
                            .unwrap();
                            let watermark: i64 = conn
                                .query_row(
                                    if covered {
                                        "SELECT MIN(id) FROM messages"
                                    } else {
                                        "SELECT MAX(id) FROM messages"
                                    },
                                    [],
                                    |row| row.get(0),
                                )
                                .unwrap();
                            conn.execute(
                                "INSERT OR REPLACE INTO context_snapshot(singleton,source_message_id,source_generation,projection_fingerprint)
                                 VALUES (1,?1,COALESCE((SELECT CAST(value AS INTEGER) FROM meta WHERE key='history_generation'),0),'parity')",
                                [watermark]
                            ).unwrap();
                        }
                    }
                    let mut app = test_app();
                    // Also exercise active_history_path's config fallback.
                    app.config.history_file = path.clone();
                    app.session_history_file = if covered {
                        path.clone()
                    } else {
                        PathBuf::new()
                    };
                    let target = super::parse_history_rewind_target(args).unwrap();
                    let full = history::build_message_arr(usize::MAX, &path).unwrap();
                    let reference =
                        super::resolve_rewind_target(&full, target.clone()).and_then(|ordinal| {
                            let (keep, preview) =
                                super::find_user_message_by_ordinal(&full, ordinal)
                                    .ok_or_else(|| format!("user input u{ordinal} not found"))?;
                            Ok((ordinal, keep, preview))
                        });
                    let before = if is_sqlite_path(&path) {
                        if extension == "sqlite" && covered && args.first() == Some(&"u1") {
                            // Exercise the one-time index migration from the previous schema.
                            rusqlite::Connection::open(&path).unwrap().execute_batch(
                                "DROP INDEX idx_messages_rewind_users; PRAGMA user_version = 2;"
                            ).unwrap();
                        }
                        Some(state(&path))
                    } else {
                        None
                    };
                    let plan = plan_history_rewind(&app, target);
                    if let Some(before) = before {
                        assert_eq!(state(&path), before, "planning mutated history: {args:?}");
                        let conn = rusqlite::Connection::open(&path).unwrap();
                        let query_plan: String = conn.query_row(
                            "EXPLAIN QUERY PLAN SELECT id,content,reasoning_content FROM messages
                             WHERE role = 'user' ORDER BY id ASC", [], |row| row.get(3)
                        ).unwrap();
                        assert!(
                            query_plan.contains("idx_messages_rewind_users"),
                            "{query_plan}"
                        );
                    }
                    match (plan, reference) {
                        (Err(actual), Err(expected)) => {
                            assert_eq!(actual.to_string(), expected.to_string(), "{args:?}")
                        }
                        (Ok(plan), Ok((ordinal, keep, preview))) => {
                            assert_eq!(
                                plan.legacy_keep_messages.as_deref(),
                                (!is_sqlite_path(&path)).then_some(&full[..keep])
                            );
                            assert_eq!(
                                (
                                    plan.user_ordinal,
                                    plan.keep_messages,
                                    plan.removed_messages,
                                    &plan.preview
                                ),
                                (ordinal, keep, full.len() - keep, &preview),
                                "{args:?}"
                            );
                            let expected_targets =
                                crate::ai::driver::turn_runtime::stale_patch_targets_from_messages(
                                    &full[..keep],
                                );
                            let output = apply_history_rewind(&mut app, plan).unwrap();
                            assert_eq!(
                                output,
                                format!(
                                    "[history] Rewound from u{ordinal}: {preview} · removed {} message(s); kept {keep} message(s).",
                                    full.len() - keep
                                )
                            );
                            assert_eq!(app.stale_patch_targets, expected_targets, "{args:?}");
                            history::truncate_history_messages(&reference_path, keep).unwrap();
                            if covered {
                                history::write_stale_patch_targets_sqlite(
                                    &reference_path,
                                    &expected_targets,
                                )
                                .unwrap();
                            }
                            assert_eq!(
                                history::build_message_arr(usize::MAX, &path).unwrap(),
                                full[..keep]
                            );
                            if is_sqlite_path(&path) {
                                assert_eq!(
                                    history::read_stale_patch_targets_sqlite(&path).unwrap(),
                                    covered.then_some(expected_targets)
                                );
                                assert_eq!(state(&path), state(&reference_path), "{args:?}");
                            } else {
                                assert_eq!(
                                    std::fs::read(&path).unwrap(),
                                    std::fs::read(&reference_path).unwrap()
                                );
                            }
                        }
                        (actual, expected) => {
                            panic!("parity mismatch for {args:?}: {actual:?} vs {expected:?}")
                        }
                    }
                }
            }
        }
        // Empty histories return the same target-specific errors as the full-load reference.
        let mut app = test_app();
        app.session_history_file = dir.join("empty.sqlite");
        for target in [
            HistoryRewindTarget::LatestUser,
            HistoryRewindTarget::UserOrdinal(1),
            HistoryRewindTarget::Grep("none".into()),
        ] {
            let expected = super::resolve_rewind_target(&[], target.clone()).and_then(|ordinal| {
                Err::<usize, Box<dyn std::error::Error>>(
                    format!("user input u{ordinal} not found").into(),
                )
            });
            assert_eq!(
                plan_history_rewind(&app, target).unwrap_err().to_string(),
                expected.unwrap_err().to_string()
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn history_rewind_sqlite_shrunk_history_retains_ledger() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let history_path =
            std::env::temp_dir().join(format!("ai-rewind-shrunk-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();
        let mut messages = rewind_failed_patch_messages("/tmp/rewind-shrunk.rs");
        messages.extend([
            test_message("assistant", "retained padding one"),
            test_message("assistant", "retained padding two"),
            test_message("user", "remove"),
        ]);
        append_history_messages(&history_path, &messages).unwrap();
        let plan = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(2)).unwrap();
        assert_eq!(plan.keep_messages, 5);
        assert!(plan.legacy_keep_messages.is_none());

        // Another history mutation leaves fewer rows than the planned keep count.
        history::truncate_history_messages(&history_path, 3).unwrap();
        let survivors = history::build_message_arr(usize::MAX, &history_path).unwrap();
        assert!(survivors.len() < plan.keep_messages);
        let expected =
            crate::ai::driver::turn_runtime::stale_patch_targets_from_messages(&survivors);
        assert!(!expected.is_empty());
        let output = apply_history_rewind(&mut app, plan).unwrap();
        assert_eq!(
            output,
            "[history] Rewound from u2: remove · removed 1 message(s); kept 5 message(s)."
        );
        assert_eq!(
            history::build_message_arr(usize::MAX, &history_path).unwrap(),
            survivors
        );
        assert_eq!(app.stale_patch_targets, expected);
        assert_eq!(
            history::read_stale_patch_targets_sqlite(&history_path).unwrap(),
            Some(expected)
        );

        // Keeping zero still removes every message and persists an empty ledger.
        let plan = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(1)).unwrap();
        assert_eq!(plan.keep_messages, 0);
        apply_history_rewind(&mut app, plan).unwrap();
        assert!(
            history::build_message_arr(usize::MAX, &history_path)
                .unwrap()
                .is_empty()
        );
        assert!(app.stale_patch_targets.is_empty());
        assert_eq!(
            history::read_stale_patch_targets_sqlite(&history_path).unwrap(),
            Some(Default::default())
        );
        history::delete_history_artifacts(&history_path).unwrap();
    }

    fn rewind_failed_patch_messages(path: &str) -> Vec<Message> {
        vec![
            test_message("user", "keep"),
            Message {
                tool_calls: Some(vec![crate::ai::types::ToolCall {
                    id: "rewind-patch".into(),
                    tool_type: "function".into(),
                    function: crate::ai::types::FunctionCall {
                        name: "apply_patch".into(),
                        arguments: serde_json::json!({"path": path, "patch": "@@\n-old\n+new"})
                            .to_string(),
                    },
                }]),
                ..test_message("assistant", "")
            },
            Message {
                tool_call_id: Some("rewind-patch".into()),
                ..test_message(
                    "tool",
                    "Error: apply_patch failed: ambiguous patch: hunk context matches 2 locations.",
                )
            },
        ]
    }

    #[test]
    fn history_rewind_legacy_uses_plan_time_ledger() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let history_path =
            std::env::temp_dir().join(format!("ai-rewind-legacy-snapshot-{}.blob", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();
        let mut messages = rewind_failed_patch_messages("/tmp/rewind-legacy.rs");
        messages.extend([
            test_message("user", "remove"),
            test_message("assistant", "removed answer"),
        ]);
        append_history_messages(&history_path, &messages).unwrap();
        let plan = plan_history_rewind(&app, HistoryRewindTarget::UserOrdinal(2)).unwrap();
        let keep = plan.keep_messages;
        assert_eq!(keep, 3);
        assert_eq!(
            plan.legacy_keep_messages.as_deref(),
            Some(&messages[..keep])
        );
        let expected =
            crate::ai::driver::turn_runtime::stale_patch_targets_from_messages(&messages[..keep]);
        assert!(!expected.is_empty());

        // Change the retained result between planning and apply: a reload would
        // incorrectly discard the plan-time stale target.
        messages[0].content = serde_json::json!("changed retained user");
        messages[2].content = serde_json::json!("Successfully patched /tmp/rewind-legacy.rs");
        history::replace_history_messages(&history_path, &messages).unwrap();
        assert!(
            crate::ai::driver::turn_runtime::stale_patch_targets_from_messages(&messages[..keep])
                .is_empty()
        );
        let output = apply_history_rewind(&mut app, plan).unwrap();
        assert_eq!(
            output,
            "[history] Rewound from u2: remove · removed 2 message(s); kept 3 message(s)."
        );
        assert_eq!(app.stale_patch_targets, expected);
        // Truncation keeps the current file's prefix; stale-target recovery uses the plan-time snapshot.
        assert_eq!(
            history::build_message_arr(usize::MAX, &history_path).unwrap(),
            messages[..keep]
        );
        history::delete_history_artifacts(&history_path).unwrap();
    }

    #[test]
    fn history_rewind_grep_requires_unique_user_match() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-rewind-grep-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let messages = vec![
            test_message("user", "fix login panic"),
            test_message("assistant", "ok"),
            test_message("user", "fix cache panic"),
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let err = plan_history_rewind(&app, HistoryRewindTarget::Grep("panic".to_string()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("user inputs match"));
        assert!(err.contains("u1"));
        assert!(err.contains("u2"));

        let plan =
            plan_history_rewind(&app, HistoryRewindTarget::Grep("cache".to_string())).unwrap();
        assert_eq!(plan.user_ordinal, 2);
        assert_eq!(plan.removed_messages, 1);

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn render_history_preview_supports_grep_and_tool_role() {
        let history_path =
            std::env::temp_dir().join(format!("ai-history-grep-{}.sqlite", Uuid::new_v4()));
        let mut app = test_app();
        app.session_history_file = history_path.clone();

        let messages = vec![
            Message {
                role: "tool".to_string(),
                content: Value::String("panic in fetch_messages".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "system".to_string(),
                content: Value::String("stable note".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        append_history_messages(&history_path, &messages).unwrap();

        let rendered = render_history_preview(
            &app,
            HistoryPreviewOptions {
                count: 5,
                role_filter: HistoryRoleFilter::Tool,
                full: false,
                grep: Some("panic".to_string()),
            },
        )
        .unwrap();
        assert!(rendered.contains("recent tool message(s) matching \"panic\""));
        assert!(rendered.contains(&format!(
            "[tool] {BOLD}{}panic{RESET} in fetch_messages",
            theme::current().accent_marked
        )));
        assert!(!rendered.contains("stable note"));

        let _ = std::fs::remove_file(history_path);
    }

    #[test]
    fn serve_child_with_empty_args_exits_without_reading_stdin() {
        // Regression for the serve turn hang: a serve-spawned turn child's
        // stdin is a pipe the daemon keeps open (remote-confirm slot) until
        // the child is reaped, so the post-turn interactive prompt would block
        // forever, the daemon would never complete the turn, and the serve
        // client would stay stuck on a non-releasable stop button. With no CLI
        // args left, the serve-child marker must return Ok(None) (clean exit)
        // without touching stdin.
        crate::ai::background::set_serve_child_for_test(true);
        let mut app = test_app();
        assert!(app.cli.args.is_empty());
        let result = super::next_question(&mut app);
        crate::ai::background::set_serve_child_for_test(false);
        assert!(matches!(result, Ok(None)));
    }

    #[test]
    fn serve_child_first_turn_still_consumes_cli_args() {
        // The serve-child guard must not fire while CLI args remain: a serve
        // child's only turn reads its prompt from the args, so a non-empty arg
        // list must still produce a question.
        crate::ai::background::set_serve_child_for_test(true);
        let mut app = test_app();
        app.cli.args.push("hello".to_string());
        app.session_id = "sess-serve-guard".to_string();
        app.config.history_file = std::env::temp_dir().join("serve-guard-history.sqlite");
        let result = super::next_question(&mut app);
        crate::ai::background::set_serve_child_for_test(false);
        let Some(super::Submission::Question(ctx)) = result.expect("serve child first question")
        else {
            panic!("expected a question from CLI args");
        };
        assert_eq!(ctx.question, "hello");
    }

    #[test]
    fn room_badge_short_member_id() {
        assert_eq!(
            super::short_member_id("dc-discuss-1792586970-m1-88cd1f72"),
            "m1"
        );
        assert_eq!(
            super::short_member_id("task-task-1792592894-w12-a1b2c3d4"),
            "w12"
        );
        // No index segment: fall back to the trailing fragment.
        assert_eq!(super::short_member_id("plain"), "plain");
        assert_eq!(super::short_member_id("m"), "m");
    }

    #[test]
    fn room_badge_body_formats_ticks_and_counts() {
        let members = vec![("w1".to_string(), true), ("w2".to_string(), false)];
        assert_eq!(
            super::format_room_badge_body("task", "task-1", 3, 5, &members),
            "[task task-1 r3/5 w1✓ w2…]"
        );
        let big: Vec<(String, bool)> = (1..=6).map(|i| (format!("w{i}"), i <= 2)).collect();
        assert_eq!(
            super::format_room_badge_body("task", "task-1", 1, 5, &big),
            "[task task-1 r1/5 ✓2/6]"
        );
    }

    #[test]
    fn room_badge_absent_without_parseable_rooms() {
        let dir =
            std::env::temp_dir().join(format!("badge_test_{}", uuid::Uuid::new_v4().simple()));
        let history_file = dir.join("history.sqlite");
        // No rooms directory at all.
        assert_eq!(super::room_badge_for_input(&history_file), None);
        // A corrupt state file is skipped, never fatal.
        let rooms = crate::ai::driver::talk::talk_rooms_dir(&history_file);
        std::fs::create_dir_all(&rooms).unwrap();
        std::fs::write(rooms.join("junk.state.json"), b"{not json").unwrap();
        assert_eq!(super::room_badge_for_input(&history_file), None);
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Short badge id for a spawned member/worker session: the `-m<N>-` /
/// `-w<N>-` segment (e.g. `m1`), falling back to the trailing id fragment
/// when the shape is unexpected.
fn short_member_id(full: &str) -> String {
    for seg in full.split('-') {
        let is_index = matches!(seg.chars().next(), Some('m') | Some('w'))
            && matches!(seg.get(1..), Some(tail) if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()));
        if is_index {
            return seg.to_string();
        }
    }
    full.rsplit('-').next().unwrap_or(full).to_string()
}

/// Compact badge body for one open room: round plus per-member ticks
/// (`✓` replied or waiting in the host inbox, `…` still missing). Large
/// teams collapse to counts so the title row stays short.
fn format_room_badge_body(
    kind: &str,
    room: &str,
    round: u32,
    max_rounds: u32,
    members: &[(String, bool)],
) -> String {
    let mut badge = format!("[{kind} {room} r{round}/{max_rounds}");
    if members.len() <= 4 {
        for (id, done) in members {
            badge.push(' ');
            badge.push_str(id);
            badge.push(if *done { '✓' } else { '…' });
        }
    } else {
        let done = members.iter().filter(|(_, d)| *d).count();
        badge.push_str(&format!(" ✓{done}/{}", members.len()));
    }
    badge.push(']');
    badge
}

/// Persistent room badge for the input box title row: the most recently
/// active open task/discuss room, or `None` when this session hosts none.
/// Read-only: built from room state snapshots, so it never drains, wakes,
/// or writes. Computed once per input open, not per frame, so file reads
/// never tax keystrokes. Unparseable state files are skipped, never fatal.
fn room_badge_for_input(history_file: &Path) -> Option<String> {
    let mut names = crate::ai::driver::task::list_rooms(history_file);
    for room in crate::ai::driver::discuss::list_rooms(history_file) {
        if !names.contains(&room) {
            names.push(room);
        }
    }
    // Task state wins a shared name because it is tried first; a state file
    // that parses as neither kind contributes no badge.
    let mut open: Vec<(String, String, Option<std::time::SystemTime>)> = Vec::new();
    for room in &names {
        let state_path = crate::ai::driver::talk::talk_rooms_dir(history_file)
            .join(format!("{room}.state.json"));
        let mtime = fs::metadata(&state_path).and_then(|m| m.modified()).ok();
        if let Ok(st) = crate::ai::driver::task::room_status(history_file, room) {
            if st.status != crate::ai::driver::task::TaskStatus::Closed {
                let members: Vec<(String, bool)> = st
                    .workers
                    .iter()
                    .map(|w| {
                        (
                            short_member_id(&w.worker),
                            w.replied_this_round || w.waiting_in_inbox,
                        )
                    })
                    .collect();
                open.push((
                    st.room.clone(),
                    format_room_badge_body("task", &st.room, st.round, st.max_rounds, &members),
                    mtime,
                ));
                continue;
            }
        }
        if let Ok(st) = crate::ai::driver::discuss::room_status(history_file, room) {
            if st.status != crate::ai::driver::discuss::DiscussStatus::Closed {
                let members: Vec<(String, bool)> = st
                    .members
                    .iter()
                    .map(|m| {
                        (
                            short_member_id(&m.member),
                            m.replied_this_round || m.waiting_in_inbox,
                        )
                    })
                    .collect();
                open.push((
                    st.room.clone(),
                    format_room_badge_body("discuss", &st.room, st.round, st.max_rounds, &members),
                    mtime,
                ));
            }
        }
    }
    if open.is_empty() {
        return None;
    }
    // Most recently active first; entries without mtime sort last, ties
    // break by room name so the pick is deterministic.
    open.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let mut badge = open[0].1.clone();
    if open.len() > 1 {
        badge.pop(); // drop the closing ']' that format_room_badge_body appends
        badge.push_str(&format!(" +{} more]", open.len() - 1));
    }
    Some(badge)
}

fn prompt_user(app: &mut App) -> io::Result<Option<String>> {
    crate::ai::prompt::completion::CommandCompleter::set_reply_candidates(
        history::reply_reference::recent_previews(&active_history_path(app)).unwrap_or_default(),
    );
    let (model_label, agent_label, reasoning_effort_label, backend_label) =
        if app.proxy_mode.is_some() {
            let (model, effort) = super::proxy::identity(app)
                .map(|identity| {
                    (
                        identity.model,
                        identity.reasoning_effort.unwrap_or_default(),
                    )
                })
                .unwrap_or_else(|| ("TraeCLI".to_string(), String::new()));
            (model, "", effort, "proxy".to_string())
        } else {
            let backend = app.session_default_subagent_backend;
            let backend_label = if backend.resolve().execution_mode()
                == crate::ai::tools::task_tools::ExecutionMode::External
            {
                format!("sub:{}", backend.as_str())
            } else {
                String::new()
            };
            (
                crate::ai::models::model_display_label(&app.current_model),
                app.current_agent.as_str(),
                crate::ai::request::reasoning_effort_display_label(app, &app.current_model)
                    .to_string(),
                backend_label,
            )
        };
    if let Some(editor) = app.prompt_editor.as_mut() {
        let checkpoint_store = crate::ai::history::CheckpointStore::new(
            app.config.history_file.as_path(),
            &app.session_id,
        );
        super::commands::publish_checkpoint_names(&checkpoint_store);
        crate::ai::prompt::completion::CommandCompleter::set_current_model_hint(&app.current_model);
        crate::ai::prompt::completion::CommandCompleter::set_current_subagent_backend(
            app.session_default_subagent_backend,
        );
        editor.set_current_model_label(&model_label);
        editor.set_current_agent_label(agent_label);
        editor.set_current_reasoning_effort_label(reasoning_effort_label);
        editor.set_current_backend_label(backend_label);
        editor.set_session_id(app.session_id.clone());
        // SessionStore derives `<stem>.sessions/` from the base history file;
        // passing the current session file's parent would create a nested path
        // and hide an already-generated title.
        let store = crate::ai::history::SessionStore::new(app.config.history_file.as_path());
        // Prefer the LLM-generated title, then fall back to the first-message summary.
        let topic = store
            .read_session_title(&app.session_id)
            .ok()
            .flatten()
            .map(|title| crate::ai::history::normalize_generated_session_title(&title))
            .filter(|title| !title.is_empty())
            .or_else(|| {
                store
                    .first_user_prompt(&app.session_id)
                    .ok()
                    .flatten()
                    .as_deref()
                    .map(crate::ai::history::generate_session_summary)
                    .map(|summary| crate::ai::history::normalize_generated_session_title(&summary))
                    .filter(|summary| !summary.is_empty())
            });
        editor.set_session_topic(topic);
        editor.set_room_badge(room_badge_for_input(app.config.history_file.as_path()));
        return editor.read_multi_line();
    }

    let stdin = io::stdin();
    let mut stdin = stdin.lock();

    // Without the TUI editor, print a compact model hint before the prompt.
    println!(
        "  {}[{}{}{}]{RESET}",
        theme::current().accent_muted,
        theme::current().accent_success,
        model_label,
        theme::current().accent_muted,
    );

    let mut lines = Vec::new();
    loop {
        print!("  ");
        io::stdout().flush()?;
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => lines.push(trim_trailing_newline(line)),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                println!("Exit.");
                return Ok(None);
            }
            Err(err) => return Err(err),
        }
    }
    if lines.is_empty() {
        Ok(None)
    } else {
        Ok(Some(lines.join("\n")))
    }
}
