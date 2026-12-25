use aios_kernel::primitives::{DaemonKind, DaemonState};
use std::io::IsTerminal;
use uuid::Uuid;

use crate::ai::{
    history::{
        MarkMessageUpdate, PruneSessionDeleteResult, SessionInfo, SessionServeConfig, SessionStore,
        SessionTitleOrigin, SuspendedSessionEntry, SuspendedSessionStore,
        format_suspended_timestamp_label, generate_session_summary,
    },
    provider::ReasoningEffort,
    tools::task_tools::BackendId,
    types::App,
};

/// Canonical subcommands exposed to help and completion; legacy aliases are kept
/// only for compatibility and no longer advertised.
pub(in crate::ai) const CANONICAL_SESSION_SUBCOMMANDS: &[&str] = &[
    "help",
    "list",
    "verbose",
    "current",
    "id",
    "new",
    "use",
    "suspend",
    "bound",
    "unbind",
    "delete",
    "prune",
    "message",
    "clear-history",
    "clear-all",
    "dump-history",
    "export",
    "archive",
    "markdown",
    "import",
    "fork",
    "branch",
];

/// Highlight style for sessions marked important via `/mark`. ANSI colors are
/// only emitted when stdout is a terminal; piped output stays plain.
fn marked_session_style() -> (&'static str, &'static str) {
    if std::io::stdout().is_terminal() {
        (
            crate::ai::theme::current().accent_marked,
            crate::ai::theme::RESET,
        )
    } else {
        ("", "")
    }
}

pub(in crate::ai) fn cancel_current_process_reflection_daemons(app: &App) -> usize {
    let Ok(mut os) = app.os.lock() else {
        return 0;
    };
    let current_pid = os.current_process_id();
    let handles = os
        .list_daemons()
        .into_iter()
        .filter(|entry| {
            entry.parent_pid == current_pid
                && entry.kind == DaemonKind::Reflection
                && entry.state == DaemonState::Running
        })
        .map(|entry| entry.handle)
        .collect::<Vec<_>>();

    let mut cancelled = 0usize;
    for handle in handles {
        if os.cancel_daemon(handle) {
            cancelled += 1;
        }
    }
    cancelled
}

pub(in crate::ai) fn clear_session_local_runtime_state(app: &mut App) {
    crate::ai::driver::proxy::invalidate_thread(app);
    cancel_current_process_reflection_daemons(app);
    crate::ai::tools::enable_tools::clear_explicitly_enabled_tools(&app.session_id);
    if let Some(ctx) = app.agent_context.as_mut() {
        ctx.tools.clear();
    }
    app.attached_image_files.clear();
    app.forced_skills.clear();
    app.forced_skill_source = None;
    app.pending_skill_continuation = None;
    app.forced_question = None;
    app.last_skill_bias = None;
    app.stale_patch_targets.clear();
    app.prune_marks.clear();
}

fn load_stale_patch_targets(
    store: &SessionStore,
    session_id: &str,
    history_file: &std::path::Path,
) -> std::io::Result<rustc_hash::FxHashSet<std::path::PathBuf>> {
    if let Some(targets) = crate::ai::history::read_stale_patch_targets_sqlite(history_file)? {
        return Ok(targets);
    }

    // Compatibility with sessions created before the dedicated meta existed:
    // replay once from surviving structured messages on first load only, then
    // write back to meta. Afterwards the ledger never depends on message shape
    // again, even if history is compressed.
    let messages = store.read_all_messages(session_id)?;
    let targets = crate::ai::driver::turn_runtime::stale_patch_targets_from_messages(&messages);
    if history_file.exists() {
        crate::ai::history::write_stale_patch_targets_sqlite(history_file, &targets)?;
    }
    Ok(targets)
}

/// Restores the persisted runtime state of the current App's session. Startup
/// restore, persona switching, and `/sessions use` must all go through here, so
/// stale-patch state neither pollutes across sessions nor gets lost.
pub(in crate::ai) fn restore_session_local_runtime_state(app: &mut App) -> std::io::Result<()> {
    let store = SessionStore::new(app.config.history_file.as_path());
    app.stale_patch_targets =
        load_stale_patch_targets(&store, &app.session_id, &app.session_history_file)?;
    restore_session_model_agent_effort(app, &store);
    remember_session_cwd(app);
    restore_prune_marks_for_history(app)
}

/// Persist the process's effective working directory as the session's cwd so a
/// serve daemon can resume a terminal-created session in the same directory.
///
/// Best-effort and guarded by an existing history file: launching a fresh
/// terminal session must not materialize an empty database merely to record
/// where it would have run. Serve turn children already run in the daemon's
/// resolved session cwd and must not overwrite the terminal's record.
pub(in crate::ai) fn remember_session_cwd(app: &App) {
    if !app.session_history_file.exists() {
        return;
    }
    if crate::ai::background::is_serve_child() {
        return;
    }
    let store = SessionStore::new(app.config.history_file.as_path());
    // The active history file is authoritative; do not write a same-named
    // session under a different configured root.
    if store.session_history_file(&app.session_id) != app.session_history_file {
        return;
    }
    let cwd = match crate::ai::driver::runtime_ctx::effective_cwd() {
        Ok(cwd) => cwd,
        Err(error) => {
            eprintln!("[session] failed to read the working directory: {error}");
            return;
        }
    };
    if let Err(error) = store.write_session_cwd(&app.session_id, &cwd) {
        eprintln!("[session] failed to persist session cwd: {error}");
    }
}

/// Best-effort persist of the session's current runtime picks into the
/// session's own meta table, so reopening the session with `a -ss <id>` — or a
/// remote serve turn against it — resumes the last picks instead of defaults.
/// Called after every runtime-default command change; a write failure is logged
/// and never fails the command.
pub(in crate::ai) fn persist_session_runtime_state(app: &App) {
    let store = SessionStore::new(app.config.history_file.as_path());
    // An ordinary kernel session leaves the backend unset. A non-kernel backend
    // or the `agent-team` session default marks a choice that must survive reopening.
    let explicit_backend = app.session_default_subagent_backend != BackendId::KERNEL
        || app
            .session_default_skills
            .iter()
            .any(|name| name.eq_ignore_ascii_case("agent-team"));
    let config = SessionServeConfig {
        model: Some(app.current_model.clone()),
        agent: Some(app.current_agent.clone()),
        reasoning_effort: match &app.cli.reasoning_effort_override {
            None => None,
            Some(None) => Some("off".to_string()),
            Some(Some(level)) => Some(level.as_str().to_string()),
        },
        subagent_backend: explicit_backend
            .then(|| app.session_default_subagent_backend.as_str().to_string()),
        subagent_worker_models: app.session_default_subagent_worker_models.clone(),
        subagent_kernel_model: app.session_default_kernel_subagent_model.clone(),
        default_skills: app.session_default_skills.clone(),
        additional_write_roots: app.cli.session_add_dirs.clone(),
        additional_write_root_warnings: Vec::new(),
    };
    if let Err(error) = store.write_session_serve_config(&app.session_id, &config) {
        eprintln!("[session] failed to persist session runtime picks: {error}");
    }
}

/// Restore the session's own runtime picks. Explicit CLI flags win over stored
/// model/agent/effort picks, mirroring serve's per-turn override precedence, so
/// `a -ss <id> --model X` still starts with X.
fn restore_session_model_agent_effort(app: &mut App, store: &SessionStore) {
    app.cli.session_add_dirs.clear();
    let Ok(stored) = store.read_session_serve_config(&app.session_id) else {
        return;
    };
    let session_backend = super::use_backend::effective_subagent_backend(&stored);
    install_session_write_roots(app, &stored);
    if app.cli.model.is_none() {
        if let Some(model) = stored.model {
            app.current_model = model;
        }
    }
    if app.cli.agent.is_none() {
        if let Some(agent) = stored.agent {
            app.current_agent = agent;
        }
    }
    if app.cli.reasoning_effort_override.is_none() {
        if let Some(effort) = stored.reasoning_effort {
            app.cli.reasoning_effort_override = if effort == "off" {
                Some(None)
            } else {
                ReasoningEffort::parse(&effort).map(Some)
            };
        }
    }
    app.session_default_subagent_backend = session_backend;
    app.session_default_subagent_worker_models = stored.subagent_worker_models;
    app.session_default_kernel_subagent_model = stored.subagent_kernel_model;
    app.session_default_skills = stored.default_skills;
}

fn install_session_write_roots(app: &mut App, stored: &SessionServeConfig) {
    let mut combined = app.cli.add_dirs.clone();
    combined.extend(stored.additional_write_roots.clone());
    let (bounded, mut warnings) = crate::ai::write_roots::bounded_roots(&combined);
    app.cli.session_add_dirs = stored
        .additional_write_roots
        .iter()
        .filter(|root| bounded.contains(root))
        .cloned()
        .collect();
    warnings.extend(crate::ai::write_roots::available_roots(&bounded).1);
    for warning in stored
        .additional_write_root_warnings
        .iter()
        .chain(&warnings)
    {
        eprintln!("[session] {warning}");
    }
}

pub(in crate::ai) fn refresh_session_write_roots(app: &mut App) -> std::io::Result<()> {
    let stored =
        SessionStore::new(&app.config.history_file).read_session_serve_config(&app.session_id)?;
    install_session_write_roots(app, &stored);
    Ok(())
}

/// Session-derived prune authorization for the current request projection.
///
/// Reads the integrated task ids of the durable evidence ledger. A read failure
/// yields the empty authorization, which keeps subagent evidence inline instead
/// of unloading it on an unverified integration state.
pub(in crate::ai) fn current_prune_authorization(
    app: &App,
) -> crate::ai::history::compress::PruneAuthorization {
    let integrated = crate::ai::history::read_integrated_task_ids(
        app.config.history_file.as_path(),
        &app.session_id,
    )
    .unwrap_or_default();
    crate::ai::history::compress::PruneAuthorization::from_integrated_task_ids(integrated)
}

/// Restores model prune counters from the current `session_history_file`.
/// Sub-agents own independent history and must restore their own counters rather
/// than inherit the parent's in-memory state, including on resume.
pub(in crate::ai) fn restore_prune_marks_for_history(app: &mut App) -> std::io::Result<()> {
    app.prune_marks.clear();
    let mut prune_marks =
        match crate::ai::history::read_llm_prune_marks_sqlite(&app.session_history_file) {
            Ok(marks) => marks,
            Err(error) => {
                if crate::ai::driver::runtime_ctx::terminal_output_enabled() {
                    eprintln!("[context-prune] failed to restore mark state: {error}");
                }
                return Ok(());
            }
        };
    if !prune_marks.is_empty() {
        // Meta may come from a longer pre-rewind/branch history. Before restoring,
        // keep only ids backed by surviving eligible results or complete folded
        // source groups. Offloaded stubs retain decisions but cannot accept new
        // marks; deleted and protected sources cannot inherit old counters.
        let messages =
            match crate::ai::history::build_message_arr(usize::MAX, &app.session_history_file) {
                Ok(messages) => messages,
                Err(error) => {
                    if crate::ai::driver::runtime_ctx::terminal_output_enabled() {
                        eprintln!("[context-prune] failed to validate restored marks: {error}");
                    }
                    return Ok(());
                }
            };
        let retained_ids = crate::ai::history::compress::llm_prune::retained_prune_ids_authorized(
            &messages,
            &current_prune_authorization(app),
        );
        let before = prune_marks.len();
        prune_marks.retain(|id, count| *count > 0 && retained_ids.contains(id));
        if prune_marks.len() != before {
            if let Err(error) = crate::ai::history::write_llm_prune_marks_sqlite(
                &app.session_history_file,
                &prune_marks,
            ) && crate::ai::driver::runtime_ctx::terminal_output_enabled()
            {
                eprintln!("[context-prune] failed to reconcile restored marks: {error}");
            }
        }
    }
    app.prune_marks = prune_marks;
    Ok(())
}

fn switch_app_to_session(
    app: &mut App,
    store: &SessionStore,
    session_id: &str,
    require_existing: bool,
) -> std::io::Result<()> {
    let history_file = store.session_history_file(session_id);
    crate::ai::driver::session_open::hold_if_top_level(&history_file, session_id)?;
    if let Err((path, err)) = crate::ai::driver::session_pid::mark_session_pid(
        store.sessions_root(),
        session_id,
        require_existing,
    ) {
        if require_existing {
            return Err(err);
        }
        eprintln!(
            "[Warning] 无法写入 session PID 文件 ({}): {err}",
            path.display()
        );
    }
    // Register the live marker first, then load the target state, so prune cannot
    // delete the target session during the switch window.
    let stale_patch_targets = load_stale_patch_targets(store, &session_id, &history_file)?;
    clear_session_local_runtime_state(app);
    app.session_id = session_id.to_string();
    app.session_history_file = history_file;
    // Decision logs follow the active session; a stale target would either
    // recreate a deleted session's files or mix another session's telemetry in.
    crate::ai::driver::decision_log::sync_persist_path_for_history_file(&app.session_history_file);
    app.stale_patch_targets = stale_patch_targets;
    restore_session_model_agent_effort(app, store);
    restore_prune_marks_for_history(app)?;
    app.sync_persona_session_binding();
    Ok(())
}

/// A history rewind replaces the current session's messages in place, so the
/// ledger must be rebuilt and persisted in step: keep neither the pre-rewind meta
/// nor a simple clear that would let the next patch bypass the fresh-read gate.
pub(in crate::ai) fn reset_stale_patch_targets_from_messages(
    app: &mut App,
    messages: &[crate::ai::history::Message],
) -> std::io::Result<()> {
    let targets = crate::ai::driver::turn_runtime::stale_patch_targets_from_messages(messages);
    crate::ai::history::write_stale_patch_targets_sqlite(&app.session_history_file, &targets)?;
    app.stale_patch_targets = targets;
    Ok(())
}

fn suspended_session_summary(entry: &SuspendedSessionEntry) -> Option<String> {
    SessionStore::new(entry.history_file.as_path())
        .list_sessions()
        .ok()?
        .into_iter()
        .find(|session| session.id == entry.session_id)
        .and_then(|session| session.summary)
        .filter(|summary| !summary.is_empty())
}

fn print_current_terminal_suspended_sessions(entries: &[SuspendedSessionEntry]) {
    if entries.is_empty() {
        println!("No suspended sessions bound to the current terminal.");
        return;
    }

    println!(
        "Current terminal has {} suspended session(s):",
        entries.len()
    );
    let max_id_len = entries
        .iter()
        .map(|entry| entry.session_id.len())
        .max()
        .unwrap_or(36);
    for (index, entry) in entries.iter().enumerate() {
        println!(
            "  {}. {:<width$}  persona={}  suspended={}",
            index + 1,
            entry.session_id,
            entry.persona_id,
            format_suspended_timestamp_label(&entry.suspended_at),
            width = max_id_len
        );
        if let Some(summary) = suspended_session_summary(entry) {
            println!("     {summary}");
        }
        println!("     history: {}", entry.history_file.display());
    }
}

/// `/clear`: clears the screen (terminal display) only; no conversation history
/// or session state is touched.
pub fn try_handle_clear_command(input: &str) -> bool {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return false;
    }
    let normalized = if let Some(rest) = trimmed.strip_prefix('/') {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(':') {
        rest
    } else {
        return false;
    };
    let mut parts = normalized.split_whitespace();
    let Some(cmd) = parts.next() else {
        return false;
    };
    if cmd != "clear" {
        return false;
    }

    use std::io::Write;
    print!("\x1b[2J\x1b[H");
    let _ = std::io::stdout().flush();
    true
}

/// Parses the canonical target selector used by export/archive and ensures a
/// plain ID refers to an existing session.
fn resolve_existing_session_selector(
    store: &SessionStore,
    current_session_id: &str,
    selector: &str,
) -> std::io::Result<String> {
    let session_id = match selector {
        "current" => current_session_id.to_string(),
        "last" => store
            .list_sessions()?
            .first()
            .map(|session| session.id.clone())
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::NotFound, "no sessions found")
            })?,
        id => {
            SessionStore::validate_session_id(id)?;
            id.to_string()
        }
    };
    if !store.session_exists(&session_id)? {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("session '{session_id}' not found"),
        ));
    }
    Ok(session_id)
}

/// Maximum allowed days for `/sessions prune <days>` (~10k years). Far below
/// `chrono`'s `Duration::days` and `DateTime` overflow thresholds, so illegal
/// oversized input is stopped before a panic. The valid range is
/// `1..=MAX_PRUNE_DAYS`: `0` would let the age filter include sessions active
/// earlier today and is rejected explicitly.
pub(crate) const MAX_PRUNE_DAYS: i64 = 3_650_000;

/// Selects sessions inactive for N days: those whose `modified_local` is earlier
/// than `cutoff` count as expired. The current session and sessions marked
/// important via `/mark` are never deleted. Formally archived sessions
/// (`/archive`) are skipped unless `include_archived` is set; sessions
/// without a timestamp cannot be age-ordered and are conservatively skipped.
pub(crate) fn select_stale_sessions<'a>(
    sessions: &'a [SessionInfo],
    current_session_id: &str,
    cutoff: chrono::DateTime<chrono::Local>,
    include_archived: bool,
) -> Vec<&'a SessionInfo> {
    sessions
        .iter()
        .filter(|s| {
            s.id != current_session_id
                && !s.marked
                && (include_archived || !s.archived)
                && s.modified_local.map(|t| t < cutoff).unwrap_or(false)
        })
        .collect()
}

/// Selects the sessions whose id starts with `prefix`. The prefix must be a
/// validated session-id fragment; session ids are ASCII-only, so a byte prefix
/// comparison is exact. Used by `/sessions delete <prefix> --prefix`.
pub(crate) fn select_sessions_with_prefix<'a>(
    sessions: &'a [SessionInfo],
    prefix: &str,
) -> Vec<&'a SessionInfo> {
    sessions
        .iter()
        .filter(|session| session.id.starts_with(prefix))
        .collect()
}

/// Classifies a discuss/task worker session spawned by a host
/// (`dc-<room>-m<N>-<rand>`, `task-<room>-w<N>-<rand>`). Returns the origin
/// label and the room part for `/ss workers` grouping; `None` for regular
/// sessions. Match the spawner's id shape for display filtering; `/ss all`
/// remains available for manually named sessions with that shape.
fn worker_session_room(id: &str) -> Option<(&'static str, String)> {
    let (rest, marker, label) = if let Some(rest) = id.strip_prefix("dc-") {
        (rest, "-m", "discuss")
    } else if let Some(rest) = id.strip_prefix("task-") {
        (rest, "-w", "task")
    } else {
        return None;
    };
    // Strip the trailing `-<rand>` (8 hex chars from the spawner), then the
    // `-m<N>`/`-w<N>` member marker; what remains is the room part. The last
    // marker match wins, so a room that itself contains `-m<N>` still parses.
    let (head, rand) = rest.rsplit_once('-')?;
    if rand.len() != 8 || !rand.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let marker_pos = head.rfind(marker)?;
    let index = &head[marker_pos + marker.len()..];
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let room = &head[..marker_pos];
    if room.is_empty() {
        return None;
    }
    Some((label, room.to_string()))
}

/// One `/ss` row: mark, id, mtime, size, summary. Shared by the default,
/// `all`, `workers` and `archive` views so they stay byte-aligned.
/// Archived sessions carry an explicit ` [archived]` suffix (visible in
/// piped output too); unmarked archived sessions render dimmed on a terminal.
fn print_session_row(s: &SessionInfo, current_session_id: &str, max_id_len: usize, verbose: bool) {
    let mark = if s.id == current_session_id { "*" } else { " " };
    let time = s
        .modified_local
        .map(|t| t.format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_else(|| "-".to_string());
    let summary = s
        .summary
        .as_deref()
        .filter(|v| !v.is_empty())
        .unwrap_or("-");
    let summary = if s.archived {
        format!("{summary} [archived]")
    } else {
        summary.to_string()
    };
    let size = if verbose {
        format_size(s.size_bytes)
    } else {
        "-".to_string()
    };
    let (style_open, style_close) = if s.marked {
        marked_session_style()
    } else if s.archived && std::io::stdout().is_terminal() {
        (crate::ai::theme::DIM, crate::ai::theme::RESET)
    } else {
        ("", "")
    };
    println!(
        "{style_open}{} {:<width$}  {}  {:>8}  {}{style_close}",
        mark,
        s.id,
        time,
        size,
        summary,
        width = max_id_len
    );
}

/// `/ss workers`: worker sessions grouped by origin room, rooms in first-seen
/// order, store order kept inside each group.
fn print_worker_sessions(sessions: &[SessionInfo], current_session_id: &str, verbose: bool) {
    let workers: Vec<(&str, String, &SessionInfo)> = sessions
        .iter()
        .filter_map(|s| worker_session_room(&s.id).map(|(label, room)| (label, room, s)))
        .collect();
    if workers.is_empty() {
        println!("No worker sessions.");
        return;
    }
    println!("Worker sessions ({}):", workers.len());
    let max_id_len = workers
        .iter()
        .map(|(_, _, s)| s.id.len())
        .max()
        .unwrap_or(36);
    let mut seen: Vec<(&str, String)> = Vec::new();
    for (label, room, _) in &workers {
        if !seen.iter().any(|(l, r)| l == label && r == room) {
            seen.push((label, room.clone()));
        }
    }
    for (label, room) in &seen {
        let group: Vec<&SessionInfo> = workers
            .iter()
            .filter(|(l, r, _)| l == label && r == room)
            .map(|(_, _, s)| *s)
            .collect();
        println!("  [{label}:{room}] ({})", group.len());
        for s in group {
            print!("  ");
            print_session_row(s, current_session_id, max_id_len, verbose);
        }
    }
    if !verbose {
        println!("(run `/ss workers verbose` to include per-session sizes)");
    }
}

/// Whether a side-note submitted while a turn is running should be executed as a
/// real-time session command instead of being injected into the LLM context.
///
/// Currently this is exactly the top-level suspend family handled by
/// [`try_handle_session_command`] (`/bg`, `:bg`, `/suspend`, `/detach`, `/susp`):
/// the user asks to background the session mid-turn, so the intent is to suspend the
/// session, not to hand the text to the model. Other commands are intentionally
/// excluded — mid-turn `/close` (session deletion) or `/sessions *` mutations are far
/// riskier and are not part of this feature.
pub(crate) fn is_real_time_background_command(input: &str) -> bool {
    let trimmed = input.trim();
    // Require an explicit command prefix, mirroring the prompt-side dispatch in
    // `try_handle_session_command`: a bare "bg" is ordinary guidance text, not a command.
    let Some(normalized) = trimmed
        .strip_prefix('/')
        .or_else(|| trimmed.strip_prefix(':'))
    else {
        return false;
    };
    matches!(
        normalized.split_whitespace().next(),
        Some("bg" | "suspend" | "detach" | "susp")
    )
}

/// Render the `/session` output: the current session id on its own line.
/// Kept as a named function so the printed value is unit-testable without
/// redirecting process-wide stdout.
fn render_current_session_id(app: &App) -> String {
    app.session_id.clone()
}

/// Deletes a single session with all the side effects shared by the explicit
/// delete paths (`/sessions delete` exact-id and `--prefix` modes): terminate
/// the session's sub-agents first (so live Futures cannot write back and
/// rebuild derived history after the SQLite file is gone), delete the session
/// artifacts, drop dangling suspended bindings, and invalidate the in-memory
/// context cache. Returns whether the session record existed.
fn delete_one_session(store: &SessionStore, session_id: &str) -> std::io::Result<bool> {
    let deleted_path = store.session_history_file(session_id);
    crate::ai::tools::task_tools::discard_tasks_for_session(session_id);
    let deleted = store.delete_session(session_id)?;
    // Drop suspended bindings pointing at the deleted session (in any
    // terminal), whether or not the session record still existed: both cases
    // leave dangling bindings behind. Session-id match only (the stored
    // history file differs by binding writer). Best-effort.
    let _ = SuspendedSessionStore::new().remove_for_session(session_id, None);
    if deleted {
        crate::ai::history::invalidate_context_history_cache_for(&deleted_path);
    }
    Ok(deleted)
}

/// Recognize the explicit ZIP output-path shorthand for top-level export.
pub(in crate::ai) fn is_top_level_export_output_path(arg: &str) -> bool {
    arg.ends_with(".zip")
}

/// Top-level export defaults to the current session and accepts a `.zip` path
/// in the selector position. Every other first argument remains a selector.
fn top_level_export_args<'a>(
    first: Option<&'a str>,
    output: Option<&'a str>,
) -> (&'a str, Option<&'a str>) {
    match first {
        None => ("current", None),
        Some(path) if is_top_level_export_output_path(path) => ("current", Some(path)),
        Some(selector) => (selector, output),
    }
}

pub fn try_handle_session_command(
    app: &mut App,
    input: &str,
) -> Result<bool, Box<dyn std::error::Error>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    let normalized = if let Some(rest) = trimmed.strip_prefix('/') {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(':') {
        rest
    } else {
        return Ok(false);
    };
    let mut parts = normalized.split_whitespace();
    let Some(cmd) = parts.next() else {
        return Ok(false);
    };
    let top_level_suspend = matches!(cmd, "suspend" | "bg" | "detach" | "susp");
    let top_level_close = cmd == "close";
    let top_level_fork = cmd == "fork";
    let top_level_mark = cmd == "mark";
    let top_level_unmark = cmd == "unmark";
    let top_level_archive = cmd == "archive";
    let top_level_archive_transfer = matches!(cmd, "export" | "import");
    if cmd != "sessions"
        && cmd != "session"
        && cmd != "ss"
        && !top_level_suspend
        && !top_level_close
        && !top_level_fork
        && !top_level_mark
        && !top_level_unmark
        && !top_level_archive
        && !top_level_archive_transfer
    {
        return Ok(false);
    }
    let action = if top_level_suspend {
        "suspend"
    } else if top_level_close {
        "close"
    } else if top_level_fork {
        "fork"
    } else if top_level_mark {
        "mark"
    } else if top_level_unmark {
        "unmark"
    } else if top_level_archive {
        "archive"
    } else if top_level_archive_transfer {
        cmd
    } else if cmd == "session" {
        // Bare `/session` (no subcommand) shows the current session id — the
        // intuitive reading of the singular name. `/sessions` and `/ss` keep
        // defaulting to the session list; explicit subcommands are unchanged.
        parts.next().unwrap_or("id")
    } else {
        parts.next().unwrap_or("list")
    };
    let store = SessionStore::new(app.config.history_file.as_path());
    let _ = store.ensure_root_dir();

    match action {
        "help" | "h" => {
            println!("Session management commands:");
            println!();
            println!(
                "  /sessions [list]          list sessions (default, no sizes; workers and archived sessions hidden, current always shown)"
            );
            println!(
                "  /sessions workers         list discuss/task worker sessions grouped by room"
            );
            println!("  /sessions archive         list formally archived sessions");
            println!(
                "  /sessions all             list all sessions including workers and archived"
            );
            println!(
                "  /sessions verbose         list sessions with per-session sizes (combines with workers/archive/all)"
            );
            println!("  /sessions current         show current session info");
            println!("  /session [id]             show current session id (bare /session too)");
            println!("  /sessions new             create and switch to new session");
            println!("  /sessions use <id>        switch to specified session");
            println!("  /sessions suspend         suspend current session and return to shell");
            println!(
                "  /close                    close and delete current session, then exit (or :close)"
            );
            println!(
                "  /fork [<src>|src=<id>] [as=<id>]  fork a session into a new branch and switch"
            );
            println!(
                "  /mark [<id>|current|last] [message]  mark a session as important (default: current; shown in red in `/ss`); a leading `--` forces the rest to be a literal message for current; the optional message is shown via `/ss message`"
            );
            println!(
                "  /unmark [<id>|current|last|--]  remove the important mark from a session (default: current; `--` forces current)"
            );
            println!(
                "  /archive [<id>|current|last]     toggle formal archive of a session (default: current; archived sessions are hidden from `/ss`, refused by `/ss use`, and skipped by prune; `/ss archive` lists them)"
            );
            println!(
                "  /sessions message [id]     show the mark message of a session (default: current; `last` = most recent)"
            );
            println!(
                "  /sessions bound           list suspended sessions bound to current terminal"
            );
            println!("  /sessions delete <id> [more...]     delete one or more sessions");
            println!(
                "  /sessions delete <prefix> --prefix  delete all sessions whose id starts with <prefix>"
            );
            println!(
                "  /sessions unbind          remove suspended-session bindings for this terminal (sessions are kept)"
            );
            println!(
                "  /sessions clear-history   clear current session history (keeps session alive)"
            );
            println!("  /sessions clear-all       delete all sessions");
            println!(
                "  /sessions prune <days> [--include-archived]  delete sessions inactive for N days (current, marked and (by default) archived sessions are kept)"
            );
            println!(
                "  /sessions dump-history <id>              dump session history to JSON (<id>-history.json)"
            );
            println!(
                "  /sessions export <id|current|last> [output.zip]  export session to a portable zip"
            );
            println!(
                "  /export [<id>|current|last] [output.zip]  export session to zip (default: current, session_export.zip)"
            );
            println!("  /export <output.zip>        export current session to the given zip path");
            println!(
                "  /sessions markdown <id|current|last> [output.md] export session to Markdown"
            );
            println!(
                "  /sessions import <file.zip> [as=<id>]           import a session export zip"
            );
            println!("  /import <file.zip> [as=<id>]  import a session zip and switch to it");
            println!("  /sessions fork [<src>|src=<id>] [as=<id>]  copy session to a new branch");
            println!("  /sessions branch <keep_turns> [src=<id>] [as=<id>]");
            println!(
                "                                          fork then retain the first N complete user turns"
            );
            println!();
        }
        "list" | "ls" | "" | "verbose" | "workers" | "all" => {
            // By default do not recursively stat each session's size; explicit `verbose`
            // (`/ss verbose` or `/ss list verbose`) stats them in parallel.
            // Discuss/task worker sessions are hidden by default: `/ss workers`
            // shows them grouped by room, `/ss all` shows everything.
            // Formally archived sessions are hidden by default as well
            // (`/ss archive` lists them); the current session is always shown
            // even when archived, so archiving it never hides where you are.
            // Tokens are order-free (`/ss verbose workers` works); `all` wins
            // over `workers` when both are given.
            let mut workers_only = action == "workers";
            let mut show_all = action == "all";
            let mut verbose = action == "verbose";
            for token in parts.by_ref().take(2) {
                match token {
                    "workers" => workers_only = true,
                    "all" => show_all = true,
                    "verbose" => verbose = true,
                    _ => {}
                }
            }
            if show_all {
                workers_only = false;
            }
            let mut sessions = store.list_sessions()?;
            if verbose {
                // Sizes are stat-ed in parallel on demand: list_sessions reads only
                // metadata, and the recursive assets stat runs here across cores.
                store.attach_session_sizes(&mut sessions)?;
            }
            if workers_only {
                print_worker_sessions(&sessions, &app.session_id, verbose);
            } else {
                let (hidden_workers, hidden_archived) = if show_all {
                    (0, 0)
                } else {
                    let before = sessions.len();
                    sessions.retain(|s| worker_session_room(&s.id).is_none());
                    let hidden_workers = before - sessions.len();
                    let before = sessions.len();
                    sessions.retain(|s| !s.archived || s.id == app.session_id);
                    (hidden_workers, before - sessions.len())
                };
                if sessions.is_empty() {
                    println!("No sessions.");
                } else {
                    let max_id_len = sessions.iter().map(|s| s.id.len()).max().unwrap_or(36);
                    for s in &sessions {
                        print_session_row(s, &app.session_id, max_id_len, verbose);
                    }
                    if !verbose {
                        println!("(run `/ss verbose` to include per-session sizes)");
                    }
                }
                if hidden_workers > 0 {
                    println!(
                        "({hidden_workers} worker session{} hidden; `/ss workers` to view, `/ss all` for everything)",
                        if hidden_workers == 1 { "" } else { "s" }
                    );
                }
                if hidden_archived > 0 {
                    println!(
                        "({hidden_archived} archived session{} hidden; `/ss archive` to view, `/ss all` for everything)",
                        if hidden_archived == 1 { "" } else { "s" }
                    );
                }
            }
        }
        "current" | "cur" | "curr" => {
            println!("session: {}", app.session_id);
            println!("history: {}", app.session_history_file.display());
            // Read only the current session's preview, avoiding a scan and stat
            // of all sessions.
            if let Ok(Some((summary, modified_local))) = store.read_session_preview(&app.session_id)
            {
                if let Some(summary) = &summary {
                    println!("summary: {}", summary);
                }
                let size = store.session_total_size(&app.session_id).unwrap_or(0);
                println!("size: {}", format_size(size));
                let marked = store.read_session_marked(&app.session_id).unwrap_or(false);
                println!("marked: {}", if marked { "yes" } else { "no" });
                let archived = store
                    .read_session_archived(&app.session_id)
                    .unwrap_or(false);
                println!("archived: {}", if archived { "yes" } else { "no" });
                if marked {
                    match store.read_session_mark_message(&app.session_id) {
                        Ok(message) if !message.is_empty() => println!("mark-message: {message}"),
                        Ok(_) => {}
                        Err(error) => {
                            eprintln!("[sessions current] failed to read mark message: {error}")
                        }
                    }
                }
                if let Some(t) = modified_local {
                    println!("modified: {}", t.format("%Y-%m-%d %H:%M:%S"));
                }
            }
        }
        "id" => {
            // `/session` / `/session id`: the current session id on its own
            // line, easy to copy for `a --session <id>` or `/sessions use <id>`.
            println!("{}", render_current_session_id(app));
        }
        "mark" => {
            // `/mark [<selector>] [message]`: a leading session selector
            // (`current`, `last`, or an existing id) chooses the target and
            // the rest is the mark message shown via `/ss message`. Without a
            // selector the whole trailing text stays the message for the
            // current session (backward compatible); bare `/mark` keeps any
            // existing message. The selector matters for one-shot CLI
            // (`a /ss mark <id> ...`): the auto-created session is deleted
            // on exit, so marking "current" there would mark a throwaway.
            // A leading `--` escapes the selector rule: every following word
            // becomes the literal message for the current session.
            let words: Vec<&str> = parts.collect();
            let (target, message) = if words.first() == Some(&"--") {
                (
                    app.session_id.clone(),
                    words[1..].join(" ").trim().to_string(),
                )
            } else {
                match words.first() {
                    Some(first) if *first == "current" => (
                        app.session_id.clone(),
                        words[1..].join(" ").trim().to_string(),
                    ),
                    Some(first) => {
                        match resolve_existing_session_selector(&store, &app.session_id, first) {
                            Ok(id) => (id, words[1..].join(" ").trim().to_string()),
                            Err(_) => (app.session_id.clone(), words.join(" ").trim().to_string()),
                        }
                    }
                    None => (app.session_id.clone(), String::new()),
                }
            };
            let message = message.as_str();
            // Flag and message go through one lock + one transaction, so concurrent
            // commands and crashes cannot expose a partially applied mark update.
            let message_update = if message.is_empty() {
                MarkMessageUpdate::Keep
            } else {
                MarkMessageUpdate::Set(message)
            };
            match store.write_session_mark(&target, true, message_update) {
                Ok(()) if message.is_empty() => {
                    println!("Marked session as important: {target}");
                }
                Ok(()) => println!("Marked session as important: {} ({})", target, message),
                Err(err) => eprintln!("[mark] failed to mark session: {err}"),
            }
        }
        "unmark" => {
            // `/unmark [<selector>]`: same selector rule as `/mark`;
            // trailing words are drained (never stored).
            let words: Vec<&str> = parts.collect();
            let target = match words.first() {
                // `--` forces the current session, matching `/mark --`.
                Some(first) if *first == "--" => app.session_id.clone(),
                Some(first) if *first == "current" => app.session_id.clone(),
                Some(first) => {
                    match resolve_existing_session_selector(&store, &app.session_id, first) {
                        Ok(id) => id,
                        Err(_) => app.session_id.clone(),
                    }
                }
                None => app.session_id.clone(),
            };
            match store.write_session_mark(&target, false, MarkMessageUpdate::Clear) {
                Ok(()) => println!("Removed important mark from session: {target}"),
                Err(err) => eprintln!("[unmark] failed to unmark session: {err}"),
            }
        }
        "archive" => {
            // Top-level `/archive` toggles only; `/ss archive` lists only.
            // The toggle defaults to the current session (like `/mark`); the
            // list accepts an order-free `verbose` for per-session sizes.
            if top_level_archive {
                let words: Vec<&str> = parts.collect();
                // First token is the selector; the rest is drained (mirrors
                // `/unmark`). `verbose` is not special here: `/archive
                // verbose` fails to resolve instead of archiving current by
                // surprise.
                let selector = words.first().copied().unwrap_or("current");
                // `current` (and the bare default) skips the existence check:
                // the write path creates the record, and a fresh session has
                // no history file yet. Explicit ids and `last` still must
                // exist.
                let target = if selector == "current" {
                    app.session_id.clone()
                } else {
                    match resolve_existing_session_selector(&store, &app.session_id, selector) {
                        Ok(id) => id,
                        Err(error) => {
                            eprintln!("Failed to resolve session '{selector}': {error}");
                            return Ok(true);
                        }
                    }
                };
                let archived = store.read_session_archived(&target).unwrap_or(false);
                if let Err(err) = store.write_session_archived(&target, !archived) {
                    eprintln!("[archive] failed to update session: {err}");
                    return Ok(true);
                }
                if archived {
                    println!("Unarchived session: {target}");
                } else {
                    // A suspended binding would let the next `a` launch silently
                    // resume back into the just-archived session, so drop it like
                    // `/close` does. Unarchiving restores nothing: the user
                    // re-suspends naturally if needed.
                    let suspended = SuspendedSessionStore::new();
                    if let Err(err) = suspended.remove_for_session(&target, None) {
                        eprintln!("[archive] failed to clear suspended bindings: {err}");
                    }
                    println!(
                        "Archived session: {target} (hidden from `/ss`, refused by `/ss use`, skipped by prune; run `/archive {target}` again to unarchive)"
                    );
                }
                return Ok(true);
            }
            let words: Vec<&str> = parts.collect();
            let verbose = words.iter().any(|w| *w == "verbose");
            if let Some(stray) = words.iter().find(|w| **w != "verbose") {
                println!(
                    "`/ss archive` only lists archived sessions; run `/archive {stray}` to toggle."
                );
            }
            let mut sessions = match store.list_sessions() {
                Ok(sessions) => sessions,
                Err(error) => {
                    eprintln!("Failed to list sessions: {error}");
                    return Ok(true);
                }
            };
            if verbose {
                if let Err(error) = store.attach_session_sizes(&mut sessions) {
                    eprintln!("Failed to compute session sizes: {error}");
                    return Ok(true);
                }
            }
            let archived: Vec<&SessionInfo> = sessions.iter().filter(|s| s.archived).collect();
            if archived.is_empty() {
                println!("No archived sessions.");
                return Ok(true);
            }
            let max_id_len = archived.iter().map(|s| s.id.len()).max().unwrap_or(36);
            for s in archived {
                print_session_row(s, &app.session_id, max_id_len, verbose);
            }
            if !verbose {
                println!("(run `/ss archive verbose` to include per-session sizes)");
            }
        }
        "message" | "mark-message" | "mark_message" => {
            let selector = parts.next().unwrap_or("current");
            let id = match resolve_existing_session_selector(&store, &app.session_id, selector) {
                Ok(id) => id,
                Err(error) => {
                    eprintln!("Failed to read mark message: {error}");
                    return Ok(true);
                }
            };
            if !store.read_session_marked(&id).unwrap_or(false) {
                println!("no mark for session '{id}'");
                return Ok(true);
            }
            match store.read_session_mark_message(&id) {
                Ok(message) => println!("{message}"),
                Err(error) => eprintln!("Failed to read mark message: {error}"),
            }
        }
        "new" | "create" => {
            let new_id = Uuid::new_v4().to_string();
            // Clear the old session's history cache and explicit-enabled tools
            // before switching, so the next turn carries no cross-session dirty
            // state.
            crate::ai::history::invalidate_context_history_cache_for(&app.session_history_file);
            switch_app_to_session(app, &store, &new_id, false)?;
            println!("Switched to new session: {}", new_id);
        }
        "use" | "select" => {
            let Some(id) = parts.next() else {
                println!("missing session id. try: /sessions use <id>");
                return Ok(true);
            };
            if let Err(error) = SessionStore::validate_session_id(id) {
                println!("invalid session id: {error}");
                return Ok(true);
            }
            if !store.session_exists(id)? {
                println!("Session not found: {id}");
                return Ok(true);
            }
            // Archived sessions cannot be attached for continued conversation;
            // unarchiving is an explicit `/archive` toggle first.
            if store.read_session_archived(id).unwrap_or(false) {
                println!(
                    "Session is archived and cannot be attached: {id} (run `/archive {id}` to unarchive it first)"
                );
                return Ok(true);
            }
            crate::ai::history::invalidate_context_history_cache_for(&app.session_history_file);
            switch_app_to_session(app, &store, id, true)?;
            println!("Switched session: {}", id);
            // Read only the target session's preview, avoiding a scan of all
            // sessions.
            if let Ok(Some((summary, _))) = store.read_session_preview(id) {
                if let Some(summary) = &summary {
                    println!("summary: {}", summary);
                }
            }
        }
        "suspend" | "bg" | "detach" => {
            // Stay consistent with the Ctrl+C suspend path
            // (`should_suspend_session_on_sigint`): an id explicitly given via
            // `--session` is always suspended; otherwise, if the session has no
            // user messages yet, the main loop's `cleanup_one_shot` deletes that
            // empty session on exit, and writing a suspension entry here would
            // leave a dangling binding to a deleted session — the next `a` launch
            // would try to restore a nonexistent session.
            let should_suspend = if app.cli.session.is_some() {
                true
            } else {
                let session_store = SessionStore::new(app.config.history_file.as_path());
                !session_store
                    .is_empty_session(&app.session_id)
                    .unwrap_or(false)
            };
            if !should_suspend {
                println!("当前 session 为空，直接退出（不挂起）。");
                crate::ai::driver::signal::request_shutdown(app.shutdown.as_ref());
                return Ok(true);
            }
            match SuspendedSessionStore::new().suspend_current_terminal(
                &app.session_id,
                app.config.history_file.as_path(),
                &app.active_persona.id,
                &app.current_model,
            ) {
                Ok(entry) => {
                    println!("Suspended session: {}", entry.session_id);
                    println!("Run `a` in this terminal to resume/select it.");
                    println!("Run `a --new-session` to start a fresh session instead.");
                    crate::ai::driver::signal::request_shutdown(app.shutdown.as_ref());
                }
                Err(err) => {
                    eprintln!("[suspend] {}", err);
                }
            }
        }
        "close" => {
            let current_id = app.session_id.clone();
            let deleted_path = app.session_history_file.clone();
            match store.delete_session(&current_id) {
                Ok(true) => {
                    crate::ai::history::invalidate_context_history_cache_for(&deleted_path);
                    println!("Closed and deleted session: {}", current_id);
                }
                Ok(false) => {
                    println!("Session already removed: {}", current_id);
                }
                Err(err) => {
                    eprintln!("[close] failed to delete session: {}", err);
                }
            }
            // Drop suspended bindings even if deletion failed, preventing later
            // terminal reuse from resuming this session. Match by id only because
            // binding writers record different history paths. Best-effort.
            let _ = SuspendedSessionStore::new().remove_for_session(&current_id, None);
            crate::ai::driver::signal::request_shutdown(app.shutdown.as_ref());
        }
        "bound" | "bindings" | "suspended" => {
            match SuspendedSessionStore::new().list_current_terminal() {
                Ok(entries) => print_current_terminal_suspended_sessions(&entries),
                Err(err) => eprintln!("[sessions bound] {}", err),
            }
        }
        "delete" | "del" | "rm" => {
            let args: Vec<&str> = parts.collect();
            if args.is_empty() {
                println!("missing session id(s). try: /sessions delete <id1> [<id2> ...]");
                return Ok(true);
            }
            // `--prefix` selects by id prefix instead of exact ids. A session id
            // can never start with '-', so the flag is unambiguous and may sit
            // before or after the prefix value.
            let prefix_mode = args.iter().any(|arg| *arg == "--prefix");
            let ids: Vec<&str> = args
                .iter()
                .copied()
                .filter(|arg| *arg != "--prefix")
                .collect();
            if prefix_mode {
                if ids.len() != 1 {
                    println!(
                        "expected exactly one session prefix. try: /sessions delete <prefix> --prefix"
                    );
                    return Ok(true);
                }
                let prefix = ids[0];
                if let Err(error) = SessionStore::validate_session_id(prefix) {
                    println!("invalid session prefix: {error}");
                    return Ok(true);
                }
                let sessions = store.list_sessions()?;
                let matched = select_sessions_with_prefix(&sessions, prefix);
                if matched.is_empty() {
                    println!("No sessions found with prefix: {prefix}");
                    return Ok(true);
                }
                println!(
                    "Found {} session(s) with prefix '{}':",
                    matched.len(),
                    prefix
                );
                let max_id_len = matched.iter().map(|s| s.id.len()).max().unwrap_or(36);
                for s in &matched {
                    // `*` marks the current session: deleting it switches to a
                    // fresh session afterwards, so the user should see it here.
                    let mark = if s.id == app.session_id { "*" } else { " " };
                    let time = s
                        .modified_local
                        .map(|t| t.format("%Y-%m-%d %H:%M").to_string())
                        .unwrap_or_else(|| "-".to_string());
                    let summary = s
                        .summary
                        .as_deref()
                        .filter(|v| !v.is_empty())
                        .unwrap_or("-");
                    let (style_open, style_close) = if s.marked {
                        marked_session_style()
                    } else {
                        ("", "")
                    };
                    println!(
                        "{style_open}{} {:<width$}  {}  {}{style_close}",
                        mark,
                        s.id,
                        time,
                        summary,
                        width = max_id_len
                    );
                }
                let confirm = crate::commonw::prompt::prompt_yes_or_no_danger(&format!(
                    "Delete these {} session(s) with prefix '{}'? (y/n): ",
                    matched.len(),
                    prefix
                ));
                if confirm != Some(true) {
                    println!("canceled by user.");
                    return Ok(true);
                }
                let mut deleted_count = 0;
                let mut not_found_count = 0;
                let mut failed_count = 0;
                let mut deleted_current = false;
                for session in &matched {
                    let id = session.id.clone();
                    match delete_one_session(&store, &id) {
                        Ok(true) => {
                            deleted_count += 1;
                            if id == app.session_id {
                                deleted_current = true;
                            }
                        }
                        Ok(false) => {
                            not_found_count += 1;
                            println!("Session not found: {id}");
                        }
                        Err(err) => {
                            failed_count += 1;
                            eprintln!("[sessions delete] failed to delete session {id}: {err}");
                        }
                    }
                }
                println!(
                    "Deleted {deleted_count} session(s) with prefix '{prefix}' ({not_found_count} not found, {failed_count} failed)."
                );
                if deleted_current {
                    let new_id = Uuid::new_v4().to_string();
                    switch_app_to_session(app, &store, &new_id, false)?;
                    println!("Switched to new session: {}", new_id);
                }
            } else {
                if let Some(error) = ids
                    .iter()
                    .find_map(|id| SessionStore::validate_session_id(id).err())
                {
                    println!("invalid session id: {error}");
                    return Ok(true);
                }
                let mut deleted_count = 0;
                let mut not_found_count = 0;
                let mut deleted_current = false;
                for id in &ids {
                    let deleted = delete_one_session(&store, id)?;
                    if deleted {
                        deleted_count += 1;
                        if *id == app.session_id {
                            deleted_current = true;
                        }
                        println!("Deleted session: {}", id);
                    } else {
                        not_found_count += 1;
                        println!("Session not found: {}", id);
                    }
                }
                if ids.len() > 1 {
                    println!("Summary: {deleted_count} deleted, {not_found_count} not found.");
                }
                if deleted_current {
                    let new_id = Uuid::new_v4().to_string();
                    switch_app_to_session(app, &store, &new_id, false)?;
                    println!("Switched to new session: {}", new_id);
                }
            }
        }
        "unbind" | "clear-bound" | "clear_bound" | "clear-suspended" | "clear_suspended" => {
            let suspended_store = SuspendedSessionStore::new();
            let entries = match suspended_store.list_current_terminal() {
                Ok(entries) => entries,
                Err(err) => {
                    eprintln!("[sessions clear-bound] {}", err);
                    return Ok(true);
                }
            };
            if entries.is_empty() {
                println!("No suspended sessions bound to the current terminal.");
                return Ok(true);
            }

            let confirm = crate::commonw::prompt::prompt_yes_or_no_interruptible(
                "Remove ALL suspended-session bindings for the current terminal? Sessions will be kept. (y/n): ",
            );
            if confirm != Some(true) {
                println!("canceled by user.");
                return Ok(true);
            }

            match suspended_store.clear_current_terminal() {
                Ok(cleared) => {
                    println!(
                        "Removed {cleared} suspended-session binding(s) for the current terminal; sessions were kept."
                    );
                }
                Err(err) => {
                    eprintln!("[sessions clear-bound] {}", err);
                }
            }
        }
        "export" | "export-current" | "export-cur" | "export-last" | "export-latest" => {
            let (selector, output) = match action {
                "export" if top_level_archive_transfer => {
                    top_level_export_args(parts.next(), parts.next())
                }
                "export" => {
                    let Some(selector) = parts.next() else {
                        println!(
                            "missing session selector. try: /sessions export <id|current|last> [output.zip]"
                        );
                        return Ok(true);
                    };
                    (selector, parts.next())
                }
                "export-current" | "export-cur" => ("current", parts.next()),
                "export-last" | "export-latest" => ("last", parts.next()),
                _ => unreachable!("matched export action"),
            };
            let id = match resolve_existing_session_selector(&store, &app.session_id, selector) {
                Ok(id) => id,
                Err(error) => {
                    eprintln!("Failed to export session: {error}");
                    return Ok(true);
                }
            };
            let output_path = std::path::Path::new(output.unwrap_or("session_export.zip"));

            match store.export_session_archive(&id, output_path) {
                Ok(()) => println!(
                    "Exported session '{id}' to '{}' (restore with /sessions import).",
                    output_path.display()
                ),
                Err(error) => eprintln!("Failed to export session: {error}"),
            }
        }
        "dump-history" | "dump" => {
            let Some(id) = parts.next() else {
                println!("missing session id. try: /sessions dump-history <id>");
                return Ok(true);
            };
            let id = match resolve_existing_session_selector(&store, &app.session_id, id) {
                Ok(id) => id,
                Err(error) => {
                    eprintln!("Failed to dump history: {error}");
                    return Ok(true);
                }
            };
            let output_path = format!("{}-history.json", id);
            let output_path = std::path::Path::new(&output_path);

            match store.read_all_messages(&id) {
                Ok(messages) => {
                    let json = serde_json::to_string_pretty(&messages)?;
                    if let Some(parent) = output_path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(output_path, json)?;
                    println!(
                        "Dumped history of session '{}' to '{}'",
                        id,
                        output_path.display()
                    );
                }
                Err(err) => {
                    eprintln!("Failed to dump history: {}", err);
                }
            }
        }
        "markdown" | "md" => {
            let Some(selector) = parts.next() else {
                println!(
                    "missing session selector. try: /sessions markdown <id|current|last> [output.md]"
                );
                return Ok(true);
            };
            let id = match resolve_existing_session_selector(&store, &app.session_id, selector) {
                Ok(id) => id,
                Err(error) => {
                    eprintln!("Failed to export session to Markdown: {error}");
                    return Ok(true);
                }
            };
            let output_path = std::path::Path::new(parts.next().unwrap_or("session_export.md"));

            match store.export_session_to_markdown(&id, output_path) {
                Ok(()) => println!(
                    "Exported session '{id}' to Markdown '{}'",
                    output_path.display()
                ),
                Err(error) => eprintln!("Failed to export session to Markdown: {error}"),
            }
        }
        "import" => {
            let Some(file) = parts.next() else {
                println!("missing session file. try: /sessions import <file.zip> [as=<id>]");
                return Ok(true);
            };
            let archive_path = std::path::Path::new(file);
            let mut dst: Option<String> = None;
            for arg in parts.by_ref() {
                if let Some(v) = arg.strip_prefix("as=") {
                    dst = Some(v.to_string());
                }
            }
            let dst_id = dst.unwrap_or_else(|| Uuid::new_v4().to_string());

            match store.import_session_archive(archive_path, &dst_id) {
                Ok(id) => {
                    crate::ai::history::invalidate_context_history_cache_for(
                        &app.session_history_file,
                    );
                    switch_app_to_session(app, &store, &id, true)?;
                    println!(
                        "Imported session from '{}' -> '{}', switched to it.",
                        file, id
                    );
                }
                Err(err) => {
                    eprintln!("Failed to import session: {}", err);
                }
            }
        }
        "clear-history" | "clear_history" | "ch" => {
            let confirm = crate::commonw::prompt::prompt_yes_or_no_interruptible(
                "Clear current session history and checkpoints? (y/n): ",
            );
            if confirm != Some(true) {
                println!("canceled by user.");
                return Ok(true);
            }

            store.clear_session_history(&app.session_id)?;
            // Clear the associated history cache and explicit-enabled tools, so
            // the next turn hits no stale cache and carries no meaningless tool
            // list.
            crate::ai::history::invalidate_context_history_cache_for(&app.session_history_file);
            clear_session_local_runtime_state(app);
            println!(
                "Cleared history and checkpoints for session: {} (session preserved)",
                app.session_id
            );
        }
        "clear-all" | "clear_all" | "wipe" => {
            let confirm =
                crate::commonw::prompt::prompt_yes_or_no_danger("Delete ALL sessions? (y/n): ");
            if confirm != Some(true) {
                println!("canceled by user.");
                return Ok(true);
            }

            let deleted = store.clear_all_sessions()?;
            crate::ai::history::clear_context_history_cache();
            // Every session is gone, so every suspended binding dangles: drop
            // them all so no terminal key silently resumes a deleted session.
            if let Err(err) = SuspendedSessionStore::new().clear_all() {
                eprintln!(
                    "[sessions clear-all] failed to clear suspended bindings: {}",
                    err
                );
            }
            let new_id = Uuid::new_v4().to_string();
            switch_app_to_session(app, &store, &new_id, false)?;
            println!("Deleted {deleted} session(s). Switched to new session: {new_id}");
        }
        "prune" | "delete-old" | "delete_old" | "purge" | "gc" | "stale" => {
            // /sessions prune <days> [--include-archived]: delete sessions
            // inactive for N days (the current session is never deleted;
            // archived sessions are skipped unless opted in).
            let Some(days_str) = parts.next() else {
                println!("missing days. try: /sessions prune <days>");
                return Ok(true);
            };
            let rest: Vec<&str> = parts.collect();
            let include_archived = rest.iter().any(|arg| *arg == "--include-archived");
            let Ok(days) = days_str.parse::<i64>() else {
                println!("invalid days: '{}'", days_str);
                return Ok(true);
            };
            // Require at least one day of inactivity; a zero-day cutoff would
            // include sessions active earlier today. The upper bound prevents
            // `Duration::days` / `DateTime` overflow panics.
            if !(1..=MAX_PRUNE_DAYS).contains(&days) {
                println!(
                    "days must be between 1 and {MAX_PRUNE_DAYS}. try: /sessions prune <days>"
                );
                return Ok(true);
            }
            let cutoff = chrono::Local::now() - chrono::Duration::days(days);
            let sessions = store.list_sessions()?;
            let stale = select_stale_sessions(&sessions, &app.session_id, cutoff, include_archived);
            // Marked sessions are excluded above; report how many were spared so
            // the "nothing deleted" case does not look like missing data.
            let marked_kept = sessions
                .iter()
                .filter(|s| {
                    s.id != app.session_id
                        && s.marked
                        && s.modified_local.map(|t| t < cutoff).unwrap_or(false)
                })
                .count();
            // Archived sessions are excluded by default; report them the same
            // way (an archive racing the confirmation is also caught below by
            // the unchanged check, since archiving refreshes activity time).
            let archived_kept = if include_archived {
                0
            } else {
                sessions
                    .iter()
                    .filter(|s| {
                        s.id != app.session_id
                            && s.archived
                            && s.modified_local.map(|t| t < cutoff).unwrap_or(false)
                    })
                    .count()
            };
            if stale.is_empty() {
                println!("No sessions inactive for {} day(s).", days);
                if marked_kept > 0 {
                    println!("({marked_kept} marked session(s) kept)");
                }
                if archived_kept > 0 {
                    println!(
                        "({archived_kept} archived session(s) kept; pass --include-archived to prune them too)"
                    );
                }
                return Ok(true);
            }
            let kept_clause = if include_archived {
                "current and marked sessions kept"
            } else {
                "current, marked and archived sessions kept"
            };
            println!(
                "Found {} session(s) inactive for {} day(s) ({kept_clause}):",
                stale.len(),
                days
            );
            let max_id_len = stale.iter().map(|s| s.id.len()).max().unwrap_or(36);
            for s in &stale {
                let time = s
                    .modified_local
                    .map(|t| t.format("%Y-%m-%d %H:%M").to_string())
                    .unwrap_or_else(|| "-".to_string());
                let summary = s
                    .summary
                    .as_deref()
                    .filter(|v| !v.is_empty())
                    .unwrap_or("-");
                println!(
                    "  {:<width$}  {}  {}",
                    s.id,
                    time,
                    summary,
                    width = max_id_len
                );
            }
            let confirm = crate::commonw::prompt::prompt_yes_or_no_danger(&format!(
                "Delete these {} session(s)? (y/n): ",
                stale.len()
            ));
            if confirm != Some(true) {
                println!("canceled by user.");
                return Ok(true);
            }
            let mut deleted_count = 0;
            let mut skipped_count = 0;
            let mut failed_count = 0;
            for s in &stale {
                let deleted_path = store.session_history_file(&s.id);
                let session_id = s.id.clone();
                match store.delete_session_if_unchanged(s, cutoff, || {
                    let active =
                        crate::ai::driver::session_pid::scan_session_pids(store.sessions_root())?
                            .into_iter()
                            .any(|(id, _, alive)| alive && id == session_id);
                    if !active {
                        // Terminate the session's sub-agents after the final
                        // validation, so Futures do not write back after deletion.
                        crate::ai::tools::task_tools::discard_tasks_for_session(&session_id);
                    }
                    Ok(active)
                }) {
                    Ok(PruneSessionDeleteResult::Deleted) => {
                        crate::ai::history::invalidate_context_history_cache_for(&deleted_path);
                        let _ = SuspendedSessionStore::new().remove_for_session(&session_id, None);
                        deleted_count += 1;
                    }
                    Ok(PruneSessionDeleteResult::Missing) => {
                        // Session record already gone: its bindings are dangling,
                        // so drop them too.
                        let _ = SuspendedSessionStore::new().remove_for_session(&session_id, None);
                        skipped_count += 1;
                        println!("[prune] skipped {}: session no longer exists", s.id);
                    }
                    Ok(PruneSessionDeleteResult::Changed) => {
                        skipped_count += 1;
                        println!(
                            "[prune] skipped {}: session changed after confirmation",
                            s.id
                        );
                    }
                    Ok(PruneSessionDeleteResult::NotExpired) => {
                        skipped_count += 1;
                        println!("[prune] skipped {}: session is no longer expired", s.id);
                    }
                    Ok(PruneSessionDeleteResult::Active) => {
                        skipped_count += 1;
                        println!("[prune] skipped {}: session is active", s.id);
                    }
                    Err(err) => {
                        failed_count += 1;
                        eprintln!("[prune] failed to delete session {}: {}", s.id, err);
                    }
                }
            }
            println!(
                "Prune complete: deleted {deleted_count}, skipped {skipped_count}, failed {failed_count} (inactive for {days} day(s))."
            );
        }
        "fork" => {
            // Parse one positional source or src=<id>, plus an optional as=<id>.
            // When a source is not given, default to the current session.
            let mut src: Option<String> = None;
            let mut dst: Option<String> = None;
            for arg in parts.by_ref() {
                if let Some(v) = arg.strip_prefix("src=") {
                    if src.is_some() {
                        println!(
                            "ambiguous fork source. try: /sessions fork [<src>|src=<id>] [as=<id>]"
                        );
                        return Ok(true);
                    }
                    src = Some(v.to_string());
                } else if let Some(v) = arg.strip_prefix("as=") {
                    if dst.is_some() {
                        println!(
                            "ambiguous fork destination. try: /sessions fork [<src>|src=<id>] [as=<id>]"
                        );
                        return Ok(true);
                    }
                    dst = Some(v.to_string());
                } else if arg.contains('=') {
                    println!(
                        "unknown fork argument: '{arg}'. try: /sessions fork [<src>|src=<id>] [as=<id>]"
                    );
                    return Ok(true);
                } else if src.is_some() {
                    println!(
                        "ambiguous fork source. try: /sessions fork [<src>|src=<id>] [as=<id>]"
                    );
                    return Ok(true);
                } else {
                    src = Some(arg.to_string());
                }
            }
            let src_id = src.unwrap_or_else(|| app.session_id.clone());
            let dst_id = dst.unwrap_or_else(|| Uuid::new_v4().to_string());
            match store.fork_session(&src_id, &dst_id) {
                Ok(()) => {
                    // Write a depth-tagged fork marker title for the forked session
                    // (supports fork of fork).
                    if let Err(err) = apply_fork_title(&store, &src_id, &dst_id) {
                        eprintln!("[fork] 无法写入 fork 标记标题: {err}");
                    }
                    crate::ai::history::invalidate_context_history_cache_for(
                        &app.session_history_file,
                    );
                    switch_app_to_session(app, &store, &dst_id, true)?;
                    println!(
                        "Forked '{}' -> '{}', switched to new branch.",
                        src_id, dst_id
                    );
                }
                Err(err) => {
                    eprintln!("Failed to fork session: {}", err);
                }
            }
        }
        "branch" => {
            let Some(keep_str) = parts.next() else {
                println!(
                    "missing keep count. try: /sessions branch <keep_turns> [src=<id>] [as=<id>]"
                );
                return Ok(true);
            };
            let Ok(keep) = keep_str.parse::<usize>() else {
                println!("invalid keep count: '{}'", keep_str);
                return Ok(true);
            };
            let mut src: Option<String> = None;
            let mut dst: Option<String> = None;
            for arg in parts.by_ref() {
                if let Some(v) = arg.strip_prefix("src=") {
                    src = Some(v.to_string());
                } else if let Some(v) = arg.strip_prefix("as=") {
                    dst = Some(v.to_string());
                }
            }
            let src_id = src.unwrap_or_else(|| app.session_id.clone());
            let dst_id = dst.unwrap_or_else(|| Uuid::new_v4().to_string());
            match store.branch_session(&src_id, &dst_id, keep) {
                Ok(()) => {
                    crate::ai::history::invalidate_context_history_cache_for(
                        &app.session_history_file,
                    );
                    switch_app_to_session(app, &store, &dst_id, true)?;
                    println!(
                        "Branched '{}' -> '{}' (kept first {} complete user turn(s)), switched to new branch.",
                        src_id, dst_id, keep
                    );
                }
                Err(err) => {
                    eprintln!("Failed to branch session: {}", err);
                }
            }
        }
        _ => {
            println!("unknown action: '{}'. try: /sessions help", action);
        }
    }
    Ok(true)
}

/// Parses the fork marker at the start of a title, returning (fork depth, inner
/// title with the marker removed).
/// Returns (0, original title) when there is no marker or the format mismatches.
/// `[fork]` means depth 1, `[fork N]` means depth N.
fn parse_fork_marker(title: &str) -> (usize, &str) {
    let trimmed = title.trim_start();
    let Some(rest) = trimmed.strip_prefix('[') else {
        return (0, title);
    };
    let Some(close) = rest.find(']') else {
        return (0, title);
    };
    let tag = &rest[..close];
    let after = rest[close + 1..].trim_start();
    let Some(suffix) = tag.strip_prefix("fork") else {
        return (0, title);
    };
    let suffix = suffix.trim();
    let depth = if suffix.is_empty() {
        1
    } else {
        match suffix.parse::<usize>() {
            Ok(n) if n >= 1 => n,
            _ => return (0, title),
        }
    };
    (depth, after)
}

/// Builds a title with a fork depth marker. Depth 1 renders as `[fork]`, N≥2 as
/// `[fork N]`.
/// Total length is capped at 40 chars, so it is not judged a low-quality title
/// and later overwritten by model regeneration.
fn format_fork_title(depth: usize, inner: &str) -> String {
    let marker = if depth <= 1 {
        "[fork]".to_string()
    } else {
        format!("[fork {}]", depth)
    };
    let inner = inner.trim();
    if inner.is_empty() {
        return marker;
    }
    const MAX_TITLE_CHARS: usize = 40;
    let budget = MAX_TITLE_CHARS.saturating_sub(marker.chars().count() + 1);
    let inner = if budget == 0 {
        String::new()
    } else if inner.chars().count() <= budget {
        inner.to_string()
    } else {
        let mut out: String = inner.chars().take(budget - 1).collect();
        out.push('…');
        out
    };
    if inner.is_empty() {
        marker
    } else {
        format!("{} {}", marker, inner)
    }
}

/// Reads the source session's effective title as the base for the fork marker:
/// prefer the persisted title, otherwise generate a fallback title from the
/// first user message.
fn session_title_base(store: &SessionStore, session_id: &str) -> String {
    if let Ok(Some(title)) = store.read_session_title(session_id) {
        let title = title.trim();
        if !title.is_empty() {
            return title.to_string();
        }
    }
    if let Ok(Some(prompt)) = store.first_user_prompt(session_id) {
        let summary = generate_session_summary(&prompt);
        if !summary.is_empty() {
            return summary;
        }
    }
    String::new()
}

/// Rewrites the dst session's title to the fork-marked version, with depth
/// incremented from the source session's title.
pub(in crate::ai) fn apply_fork_title(
    store: &SessionStore,
    src_id: &str,
    dst_id: &str,
) -> std::io::Result<()> {
    let base = session_title_base(store, src_id);
    let (depth, inner) = parse_fork_marker(&base);
    let new_title = format_fork_title(depth + 1, inner);
    store.write_session_title_with_origin(dst_id, &new_title, SessionTitleOrigin::Model)
}

/// Formats a file size into a human-readable form (KB/MB/GB).
fn format_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;
    if bytes >= GB {
        format!("{:.1}GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1}MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.1}KB", bytes as f64 / KB as f64)
    } else {
        format!("{}B", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::{
        cli::ParsedCli,
        history::{
            Message, SessionInfo, SuspendedSessionStore, append_history_messages,
            read_stale_patch_targets_sqlite, write_llm_prune_marks_sqlite,
            write_stale_patch_targets_sqlite,
        },
        types::{AgentContext, AppConfig, FunctionCall, SkillBiasMemory, ToolCall},
    };
    use chrono::{Duration, Local};
    use serde_json::Value;
    use std::{
        fs,
        path::PathBuf,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };

    fn test_history_root() -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("rust_tools-session-tests-{}", Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn test_app(root: &std::path::Path) -> App {
        let history_file = root.join("history.sqlite");
        let session_store = SessionStore::new(history_file.as_path());
        let session_id = "sess-old".to_string();
        App {
            cli: ParsedCli::default(),
            scoped_preflight_required: Vec::new(),
            config: AppConfig {
                api_key: String::new(),
                base_history_file: history_file.clone(),
                history_file: history_file.clone(),
                endpoint: String::new(),
                vl_default_model: String::new(),
                history_max_chars: 12000,
                history_keep_last: 8,
                history_summary_max_chars: 4000,
                intent_model: None,
            },
            session_id: session_id.clone(),
            session_history_file: session_store.session_history_file(&session_id),
            active_persona: crate::ai::persona::default_persona(),
            client: reqwest::Client::new(),
            current_model: crate::ai::model_names::all()
                .first()
                .map(|model| crate::ai::model_names::model_handle(model))
                .expect("model registry is empty"),
            current_agent: "build".to_string(),
            session_default_subagent_backend: Default::default(),
            session_default_subagent_worker_models: Default::default(),
            session_default_kernel_subagent_model: None,
            session_default_skills: Vec::new(),
            current_agent_manifest: None,
            pending_files: None,
            forced_skills: vec!["example-upload-md".to_string()],
            forced_skill_source: None,
            pending_skill_continuation: None,
            forced_question: Some(crate::ai::types::ForcedQuestion::user(
                "把 markdown 发到示例文档服务",
            )),
            attached_image_files: vec!["/tmp/demo.png".to_string()],
            shutdown: Arc::new(AtomicBool::new(false)),
            streaming: Arc::new(AtomicBool::new(false)),
            cancel_stream: Arc::new(AtomicBool::new(false)),
            ignore_next_prompt_interrupt: false,
            prompt_editor: None,
            agent_context: Some(AgentContext::default()),
            last_skill_bias: Some(SkillBiasMemory {
                skill_name: "example-upload-md".to_string(),
                question: "把 markdown 发到示例文档服务".to_string(),
            }),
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

    #[tokio::test(flavor = "current_thread")]
    async fn sessions_new_clears_session_local_runtime_state() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        if let Some(ctx) = app.agent_context.as_mut() {
            ctx.tools.push(crate::ai::types::ToolDefinition {
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionDefinition {
                    name: "read_file".to_string(),
                    description: String::new(),
                    parameters: serde_json::json!({}),
                },
            });
        }
        let source_session_id = app.session_id.clone();
        crate::ai::driver::runtime_ctx::TURN_IDENTITY
            .scope((source_session_id.clone(), 0), async {
                crate::ai::tools::enable_tools::set_explicit_enabled_tool_names(vec![
                    "mcp_example_doc_create_from_markdown".to_string(),
                ]);
            })
            .await;
        app.prune_marks.insert("source-call".to_string(), 1);

        try_handle_session_command(&mut app, "/sessions new").unwrap();

        assert!(app.last_skill_bias.is_none());
        assert!(app.forced_skills.is_empty());
        assert!(app.forced_question.is_none());
        assert!(app.attached_image_files.is_empty());
        assert!(app.prune_marks.is_empty());
        assert!(
            app.agent_context
                .as_ref()
                .is_some_and(|ctx| ctx.tools.is_empty())
        );
        crate::ai::driver::runtime_ctx::TURN_IDENTITY
            .scope((source_session_id, 1), async {
                assert!(crate::ai::tools::enable_tools::explicit_enabled_tool_names().is_empty());
            })
            .await;
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn bare_session_prints_current_session_id() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);

        assert_eq!(render_current_session_id(&app), app.session_id);
        assert_eq!(render_current_session_id(&app), "sess-old");
        // Bare `/session` and `/session id` are consumed as local commands
        // (never passed through to the model)...
        assert!(try_handle_session_command(&mut app, "/session").unwrap());
        assert!(try_handle_session_command(&mut app, "/session id").unwrap());
        // ...while `/ss`, `/sessions`, and existing subcommands keep working.
        assert!(try_handle_session_command(&mut app, "/ss").unwrap());
        assert!(try_handle_session_command(&mut app, "/sessions current").unwrap());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sessions_use_restores_stale_patch_targets_without_cross_session_leakage() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let target_id = "sess-target";
        let target_path = store.session_history_file(target_id);
        let mut target_messages = vec![Message {
            role: "user".to_string(),
            content: Value::String("target session".to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        for index in 0..5 {
            let id = format!("call_{index}");
            target_messages.push(Message {
                role: "assistant".to_string(),
                content: Value::String(String::new()),
                tool_calls: Some(vec![ToolCall {
                    id: id.clone(),
                    tool_type: "function".to_string(),
                    function: FunctionCall {
                        name: "execute_command".to_string(),
                        arguments: "{}".to_string(),
                    },
                }]),
                tool_call_id: None,
                reasoning_content: None,
            });
            target_messages.push(Message {
                role: "tool".to_string(),
                content: Value::String("target result\n".repeat(1_000)),
                tool_calls: None,
                tool_call_id: Some(id),
                reasoning_content: None,
            });
        }
        append_history_messages(&target_path, &target_messages).unwrap();
        write_llm_prune_marks_sqlite(
            &target_path,
            &[("call_0".to_string(), 2_u8)].into_iter().collect(),
        )
        .unwrap();
        let target = PathBuf::from("/tmp/target-session.rs");
        write_stale_patch_targets_sqlite(
            &target_path,
            &rustc_hash::FxHashSet::from_iter([target.clone()]),
        )
        .unwrap();
        app.stale_patch_targets
            .insert(PathBuf::from("/tmp/source-session.rs"));
        app.prune_marks.insert("source-call".to_string(), 1);

        try_handle_session_command(&mut app, "/sessions use sess-target").unwrap();

        assert_eq!(
            app.stale_patch_targets,
            rustc_hash::FxHashSet::from_iter([target])
        );
        assert_eq!(app.prune_marks.get("call_0"), Some(&2));
        assert!(!app.prune_marks.contains_key("source-call"));

        try_handle_session_command(&mut app, "/sessions new").unwrap();
        assert!(
            app.stale_patch_targets.is_empty(),
            "a brand-new session must not inherit the previous session ledger"
        );
        assert!(app.prune_marks.is_empty());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restore_session_state_restores_only_active_prune_marks() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let session_id = app.session_id.clone();
        let path = store.session_history_file(&session_id);
        let mut messages = Vec::new();
        for index in 0..5 {
            let id = format!("call_{index}");
            messages.push(Message {
                role: "assistant".to_string(),
                content: Value::String(String::new()),
                tool_calls: Some(vec![ToolCall {
                    id: id.clone(),
                    tool_type: "function".to_string(),
                    function: FunctionCall {
                        name: "execute_command".to_string(),
                        arguments: "{}".to_string(),
                    },
                }]),
                tool_call_id: None,
                reasoning_content: None,
            });
            messages.push(Message {
                role: "tool".to_string(),
                content: Value::String("result\n".repeat(1_000)),
                tool_calls: None,
                tool_call_id: Some(id),
                reasoning_content: None,
            });
        }
        append_history_messages(&path, &messages).unwrap();
        let persisted = [
            ("call_0".to_string(), 1_u8),
            ("missing".to_string(), 2_u8),
            // The most recent four groups are protected; restored state must not
            // carry the old counters.
            ("call_4".to_string(), 2_u8),
        ]
        .into_iter()
        .collect();
        write_llm_prune_marks_sqlite(&path, &persisted).unwrap();

        restore_session_local_runtime_state(&mut app).unwrap();

        assert_eq!(app.prune_marks.len(), 1);
        assert_eq!(app.prune_marks.get("call_0"), Some(&1));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restore_session_state_records_the_terminal_cwd_only_once_history_exists() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let session_id = app.session_id.clone();

        // A fresh session has no history file and must not be materialized just
        // to record where the terminal would have run.
        restore_session_local_runtime_state(&mut app).unwrap();
        assert!(!app.session_history_file.exists());
        assert_eq!(store.read_session_cwd(&session_id).unwrap(), None);

        append_history_messages(
            &app.session_history_file,
            &[Message {
                role: "user".to_string(),
                content: serde_json::json!("hello"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        restore_session_local_runtime_state(&mut app).unwrap();
        assert_eq!(
            store.read_session_cwd(&session_id).unwrap(),
            Some(crate::ai::driver::runtime_ctx::effective_cwd().unwrap())
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn persist_and_restore_session_runtime_state_roundtrip() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let session_id = app.session_id.clone();

        // A fresh session carries no stored picks yet.
        restore_session_local_runtime_state(&mut app).unwrap();
        assert_eq!(
            store.read_session_serve_config(&session_id).unwrap(),
            SessionServeConfig::default()
        );

        // Simulate `/model deepseek-v3`, `/effort high`, `/agent helper`.
        app.current_model = "deepseek-v3".to_string();
        app.current_agent = "helper".to_string();
        app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
        app.session_default_subagent_backend =
            crate::ai::tools::task_tools::SubagentBackend::TraeCli;
        app.session_default_subagent_worker_models
            .insert("traecli".to_string(), "GPT-6.1-Sol".to_string());
        app.session_default_skills = vec!["agent-team".to_string()];
        super::persist_session_runtime_state(&app);

        let stored = store.read_session_serve_config(&session_id).unwrap();
        assert_eq!(stored.model.as_deref(), Some("deepseek-v3"));
        assert_eq!(stored.agent.as_deref(), Some("helper"));
        assert_eq!(stored.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(stored.subagent_backend.as_deref(), Some("traecli"));
        assert_eq!(
            stored.worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI),
            Some("GPT-6.1-Sol")
        );
        assert_eq!(stored.default_skills, ["agent-team"]);

        // Reopening the session (`a -ss <id>`) restores the picks.
        let mut reopened = test_app(&root);
        restore_session_local_runtime_state(&mut reopened).unwrap();
        assert_eq!(reopened.current_model, "deepseek-v3");
        assert_eq!(reopened.current_agent, "helper");
        assert_eq!(
            reopened.cli.reasoning_effort_override,
            Some(Some(ReasoningEffort::High))
        );
        assert_eq!(
            reopened.session_default_subagent_backend,
            crate::ai::tools::task_tools::SubagentBackend::TraeCli
        );
        assert_eq!(
            reopened.worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI),
            Some("GPT-6.1-Sol")
        );
        assert_eq!(reopened.session_default_skills, ["agent-team"]);

        super::super::use_backend::try_handle_use_command(&mut reopened, "/use kernel").unwrap();
        let stored = store.read_session_serve_config(&session_id).unwrap();
        assert_eq!(stored.subagent_backend.as_deref(), Some("kernel"));
        assert_eq!(stored.default_skills, ["agent-team"]);
        assert_eq!(
            stored.worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI),
            Some("GPT-6.1-Sol")
        );
        restore_session_local_runtime_state(&mut reopened).unwrap();
        assert_eq!(
            reopened.session_default_subagent_backend,
            crate::ai::tools::task_tools::SubagentBackend::Kernel
        );
        assert_eq!(reopened.session_default_skills, ["agent-team"]);
        super::super::use_backend::try_handle_reset_command(&mut reopened, "/reset").unwrap();
        let stored = store.read_session_serve_config(&session_id).unwrap();
        assert_eq!(stored.subagent_backend, None);
        assert!(
            stored
                .worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI)
                .is_none()
        );
        assert!(stored.default_skills.is_empty());
        restore_session_local_runtime_state(&mut reopened).unwrap();
        assert_eq!(
            reopened.session_default_subagent_backend,
            crate::ai::tools::task_tools::BackendId::KERNEL
        );
        assert!(
            reopened
                .worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI)
                .is_none()
        );
        assert!(reopened.session_default_skills.is_empty());
        assert_eq!(reopened.current_model, "deepseek-v3");
        assert_eq!(reopened.current_agent, "helper");
        assert_eq!(
            reopened.cli.reasoning_effort_override,
            Some(Some(ReasoningEffort::High))
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn skills_pin_handler_persists_session_defaults_on_reopen() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let manifest = crate::ai::skills::parse_skill_front_matter(
            "---\nname: code\nversion: 1.0.0\n---\nCoding workflow.\n",
        )
        .unwrap();
        let mut manifests = Arc::new(vec![manifest]);
        assert!(
            super::super::skills::try_handle_skills_command(
                &mut app,
                "/skills pin CODE code missing",
                &mut manifests,
            )
            .unwrap()
        );
        assert_eq!(app.session_default_skills, ["code"]);
        assert_eq!(app.forced_skills, ["example-upload-md"]);
        let stored = store.read_session_serve_config(&app.session_id).unwrap();
        assert_eq!(stored.default_skills, ["code"]);

        // No-op commands must not persist unrelated in-memory runtime picks.
        app.current_model = "unsaved-model".to_string();
        for command in [
            "/skills pin CODE",
            "/skills pin missing",
            "/skills pin",
            "/skills unpin missing",
            "/skills unpin agent-team",
            "/skills unpin",
            "/skills list",
            "/skills current",
        ] {
            assert!(
                super::super::skills::try_handle_skills_command(&mut app, command, &mut manifests,)
                    .unwrap()
            );
            assert_eq!(
                store.read_session_serve_config(&app.session_id).unwrap(),
                stored
            );
        }

        let mut reopened = test_app(&root);
        restore_session_local_runtime_state(&mut reopened).unwrap();
        assert_eq!(reopened.session_default_skills, ["code"]);
        assert_ne!(reopened.current_model, "unsaved-model");
        assert!(
            super::super::skills::try_handle_skills_command(
                &mut reopened,
                "/skills unpin CoDe",
                &mut manifests,
            )
            .unwrap()
        );
        assert!(
            store
                .read_session_serve_config(&app.session_id)
                .unwrap()
                .default_skills
                .is_empty()
        );
        restore_session_local_runtime_state(&mut reopened).unwrap();
        assert!(reopened.session_default_skills.is_empty());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn session_config_subagent_backends_roundtrip_canonical_ids_and_legacy_defaults() {
        use crate::ai::tools::task_tools::BackendId;

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());

        let kernel_model = crate::ai::model_names::all()
            .last()
            .map(|model| model.name.as_str())
            .expect("model registry must define at least one model");
        for backend in [BackendId::KERNEL, BackendId::TRAECLI, BackendId::CODEX] {
            let command = format!("/use {}", backend.as_str());
            assert!(super::super::use_backend::try_handle_use_command(&mut app, &command).unwrap());
            let stored = store.read_session_serve_config(&app.session_id).unwrap();
            assert_eq!(stored.subagent_backend.as_deref(), Some(backend.as_str()));

            // Kernel and worker models persist in independent slots.
            let kernel_slot = backend == BackendId::KERNEL;
            let model = match backend {
                BackendId::KERNEL => kernel_model,
                BackendId::TRAECLI => "traecli-worker-model",
                _ => "codex-worker-model",
            };
            let with_model = format!("/use {} {model}", backend.as_str());
            assert!(
                super::super::use_backend::try_handle_use_command(&mut app, &with_model).unwrap()
            );
            let stored = store.read_session_serve_config(&app.session_id).unwrap();
            if kernel_slot {
                assert_eq!(stored.subagent_kernel_model.as_deref(), Some(model));
                assert!(
                    stored
                        .worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI)
                        .is_none()
                );
            } else {
                assert_eq!(stored.worker_model(backend), Some(model));
                assert_eq!(stored.subagent_kernel_model.as_deref(), Some(kernel_model));
            }

            let mut reopened = test_app(&root);
            reopened.session_default_subagent_backend = if backend == BackendId::KERNEL {
                BackendId::TRAECLI
            } else {
                BackendId::KERNEL
            };
            restore_session_local_runtime_state(&mut reopened).unwrap();
            assert_eq!(reopened.session_default_subagent_backend, backend);
            if kernel_slot {
                assert_eq!(
                    reopened.session_default_kernel_subagent_model.as_deref(),
                    Some(model)
                );
                assert!(
                    reopened
                        .worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI)
                        .is_none()
                );
            } else {
                assert_eq!(reopened.worker_model(backend), Some(model));
                assert_eq!(
                    reopened.session_default_kernel_subagent_model.as_deref(),
                    Some(kernel_model)
                );
            }
            if backend == BackendId::CODEX {
                assert_eq!(
                    reopened.worker_model(BackendId::TRAECLI),
                    Some("traecli-worker-model")
                );
            }
        }

        for legacy_backend in [None, Some("")] {
            let config = SessionServeConfig {
                subagent_backend: legacy_backend.map(str::to_string),
                ..Default::default()
            };
            store
                .write_session_serve_config(&app.session_id, &config)
                .unwrap();
            let persisted = store.read_session_serve_config(&app.session_id).unwrap();
            assert_eq!(persisted.subagent_backend, None);
            restore_session_local_runtime_state(&mut app).unwrap();
            assert_eq!(app.session_default_subagent_backend, BackendId::KERNEL);
            assert_eq!(
                store.read_session_serve_config(&app.session_id).unwrap(),
                persisted
            );
        }

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restore_session_runtime_state_without_use_keys_loads_defaults() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        // Simulate a legacy session containing only the older backend key.
        store
            .write_session_serve_config(
                &app.session_id,
                &SessionServeConfig {
                    subagent_backend: Some("traecli".to_string()),
                    ..Default::default()
                },
            )
            .unwrap();
        app.session_default_subagent_worker_models
            .insert("traecli".to_string(), "stale-model".to_string());
        app.session_default_skills = vec!["agent-team".to_string()];
        restore_session_local_runtime_state(&mut app).unwrap();
        assert_eq!(
            app.session_default_subagent_backend,
            crate::ai::tools::task_tools::SubagentBackend::TraeCli
        );
        assert!(
            app.worker_model(crate::ai::tools::task_tools::BackendId::TRAECLI)
                .is_none()
        );
        assert!(app.session_default_skills.is_empty());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restore_session_runtime_state_keeps_explicit_cli_flags() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);

        app.current_model = "stored-model".to_string();
        app.current_agent = "stored-agent".to_string();
        app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::Medium));
        super::persist_session_runtime_state(&app);

        // Reopen with explicit CLI flags: they win over the stored picks.
        let mut reopened = test_app(&root);
        // `App::new` seeds `current_model`/`current_agent` from the CLI flags
        // (`models::initial_model(&cli)`, `cli.agent` preset) before the
        // startup restore runs; mirror that here.
        reopened.cli.model = Some("cli-model".to_string());
        reopened.current_model = "cli-model".to_string();
        reopened.cli.agent = Some("cli-agent".to_string());
        reopened.current_agent = "cli-agent".to_string();
        reopened.cli.reasoning_effort_override = Some(None);
        restore_session_local_runtime_state(&mut reopened).unwrap();
        assert_eq!(reopened.current_model, "cli-model");
        assert_eq!(reopened.current_agent, "cli-agent");
        assert_eq!(reopened.cli.reasoning_effort_override, Some(None));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn sessions_use_migrates_legacy_stale_patch_state_from_messages() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let target_id = "legacy-stale";
        let target_path = store.session_history_file(target_id);
        let patch_path = PathBuf::from("/tmp/legacy-stale.rs");
        append_history_messages(
            &target_path,
            &[
                Message {
                    role: "assistant".to_string(),
                    content: Value::String(String::new()),
                    tool_calls: Some(vec![ToolCall {
                        id: "legacy-patch".to_string(),
                        tool_type: "function".to_string(),
                        function: FunctionCall {
                            name: "apply_patch".to_string(),
                            arguments: serde_json::json!({
                                "file_path": patch_path,
                                "patch": "@@\n-old\n+new",
                            })
                            .to_string(),
                        },
                    }]),
                    tool_call_id: None,
                    reasoning_content: None,
                },
                Message {
                    role: "tool".to_string(),
                    content: Value::String(
                        "Error: apply_patch failed: ambiguous patch: hunk context matches 2 locations."
                            .to_string(),
                    ),
                    tool_calls: None,
                    tool_call_id: Some("legacy-patch".to_string()),
                    reasoning_content: None,
                },
            ],
        )
        .unwrap();
        assert_eq!(read_stale_patch_targets_sqlite(&target_path).unwrap(), None);

        try_handle_session_command(&mut app, "/sessions use legacy-stale").unwrap();

        assert!(app.stale_patch_targets.contains(&patch_path));
        assert!(
            read_stale_patch_targets_sqlite(&target_path)
                .unwrap()
                .is_some_and(|targets| targets.contains(&patch_path)),
            "legacy replay must be persisted so later compression cannot erase it"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sessions_branch_also_clears_stale_skill_bias_and_explicit_tools() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let src_path = store.session_history_file(&app.session_id);
        append_history_messages(
            &src_path,
            &[
                Message {
                    role: "user".to_string(),
                    content: Value::String("u0".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
                Message {
                    role: "assistant".to_string(),
                    content: Value::String("a0".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
            ],
        )
        .unwrap();
        let source_session_id = app.session_id.clone();
        crate::ai::driver::runtime_ctx::TURN_IDENTITY
            .scope((source_session_id.clone(), 0), async {
                crate::ai::tools::enable_tools::set_explicit_enabled_tool_names(vec![
                    "mcp_example_doc_create_from_markdown".to_string(),
                ]);
            })
            .await;

        try_handle_session_command(&mut app, "/sessions branch 1").unwrap();

        assert!(app.last_skill_bias.is_none());
        assert!(app.forced_skills.is_empty());
        assert!(app.forced_question.is_none());
        crate::ai::driver::runtime_ctx::TURN_IDENTITY
            .scope((source_session_id, 1), async {
                assert!(crate::ai::tools::enable_tools::explicit_enabled_tool_names().is_empty());
            })
            .await;
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn sessions_suspend_persists_entry_and_requests_shutdown() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let suspended_root = root.join("suspended");
        unsafe {
            std::env::set_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR", &suspended_root);
            std::env::set_var("TERM_SESSION_ID", "term-123");
        }

        let mut app = test_app(&root);
        // Write one user message to make the session non-empty (otherwise the
        // empty-session protection rejects the suspension, because the main loop
        // deletes empty sessions on exit, leaving a dangling binding).
        let store = SessionStore::new(app.config.history_file.as_path());
        let path = store.session_history_file(&app.session_id);
        append_history_messages(
            &path,
            &[Message {
                role: "user".to_string(),
                content: Value::String("hello".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        try_handle_session_command(&mut app, "/sessions suspend").unwrap();

        assert!(app.shutdown.load(Ordering::Relaxed));
        let entry = SuspendedSessionStore::new()
            .take_for_terminal_key("terminal:term-123")
            .unwrap()
            .expect("suspended session entry should exist");
        assert_eq!(entry.session_id, app.session_id);
        assert_eq!(entry.history_file, app.config.history_file);
        assert_eq!(entry.persona_id, app.active_persona.id);

        unsafe {
            std::env::remove_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR");
            std::env::remove_var("TERM_SESSION_ID");
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn bg_on_empty_session_does_not_write_dangling_binding() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let suspended_root = root.join("suspended");
        unsafe {
            std::env::set_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR", &suspended_root);
            std::env::set_var("TERM_SESSION_ID", "term-empty");
        }

        let mut app = test_app(&root);
        // No user message written; the session is empty.
        try_handle_session_command(&mut app, "/bg").unwrap();

        // Still request exit, but must not leave a suspension binding (it would
        // dangle after the main loop deletes the empty session).
        assert!(app.shutdown.load(Ordering::Relaxed));
        let entries = SuspendedSessionStore::new()
            .peek_entries_for_terminal_key("terminal:term-empty")
            .unwrap();
        assert!(
            entries.is_empty(),
            "empty session must not be suspended, got {entries:?}"
        );

        unsafe {
            std::env::remove_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR");
            std::env::remove_var("TERM_SESSION_ID");
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn sessions_bound_lists_current_terminal_entries_without_consuming_them() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let suspended_root = root.join("suspended");
        unsafe {
            std::env::set_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR", &suspended_root);
            std::env::set_var("TERM_SESSION_ID", "term-bound");
        }

        let mut app = test_app(&root);
        let other_history = root.join("other.sqlite");
        SuspendedSessionStore::new()
            .save_for_terminal_key(
                "terminal:term-bound",
                &app.session_id,
                &app.config.history_file,
                &app.active_persona.id,
                "test-model",
            )
            .unwrap();
        SuspendedSessionStore::new()
            .save_for_terminal_key(
                "terminal:term-bound",
                "sess-2",
                &other_history,
                "reviewer",
                "other-model",
            )
            .unwrap();

        assert!(try_handle_session_command(&mut app, "/sessions bound").unwrap());

        let entries = SuspendedSessionStore::new()
            .peek_entries_for_terminal_key("terminal:term-bound")
            .unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].session_id, "sess-2");
        assert_eq!(entries[1].session_id, app.session_id);

        unsafe {
            std::env::remove_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR");
            std::env::remove_var("TERM_SESSION_ID");
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn export_import_archive_roundtrip_preserves_messages() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());

        let src_path = store.session_history_file(&app.session_id);
        let original_messages = [
            Message {
                role: "user".to_string(),
                content: Value::String("hello world".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".to_string(),
                content: Value::String("hi there".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        append_history_messages(&src_path, &original_messages).unwrap();

        let archive_path = root.join("export.zip");
        store
            .export_session_archive(&app.session_id, &archive_path)
            .expect("export should succeed");
        assert!(archive_path.exists(), "archive file should exist");

        let dst_id = "imported-session".to_string();
        let result = store.import_session_archive(&archive_path, &dst_id);
        assert!(result.is_ok(), "import should succeed: {:?}", result.err());

        let imported_messages = store.read_all_messages(&dst_id).unwrap();
        assert_eq!(imported_messages.len(), original_messages.len());
        assert_eq!(imported_messages[0].role, "user");
        assert_eq!(
            imported_messages[0].content,
            Value::String("hello world".to_string())
        );
        assert_eq!(imported_messages[1].role, "assistant");
        assert_eq!(
            imported_messages[1].content,
            Value::String("hi there".to_string())
        );

        let _ = fs::remove_dir_all(root);
    }

    /// The command surface must pair `export` with `import` (one zip moves in
    /// both directions) while Markdown stays on its own subcommand.
    #[test]
    fn sessions_export_and_import_move_one_zip_while_markdown_stays_separate() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let src_id = app.session_id.clone();
        append_history_messages(
            &store.session_history_file(&src_id),
            &[Message {
                role: "user".to_string(),
                content: Value::String("roundtrip payload".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        let zip_path = root.join("session-roundtrip.zip");
        assert!(
            try_handle_session_command(
                &mut app,
                &format!("/sessions export {src_id} {}", zip_path.display())
            )
            .unwrap()
        );
        let zip_bytes = fs::read(&zip_path).expect("export must write the zip");
        assert_eq!(
            &zip_bytes[..2],
            b"PK",
            "export must produce a zip container"
        );

        let markdown_path = root.join("session-roundtrip.md");
        assert!(
            try_handle_session_command(
                &mut app,
                &format!("/sessions markdown {src_id} {}", markdown_path.display())
            )
            .unwrap()
        );
        let markdown = fs::read_to_string(&markdown_path).expect("markdown export must write");
        assert!(markdown.contains("roundtrip payload"));

        let dst_id = "imported-from-export";
        assert!(
            try_handle_session_command(
                &mut app,
                &format!("/sessions import {} as={dst_id}", zip_path.display())
            )
            .unwrap()
        );
        assert_eq!(
            app.session_id, dst_id,
            "import switches to the restored session"
        );
        let restored = store.read_all_messages(dst_id).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(
            restored[0].content,
            Value::String("roundtrip payload".to_string())
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn top_level_export_args_only_treat_zip_paths_as_output() {
        assert_eq!(top_level_export_args(None, None), ("current", None));
        assert_eq!(
            top_level_export_args(Some("notes/session.zip"), None),
            ("current", Some("notes/session.zip"))
        );
        for selector in [
            "current",
            "last",
            "session-id",
            "session.with.dots",
            "session.ZIP",
            "notes/session",
        ] {
            assert_eq!(
                top_level_export_args(Some(selector), Some("out.zip")),
                (selector, Some("out.zip"))
            );
        }
    }

    #[test]
    fn top_level_export_and_import_move_one_zip_while_export_md_stays_separate() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        struct CwdGuard(PathBuf);
        impl Drop for CwdGuard {
            fn drop(&mut self) {
                std::env::set_current_dir(&self.0).unwrap();
            }
        }
        let cwd_guard = CwdGuard(std::env::current_dir().unwrap());
        std::env::set_current_dir(&root).unwrap();

        let store = SessionStore::new(app.config.history_file.as_path());
        let src_id = app.session_id.clone();
        let conclusion = "## Latest conclusion\n\nPreserve **Markdown** and the full body.\n";
        let original = ["current-session question", "earlier conclusion", conclusion]
            .into_iter()
            .enumerate()
            .map(|(index, content)| Message {
                role: if index == 0 { "user" } else { "assistant" }.to_string(),
                content: Value::String(content.to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            })
            .collect::<Vec<_>>();
        append_history_messages(&app.session_history_file, &original).unwrap();
        let other_id = "named-export-source";
        append_history_messages(
            &store.session_history_file(other_id),
            &[Message {
                role: "user".to_string(),
                content: Value::String("named-session payload".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        let default_zip = root.join("session_export.zip");
        for command in ["/export", ":export"] {
            assert!(super::super::try_handle_local_command(&mut app, command).unwrap());
            assert!(fs::read(&default_zip).unwrap().starts_with(b"PK"));
            assert!(!root.join("_summary.md").exists());
            assert!(!super::super::try_handle_export_markdown_command(&mut app, command).unwrap());
        }
        for (command, filename) in [("/export", "slash.zip"), (":export", "colon.zip")] {
            let path = root.join(filename);
            assert!(
                super::super::try_handle_local_command(
                    &mut app,
                    &format!("{command} {}", path.display())
                )
                .unwrap()
            );
            assert!(fs::read(path).unwrap().starts_with(b"PK"));
        }
        for (command, selector, filename) in [
            ("/export", "current", "selected-current.zip"),
            (":export", src_id.as_str(), "selected-id.zip"),
            ("/export", other_id, "selected-other.zip"),
            (":export", "last", "selected-last.zip"),
        ] {
            let path = root.join(filename);
            assert!(
                super::super::try_handle_local_command(
                    &mut app,
                    &format!("{command} {selector} {}", path.display())
                )
                .unwrap()
            );
            assert!(fs::read(path).unwrap().starts_with(b"PK"));
        }

        for (command, archive, destination) in [
            ("/import", &default_zip, "imported-current-slash"),
            (
                ":import",
                &root.join("selected-id.zip"),
                "imported-current-colon",
            ),
        ] {
            assert!(
                super::super::try_handle_local_command(
                    &mut app,
                    &format!("{command} {} as={destination}", archive.display())
                )
                .unwrap()
            );
            assert_eq!(app.session_id, destination);
            assert_eq!(
                app.session_history_file,
                store.session_history_file(destination)
            );
            let restored = store.read_all_messages(destination).unwrap();
            assert_eq!(
                restored
                    .iter()
                    .map(|message| &message.content)
                    .collect::<Vec<_>>(),
                original
                    .iter()
                    .map(|message| &message.content)
                    .collect::<Vec<_>>()
            );
        }
        let selected_other = root.join("selected-other.zip");
        assert!(
            super::super::try_handle_local_command(
                &mut app,
                &format!(":import {} as=imported-other", selected_other.display())
            )
            .unwrap()
        );
        assert_eq!(app.session_id, "imported-other");
        assert_eq!(
            store.read_all_messages("imported-other").unwrap()[0].content,
            Value::String("named-session payload".to_string())
        );
        let shorthand_zip = root.join("slash.zip");
        assert!(
            super::super::try_handle_local_command(
                &mut app,
                &format!("/import {}", shorthand_zip.display())
            )
            .unwrap()
        );
        assert_ne!(app.session_id, "imported-other");
        assert_eq!(
            store.read_all_messages(&app.session_id).unwrap().len(),
            original.len()
        );
        for command in ["/import", ":import"] {
            let current_id = app.session_id.clone();
            assert!(super::super::try_handle_local_command(&mut app, command).unwrap());
            assert_eq!(app.session_id, current_id);
        }

        assert!(!try_handle_session_command(&mut app, "/export-md").unwrap());
        assert!(super::super::try_handle_local_command(&mut app, "/export-md").unwrap());
        assert_eq!(
            fs::read_to_string(root.join("_summary.md")).unwrap(),
            conclusion
        );
        let markdown_path = root.join("last-conclusion.md");
        assert!(
            super::super::try_handle_local_command(
                &mut app,
                &format!(":export-md {}", markdown_path.display())
            )
            .unwrap()
        );
        assert_eq!(fs::read_to_string(markdown_path).unwrap(), conclusion);
        assert!(fs::read(default_zip).unwrap().starts_with(b"PK"));

        drop(cwd_guard);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sessions_branch_retains_complete_user_turns() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let source = store.session_history_file(&app.session_id);
        let message = |role: &str, content: &str| Message {
            role: role.to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_messages(
            &source,
            &[
                message("user", "first request"),
                message("assistant", "tool call"),
                message("tool", "tool result"),
                message("assistant", "first answer"),
                message("user", "second request"),
                message("assistant", "second answer"),
            ],
        )
        .unwrap();

        try_handle_session_command(&mut app, "/sessions branch 1 as=turn-one").unwrap();

        let branched = store.read_all_messages("turn-one").unwrap();
        assert_eq!(branched.len(), 4);
        assert_eq!(branched[0].role, "user");
        assert_eq!(branched[1].role, "assistant");
        assert_eq!(branched[2].role, "tool");
        assert_eq!(branched[3].role, "assistant");

        let _ = fs::remove_dir_all(root);
    }

    fn make_session_info(id: &str, days_ago: Option<i64>) -> SessionInfo {
        SessionInfo {
            id: id.to_string(),
            modified_local: days_ago.map(|d| Local::now() - Duration::days(d)),
            history_revision: 0,
            size_bytes: 0,
            first_user_prompt: None,
            summary: None,
            marked: false,
            archived: false,
            cwd: None,
        }
    }

    #[test]
    fn select_stale_sessions_filters_by_age_and_keeps_current() {
        let sessions = vec![
            make_session_info("old", Some(40)),
            make_session_info("recent", Some(5)),
            make_session_info("current", Some(40)),
            make_session_info("unknown", None),
            SessionInfo {
                marked: true,
                ..make_session_info("marked-old", Some(40))
            },
            SessionInfo {
                archived: true,
                ..make_session_info("archived-old", Some(40))
            },
        ];
        let cutoff = Local::now() - Duration::days(30);
        let stale = select_stale_sessions(&sessions, "current", cutoff, false);
        let stale_ids: Vec<&str> = stale.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(stale_ids, vec!["old"]);
        // Opting in prunes archived sessions too, while marked/current stay kept.
        let stale = select_stale_sessions(&sessions, "current", cutoff, true);
        let stale_ids: Vec<&str> = stale.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(stale_ids, vec!["old", "archived-old"]);
    }

    fn write_single_user_message(store: &SessionStore, id: &str) {
        append_history_messages(
            &store.session_history_file(id),
            &[Message {
                role: "user".to_string(),
                content: Value::String("hi".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
    }

    #[test]
    fn archive_toggle_blocks_use_until_unarchived() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let id = "arch-target-1";
        write_single_user_message(&store, id);

        // First toggle archives; the flag is visible via both the direct
        // read and the store list.
        assert!(try_handle_session_command(&mut app, "/archive arch-target-1").unwrap());
        assert!(store.read_session_archived(id).unwrap());
        assert!(
            store
                .list_sessions()
                .unwrap()
                .iter()
                .find(|s| s.id == id)
                .is_some_and(|s| s.archived)
        );

        // Attach is refused while archived; the app stays on its session.
        let before = app.session_id.clone();
        assert!(try_handle_session_command(&mut app, "/sessions use arch-target-1").unwrap());
        assert_eq!(app.session_id, before);

        // Toggling again unarchives (no separate unarchive command), and
        // attach works.
        assert!(try_handle_session_command(&mut app, "/archive arch-target-1").unwrap());
        assert!(!store.read_session_archived(id).unwrap());
        assert!(try_handle_session_command(&mut app, "/sessions use arch-target-1").unwrap());
        assert_eq!(app.session_id, id);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn bare_archive_toggles_current_session() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let current = app.session_id.clone();
        write_single_user_message(&store, &current);

        // Bare `/archive` toggles the current session (like `/mark`); the
        // archived list lives under `/ss archive`.
        assert!(try_handle_session_command(&mut app, "/archive").unwrap());
        assert!(store.read_session_archived(&current).unwrap());
        assert!(try_handle_session_command(&mut app, "/archive").unwrap());
        assert!(!store.read_session_archived(&current).unwrap());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn bare_archive_works_on_fresh_current_session() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let current = app.session_id.clone();
        // No message written: the fresh current session has no record yet.

        assert!(!store.session_exists(&current).unwrap());
        assert!(try_handle_session_command(&mut app, "/archive").unwrap());
        assert!(store.read_session_archived(&current).unwrap());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn fork_of_archived_session_starts_unarchived() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        write_single_user_message(&store, "arch-src-1");
        store.write_session_archived("arch-src-1", true).unwrap();

        store.fork_session("arch-src-1", "arch-fork-1").unwrap();

        // The source stays archived; the new branch is active work.
        assert!(store.read_session_archived("arch-src-1").unwrap());
        assert!(!store.read_session_archived("arch-fork-1").unwrap());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn select_sessions_with_prefix_matches_only_prefixed_ids() {
        let sessions = vec![
            make_session_info("prompt-eval-20260924-154942-a", None),
            make_session_info("prompt-eval-20260924-154942-b", None),
            make_session_info("prompt-eval-20260924-154943", None),
            make_session_info("other-prefix", None),
            make_session_info("prompt-eval", None),
        ];
        let matched: Vec<&str> =
            select_sessions_with_prefix(&sessions, "prompt-eval-20260924-154942")
                .iter()
                .map(|s| s.id.as_str())
                .collect();
        assert_eq!(
            matched,
            vec![
                "prompt-eval-20260924-154942-a",
                "prompt-eval-20260924-154942-b"
            ]
        );
        // A shorter prefix matches every id sharing that start, including the
        // prefix itself.
        let broad: Vec<&str> = select_sessions_with_prefix(&sessions, "prompt-eval")
            .iter()
            .map(|s| s.id.as_str())
            .collect();
        assert_eq!(
            broad,
            vec![
                "prompt-eval-20260924-154942-a",
                "prompt-eval-20260924-154942-b",
                "prompt-eval-20260924-154943",
                "prompt-eval",
            ]
        );
    }

    #[test]
    fn delete_one_session_removes_session_and_suspended_binding() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let suspended_root = root.join("suspended");
        unsafe {
            std::env::set_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR", &suspended_root);
            std::env::set_var("TERM_SESSION_ID", "term-delete");
        }

        let app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let id = "prefix-eval-12345";
        let path = store.session_history_file(id);
        append_history_messages(
            &path,
            &[Message {
                role: "user".to_string(),
                content: Value::String("hi".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        SuspendedSessionStore::new()
            .save_for_terminal_key(
                "terminal:term-delete",
                id,
                &app.config.history_file,
                &app.active_persona.id,
                "test-model",
            )
            .unwrap();
        assert!(path.exists());

        // Deleting an existing session returns true and removes the artifacts.
        assert!(delete_one_session(&store, id).unwrap());
        assert!(!path.exists());
        // The dangling suspended binding is dropped together with the session.
        let entries = SuspendedSessionStore::new()
            .peek_entries_for_terminal_key("terminal:term-delete")
            .unwrap();
        assert!(
            entries.is_empty(),
            "deleted session must not leave a dangling binding, got {entries:?}"
        );

        // Deleting a session that is already gone returns false, not an error.
        assert!(!delete_one_session(&store, id).unwrap());

        unsafe {
            std::env::remove_var("RUST_TOOLS_SUSPENDED_SESSIONS_DIR");
            std::env::remove_var("TERM_SESSION_ID");
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn delete_by_prefix_rejects_invalid_input_before_confirmation() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let kept = "prompt-eval-20260924-154942-a";
        append_history_messages(
            &store.session_history_file(kept),
            &[Message {
                role: "user".to_string(),
                content: Value::String("keep me".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        // All these must stop before the interactive confirmation (which would
        // block on stdin in tests) and delete nothing: a flag without a prefix,
        // a prefix with characters outside the session-id charset, and more
        // than one prefix value.
        for input in [
            "/sessions delete --prefix",
            "/sessions delete prompt/with-slash --prefix",
            "/sessions delete a b --prefix",
            "/sessions delete --prefix a b",
        ] {
            let handled = try_handle_session_command(&mut app, input)
                .expect("prefix-delete handler must not error on invalid input");
            assert!(
                handled,
                "delete should consume the command for input '{input}'"
            );
            assert!(
                store.session_exists(kept).unwrap(),
                "invalid input '{input}' must not delete the session"
            );
        }

        // A prefix matching no session returns before prompting too.
        let handled = try_handle_session_command(&mut app, "/sessions delete nomatch-xyz --prefix")
            .expect("no-match prefix delete must not error");
        assert!(handled);
        assert!(store.session_exists(kept).unwrap());

        let _ = fs::remove_dir_all(root);
    }

    /// Backdate durable activity metadata and file mtime to simulate N days of inactivity.
    fn set_session_activity_days_ago(path: &std::path::Path, days: i64) {
        let activity_unix_ms = (Local::now() - Duration::days(days)).timestamp_millis();
        rusqlite::Connection::open(path)
            .unwrap()
            .execute(
                "INSERT INTO meta(key, value) VALUES('last_activity_unix_ms', ?1) \
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                rusqlite::params![activity_unix_ms.to_string()],
            )
            .unwrap();
        use std::time::Duration as StdDuration;
        let time = std::time::SystemTime::now() - StdDuration::from_secs((days as u64) * 86400);
        let times = std::fs::FileTimes::new().set_modified(time);
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_times(times)
            .unwrap();
    }

    #[test]
    fn prune_selects_and_deletes_only_old_disk_sessions() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());

        // Three sessions: two old (>30 days), one new (just written).
        for id in ["sess-old-a", "sess-old-b", "sess-fresh"] {
            let path = store.session_history_file(id);
            append_history_messages(
                &path,
                &[Message {
                    role: "user".to_string(),
                    content: Value::String(format!("hi {id}")),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                }],
            )
            .unwrap();
        }
        set_session_activity_days_ago(&store.session_history_file("sess-old-a"), 40);
        set_session_activity_days_ago(&store.session_history_file("sess-old-b"), 35);

        let cutoff = Local::now() - Duration::days(30);
        let sessions = store.list_sessions().unwrap();
        let stale = select_stale_sessions(&sessions, &app.session_id, cutoff, false);
        let mut stale_ids: Vec<String> = stale.iter().map(|s| s.id.clone()).collect();
        stale_ids.sort();
        assert_eq!(
            stale_ids,
            vec!["sess-old-a".to_string(), "sess-old-b".to_string()]
        );

        // Take the same final recheck + locked-delete path as the handler,
        // omitting only the interactive confirmation and PID scan.
        for s in &stale {
            assert_eq!(
                store
                    .delete_session_if_unchanged(s, cutoff, || Ok(false))
                    .unwrap(),
                PruneSessionDeleteResult::Deleted
            );
        }
        let mut remaining: Vec<String> = store
            .list_sessions()
            .unwrap()
            .into_iter()
            .map(|s| s.id)
            .collect();
        remaining.sort();
        assert_eq!(remaining, vec!["sess-fresh".to_string()]);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn mark_and_unmark_persist_and_show_in_session_list() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let id = app.session_id.clone();

        // A session is not marked by default.
        assert!(!store.read_session_marked(&id).unwrap());

        assert!(try_handle_session_command(&mut app, "/mark").unwrap());
        assert!(store.read_session_marked(&id).unwrap());
        let listed = store.list_sessions().unwrap();
        assert_eq!(
            listed.iter().find(|s| s.id == id).map(|s| s.marked),
            Some(true)
        );

        assert!(try_handle_session_command(&mut app, "/unmark").unwrap());
        assert!(!store.read_session_marked(&id).unwrap());
        assert_eq!(
            store
                .list_sessions()
                .unwrap()
                .iter()
                .find(|s| s.id == id)
                .map(|s| s.marked),
            Some(false)
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn mark_message_roundtrip_and_unmark_clears_it() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let id = app.session_id.clone();

        // No message by default; bare `/mark` keeps it that way.
        assert_eq!(store.read_session_mark_message(&id).unwrap(), "");
        assert!(try_handle_session_command(&mut app, "/mark").unwrap());
        assert!(store.read_session_marked(&id).unwrap());
        assert_eq!(store.read_session_mark_message(&id).unwrap(), "");
        // Trailing words become the mark message, via both `/mark` and
        // `/sessions mark`.
        assert!(try_handle_session_command(&mut app, "/mark fix login bug").unwrap());
        assert_eq!(
            store.read_session_mark_message(&id).unwrap(),
            "fix login bug"
        );
        assert!(try_handle_session_command(&mut app, "/sessions mark second note").unwrap());
        assert_eq!(store.read_session_mark_message(&id).unwrap(), "second note");
        // The `message` arm resolves selectors and prints without failing:
        // current (marked), unknown id, and unmarked sessions.
        assert!(try_handle_session_command(&mut app, "/sessions message").unwrap());
        assert!(try_handle_session_command(&mut app, "/ss message no-such-session").unwrap());
        // `/unmark` clears both the flag and the message.
        assert!(try_handle_session_command(&mut app, "/unmark").unwrap());
        assert!(!store.read_session_marked(&id).unwrap());
        assert_eq!(store.read_session_mark_message(&id).unwrap(), "");
        assert!(try_handle_session_command(&mut app, "/ss message").unwrap());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn mark_with_target_selector_marks_other_session() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let current = app.session_id.clone();
        let target = "sess-target";
        append_history_messages(
            &store.session_history_file(target),
            &[Message {
                role: "user".to_string(),
                content: Value::String("hello".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        // `/ss mark <id> <message>` marks the target, not the current
        // session: this is the one-shot `a /ss mark <id> ...` path, where
        // the current auto session is deleted on exit.
        assert!(try_handle_session_command(&mut app, "/ss mark sess-target target note").unwrap());
        assert!(store.read_session_marked(target).unwrap());
        assert_eq!(
            store.read_session_mark_message(target).unwrap(),
            "target note"
        );
        assert!(!store.read_session_marked(&current).unwrap());

        // An explicit `current` selector targets the current session, while
        // an unknown first word stays a message for it (backward compat).
        assert!(try_handle_session_command(&mut app, "/mark current explicit note").unwrap());
        assert_eq!(
            store.read_session_mark_message(&current).unwrap(),
            "explicit note"
        );
        assert!(try_handle_session_command(&mut app, "/mark stray words here").unwrap());
        assert_eq!(
            store.read_session_mark_message(&current).unwrap(),
            "stray words here"
        );

        // `/unmark <id>` clears the target; bare `/unmark` clears current.
        assert!(try_handle_session_command(&mut app, "/ss unmark sess-target").unwrap());
        assert!(!store.read_session_marked(target).unwrap());
        assert!(try_handle_session_command(&mut app, "/unmark").unwrap());
        assert!(!store.read_session_marked(&current).unwrap());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn mark_escape_hatch_keeps_literal_selector_words_as_messages() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let current = app.session_id.clone();

        // `--` forces the literal-message reading: without it, "last" would
        // be consumed as a target selector and the message never stored.
        assert!(try_handle_session_command(&mut app, "/mark -- last").unwrap());
        assert!(store.read_session_marked(&current).unwrap());
        assert_eq!(store.read_session_mark_message(&current).unwrap(), "last");

        assert!(try_handle_session_command(&mut app, "/mark -- current note").unwrap());
        assert_eq!(
            store.read_session_mark_message(&current).unwrap(),
            "current note"
        );

        // `/unmark --` always clears the current session.
        assert!(try_handle_session_command(&mut app, "/unmark --").unwrap());
        assert!(!store.read_session_marked(&current).unwrap());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn write_session_mark_atomic_roundtrip() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let id = app.session_id.clone();

        // `Set` writes flag and message in the same transaction.
        store
            .write_session_mark(&id, true, MarkMessageUpdate::Set("note"))
            .unwrap();
        assert!(store.read_session_marked(&id).unwrap());
        assert_eq!(store.read_session_mark_message(&id).unwrap(), "note");
        // `Keep` (bare `/mark`) preserves an existing message.
        store
            .write_session_mark(&id, true, MarkMessageUpdate::Keep)
            .unwrap();
        assert_eq!(store.read_session_mark_message(&id).unwrap(), "note");
        // `Clear` (`/unmark`) removes flag and message together.
        store
            .write_session_mark(&id, false, MarkMessageUpdate::Clear)
            .unwrap();
        assert!(!store.read_session_marked(&id).unwrap());
        assert_eq!(store.read_session_mark_message(&id).unwrap(), "");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn prune_keeps_marked_sessions_on_disk() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        for id in ["sess-marked-old", "sess-plain-old"] {
            append_history_messages(
                &store.session_history_file(id),
                &[Message {
                    role: "user".to_string(),
                    content: Value::String(format!("hi {id}")),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                }],
            )
            .unwrap();
        }
        // Marking preserves activity time; backdate both sessions below to verify
        // that pruning keeps stale sessions when they are marked.
        store
            .write_session_mark("sess-marked-old", true, MarkMessageUpdate::Set("keep me"))
            .unwrap();
        set_session_activity_days_ago(&store.session_history_file("sess-marked-old"), 40);
        set_session_activity_days_ago(&store.session_history_file("sess-plain-old"), 40);

        let cutoff = Local::now() - Duration::days(30);
        let sessions = store.list_sessions().unwrap();
        assert!(
            sessions
                .iter()
                .find(|s| s.id == "sess-marked-old")
                .is_some_and(|s| s.marked)
        );
        let stale_ids: Vec<String> =
            select_stale_sessions(&sessions, &app.session_id, cutoff, false)
                .iter()
                .map(|s| s.id.clone())
                .collect();
        assert_eq!(stale_ids, vec!["sess-plain-old".to_string()]);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn prune_rechecks_activity_and_session_state_before_deleting() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let session_id = "sess-racy";
        let path = store.session_history_file(session_id);
        let message = |content: &str| Message {
            role: "user".to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_messages(&path, &[message("old")]).unwrap();
        set_session_activity_days_ago(&path, 40);

        let cutoff = Local::now() - Duration::days(30);
        let sessions = store.list_sessions().unwrap();
        let candidate = sessions.iter().find(|s| s.id == session_id).unwrap();
        assert_eq!(
            store
                .delete_session_if_unchanged(candidate, cutoff, || Ok(true))
                .unwrap(),
            PruneSessionDeleteResult::Active
        );
        assert!(path.exists(), "active session must not be deleted");

        append_history_messages(&path, &[message("new activity")]).unwrap();
        assert_eq!(
            store
                .delete_session_if_unchanged(candidate, cutoff, || Ok(false))
                .unwrap(),
            PruneSessionDeleteResult::NotExpired
        );
        assert!(
            path.exists(),
            "session changed after confirmation must be kept"
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn prune_rejects_out_of_range_days_without_panic() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());

        // Persist two old sessions, to verify out-of-range input rejection
        // deletes nothing.
        for id in ["sess-stale-a", "sess-stale-b"] {
            let path = store.session_history_file(id);
            append_history_messages(
                &path,
                &[Message {
                    role: "user".to_string(),
                    content: Value::String(format!("hi {id}")),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                }],
            )
            .unwrap();
        }
        set_session_activity_days_ago(&store.session_history_file("sess-stale-a"), 40);
        set_session_activity_days_ago(&store.session_history_file("sess-stale-b"), 35);

        // Zero, negatives, values just past the upper bound, and huge values
        // must be rejected before date arithmetic. Subtracting `1e8` days would
        // cross `DateTime`'s lower bound without the guard.
        let over_bound = (MAX_PRUNE_DAYS + 1).to_string();
        let max_i64 = i64::MAX.to_string();
        for bad in [
            "0",
            "-1",
            "100000000",
            over_bound.as_str(),
            max_i64.as_str(),
        ] {
            let handled = try_handle_session_command(&mut app, &format!("/sessions prune {bad}"))
                .expect("prune handler must not error on out-of-range days");
            assert!(
                handled,
                "prune should consume the command for input '{bad}'"
            );
        }

        // Both old sessions still exist: out-of-range input returned before
        // reaching the deletion logic.
        let mut remaining: Vec<String> = store
            .list_sessions()
            .unwrap()
            .into_iter()
            .map(|s| s.id)
            .collect();
        remaining.sort();
        assert_eq!(
            remaining,
            vec!["sess-stale-a".to_string(), "sess-stale-b".to_string()]
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn fork_command_marks_title_and_keeps_original() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let src_path = store.session_history_file(&app.session_id);
        append_history_messages(
            &src_path,
            &[
                Message {
                    role: "user".to_string(),
                    content: Value::String("帮我实现 /fork 功能".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
                Message {
                    role: "assistant".to_string(),
                    content: Value::String("好的，开始实现。".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                },
            ],
        )
        .unwrap();
        // Write a model title to the source session as the base for the fork
        // marker.
        store
            .write_session_title_with_origin(
                &app.session_id,
                "实现fork功能",
                SessionTitleOrigin::Model,
            )
            .unwrap();

        // First fork: the title gains the [fork] marker and we switch to the new
        // session.
        try_handle_session_command(&mut app, "/fork").unwrap();
        let first_fork_id = app.session_id.clone();
        assert_ne!(first_fork_id, "sess-old");
        assert_eq!(
            store.read_session_title(&first_fork_id).unwrap().unwrap(),
            "[fork] 实现fork功能"
        );

        // The original session is kept, not deleted, with its title unchanged.
        assert!(store.session_history_file("sess-old").exists());
        assert_eq!(
            store.read_session_title("sess-old").unwrap().unwrap(),
            "实现fork功能"
        );

        // Fork again on the forked session: the marker depth increments to
        // [fork 2].
        try_handle_session_command(&mut app, "/fork").unwrap();
        assert_ne!(app.session_id, first_fork_id);
        assert_eq!(
            store.read_session_title(&app.session_id).unwrap().unwrap(),
            "[fork 2] 实现fork功能"
        );
        // Both fork branches are kept, not deleted.
        assert!(store.session_history_file(&first_fork_id).exists());
        assert!(store.session_history_file("sess-old").exists());

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn fork_command_uses_positional_foreign_source_and_switches_destination() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let root = test_history_root();
        let mut app = test_app(&root);
        let store = SessionStore::new(app.config.history_file.as_path());
        let original_session = app.session_id.clone();
        let foreign_source = "sess-foreign";

        append_history_messages(
            &store.session_history_file(&app.session_id),
            &[Message {
                role: "user".to_string(),
                content: Value::String("current session".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        append_history_messages(
            &store.session_history_file(foreign_source),
            &[Message {
                role: "user".to_string(),
                content: Value::String("foreign source session".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        try_handle_session_command(&mut app, &format!("/ss fork {foreign_source}")).unwrap();

        let destination = app.session_id.clone();
        assert_ne!(destination, original_session);
        assert_ne!(destination, foreign_source);
        assert_eq!(
            app.session_history_file,
            store.session_history_file(&destination)
        );
        let forked = store.read_all_messages(&destination).unwrap();
        assert_eq!(forked.len(), 1);
        assert_eq!(
            forked[0].content,
            Value::String("foreign source session".to_string())
        );

        let session_count = store.list_sessions().unwrap().len();
        assert!(try_handle_session_command(&mut app, "/ss fork sess-foreign unexpected").unwrap());
        assert_eq!(app.session_id, destination);
        assert_eq!(store.list_sessions().unwrap().len(), session_count);
        assert!(try_handle_session_command(&mut app, "/ss fork unexpected=value").unwrap());
        assert_eq!(app.session_id, destination);
        assert_eq!(store.list_sessions().unwrap().len(), session_count);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn is_real_time_background_command_recognizes_suspend_family_only() {
        for cmd in [
            "/bg",
            ":bg",
            "/suspend",
            "/detach",
            "/susp",
            "  /bg  ",
            "\t/suspend",
            "/bg any trailing args",
        ] {
            assert!(
                is_real_time_background_command(cmd),
                "{cmd:?} should be recognized as a real-time background command"
            );
        }
        for cmd in [
            "/close",
            "/fork",
            "/mark",
            "/unmark",
            "/sessions",
            "/ss",
            "/sessions list",
            "/help",
            "/bgx",
            "bg",
            ":bgx",
            "please /bg",
            "",
            "   ",
        ] {
            assert!(
                !is_real_time_background_command(cmd),
                "{cmd:?} should NOT be recognized as a real-time background command"
            );
        }
    }

    #[test]
    fn worker_session_room_classifies_spawned_ids_only() {
        let (label, room) = worker_session_room("dc-discuss-1792586970-m1-88cd1f72").unwrap();
        assert_eq!(label, "discuss");
        assert_eq!(room, "discuss-1792586970");
        let (label, room) = worker_session_room("task-fix-login-w12-abcdef01").unwrap();
        assert_eq!(label, "task");
        assert_eq!(room, "fix-login");
        // A room that itself contains the member marker still parses: the
        // last `-m<N>` wins.
        let (_, room) = worker_session_room("dc-a-m1-m2-12345678").unwrap();
        assert_eq!(room, "a-m1");
        // A minimal valid shape stays classified as a worker.
        let (label, room) = worker_session_room("dc-room-m1-12345678").unwrap();
        assert_eq!(label, "discuss");
        assert_eq!(room, "room");
        // Regular sessions and malformed worker shapes stay visible.
        for id in [
            "bd4ef529-1834-4687-bc8a-9345a30fabb1",
            "my-notes",
            "dc-notes",
            "dc-room-m1-nothex!!",
            "dc-room-m1-1234567",
            "dc-room-x1-12345678",
            "dc--m1-12345678",
            "task-room-12345678",
        ] {
            assert!(worker_session_room(id).is_none(), "{id:?} is not a worker");
        }
    }
}
