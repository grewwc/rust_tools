// =============================================================================
// AIOS Driver - Agent Operating System Main Entry
// =============================================================================
// This module is the main entry point for the AIOS system.
// It handles:
// - CLI argument parsing and config loading
// - Session management (history, state persistence)
// - Process OS initialization (kernel creation)
// - MCP client initialization
// - Agent loading and activation
// - The main run_loop() that coordinates foreground and background processes
//
// Key concepts:
//   - App: Main application state holding all runtime information
//   - run(): Async entry point, initializes everything and starts run_loop
//   - run_loop(): Main event loop that handles:
//     1. Scheduler notifications and deadline wakeups
//     2. Background process dispatch (dispatch_background_batch)
//     3. Foreground input handling (input::next_question)
//     4. Running turns (turn_runtime::run_turn)
// =============================================================================

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use aios_kernel::primitives::{RlimitDim, RlimitVerdict};
use tokio::sync::Notify;

use crate::ai::{
    agents::{self, AgentManifest},
    cli::{self},
    config,
    history::{SessionStore, SuspendedSessionEntry, SuspendedSessionStore},
    mcp::{McpClient, SharedMcpClient},
    models,
    prompt::PromptEditor,
    skills::SkillManifest,
    types::{AgentContext, App},
};
use crate::commonw::configw;

mod agent_routing;
mod audit_recovery;
mod auto_talk;
mod background_dispatch;
pub mod commands;
pub mod decision_log;
pub(crate) mod discuss;
mod distilled_recall;
pub(crate) mod history_rewind;
pub mod hook_registry;
pub mod hooks;
pub mod input;
pub mod mcp_init;
mod mcp_lifecycle;
pub mod model;
pub mod note_search;
pub mod observer;
#[cfg(test)]
mod orphaned_task_tests;
pub mod print;
mod process_context;
pub(super) mod proxy;
pub mod reflection;
pub mod runtime_ctx;
mod scheduler;
mod session;
pub mod session_open;
pub mod session_pid;
pub mod side_note;
pub mod signal;
pub mod skill_runtime;
mod skill_watcher;
pub mod talk;
pub(crate) mod task;
pub mod thinking;
pub mod tools;
pub mod turn_runtime;

use agent_routing::*;
use background_dispatch::{SubagentStatusLine, dispatch_background_batch};
pub use commands::try_handle_interactive_command;
pub use commands::try_handle_local_command;
pub use mcp_init::*;
use mcp_lifecycle::*;
pub use model::*;
pub(crate) use process_context::process_history_path;
use process_context::*;
use scheduler::*;
use session::*;

tokio::task_local! {
    pub(super) static TASK_PID: Option<u64>;
}

fn current_task_pid() -> Option<u64> {
    TASK_PID.try_with(|v| *v).unwrap_or(None)
}

/// Number of background subagent tokio tasks currently dispatched and not yet finished.
///
/// Keep the interactive input box closed while this is nonzero so the scheduler
/// can dispatch and collect background work before normal input resumes.
/// Background terminal output is suppressed; `SubagentStatusLine` reports progress
/// at scheduler safe points.
static BG_SUBAGENT_INFLIGHT: AtomicUsize = AtomicUsize::new(0);
static SCHEDULER_NOTIFY: Notify = Notify::const_new();
const SCHEDULER_TICK_DURATION: Duration = Duration::from_millis(10);

pub(crate) fn notify_scheduler() {
    SCHEDULER_NOTIFY.notify_one();
}

pub(crate) fn notify_scheduler_after(delay: Duration) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    runtime.spawn(async move {
        tokio::time::sleep(delay).await;
        notify_scheduler();
    });
}

#[derive(Default)]
struct SchedulerClock {
    partial_tick: Duration,
}

impl SchedulerClock {
    fn duration_until_ticks(&self, ticks: u64) -> Duration {
        let ticks = u32::try_from(ticks).unwrap_or(u32::MAX);
        SCHEDULER_TICK_DURATION
            .saturating_mul(ticks)
            .saturating_sub(self.partial_tick)
    }

    fn consume_elapsed(&mut self, elapsed: Duration) -> u64 {
        let total = self.partial_tick.saturating_add(elapsed);
        let tick_nanos = SCHEDULER_TICK_DURATION.as_nanos();
        let ticks = (total.as_nanos() / tick_nanos).min(u64::MAX as u128) as u64;
        self.partial_tick = Duration::from_nanos((total.as_nanos() % tick_nanos) as u64);
        ticks
    }

    async fn wait(&mut self, app: &App) {
        let kernel_wake_after = {
            let os = app.os.lock().unwrap_or_else(|err| err.into_inner());
            os.next_wakeup_tick().map(|wake_tick| {
                self.duration_until_ticks(wake_tick.saturating_sub(os.current_tick()).max(1))
            })
        };
        // task_wait uses a real wall-clock budget, so it cannot rely only on a one-shot
        // delayed notify. Fold its deadline into the scheduler wait so the foreground is
        // rescanned and woken on time even if a notification is lost.
        let task_wait_wake_after = crate::ai::tools::task_tools::next_task_wait_wakeup_delay();
        let wake_after = match (kernel_wake_after, task_wait_wake_after) {
            (Some(kernel), Some(task_wait)) => Some(kernel.min(task_wait)),
            (Some(delay), None) | (None, Some(delay)) => Some(delay),
            (None, None) => None,
        };
        // Subagent backends can stay quiet for minutes between events. Wake once
        // a second while any are in flight so the status line recomputes elapsed
        // and last-activity time instead of freezing on the last event.
        let wake_after = if bg_subagents_inflight() {
            Some(wake_after.map_or(Duration::from_secs(1), |delay| {
                delay.min(Duration::from_secs(1))
            }))
        } else {
            wake_after
        };
        let started_at = tokio::time::Instant::now();
        if let Some(delay) = wake_after {
            tokio::select! {
                biased;
                _ = tokio::time::sleep(delay) => {}
                _ = SCHEDULER_NOTIFY.notified() => {}
            }
        } else {
            SCHEDULER_NOTIFY.notified().await;
        }

        let elapsed_ticks = self.consume_elapsed(started_at.elapsed());
        if elapsed_ticks > 0 {
            let mut os = app.os.lock().unwrap_or_else(|err| err.into_inner());
            os.advance_ticks(elapsed_ticks);
        }
    }
}

fn bg_subagents_inflight() -> bool {
    BG_SUBAGENT_INFLIGHT.load(Ordering::Acquire) > 0
}

/// RAII guard: `inc` before dispatching a background subagent, automatically `dec` when
/// the subagent task ends (including on panic), so the count never leaks.
pub(super) struct BgSubagentGuard;

impl BgSubagentGuard {
    fn new() -> Self {
        BG_SUBAGENT_INFLIGHT.fetch_add(1, Ordering::AcqRel);
        notify_scheduler();
        BgSubagentGuard
    }
}

impl Drop for BgSubagentGuard {
    fn drop(&mut self) {
        BG_SUBAGENT_INFLIGHT.fetch_sub(1, Ordering::AcqRel);
        notify_scheduler();
    }
}

pub(crate) fn new_local_kernel() -> aios_kernel::kernel::SharedKernel {
    // Nothing in the agent reads the kernel trace ring (`trace_recent` / `trace_drain_since`
    // have kernel-test callers only), so the agent kernel starts with tracing disabled
    // rather than filling a ring nobody drains. Re-enable by constructing with a non-zero
    // capacity once a reader exists.
    aios_kernel::kernel::new_shared_kernel(aios_kernel::local::LocalOS::with_trace_capacity(0))
}

fn should_auto_drop_terminated(os: &dyn aios_kernel::kernel::Syscall, pid: u64) -> bool {
    os.get_process(pid)
        .map(|proc| proc.parent_pid.is_none())
        .unwrap_or(false)
}

/// Unified teardown flow for terminating a process: cleanup + drop.
///
/// When `set_current` is `true`, the `pid` is first marked as the current pid (for the
/// case where scheduling switched away earlier and we now want to terminate it); when
/// `false`, the caller is assumed to already be in the `pid` context.
pub(super) fn terminate_and_cleanup(
    os: &mut (dyn aios_kernel::kernel::Kernel + Send),
    pid: u64,
    result: String,
    set_current: bool,
) {
    os.cleanup_process_resources(pid);
    if let Ok(mut map) = SCHEDULER_DISPATCH_META.lock() {
        map.remove(&pid);
    }
    if set_current {
        os.set_current_pid(Some(pid));
    }
    os.terminate_current(result);
    if should_auto_drop_terminated(os, pid) {
        os.drop_terminated(pid);
    }
}

pub(super) fn format_rlimit_termination_result(verdict: RlimitVerdict) -> String {
    match verdict {
        RlimitVerdict::Exceeded {
            dimension,
            used,
            limit,
        } => {
            let dim = match dimension {
                RlimitDim::Turns => "turns",
                RlimitDim::ToolCalls => "tool_calls",
                RlimitDim::TokensIn => "tokens_in",
                RlimitDim::TokensOut => "tokens_out",
                RlimitDim::CostMicros => "cost_micros",
                RlimitDim::WallclockTicks => "wallclock_ticks",
                RlimitDim::ToolCallBytes => "tool_call_bytes",
                RlimitDim::FsBytes => "fs_bytes",
            };
            format!("Terminated: Resource limit exceeded ({dim}: used={used}, limit={limit}).")
        }
        _ => "Completed".to_string(),
    }
}

/// Default max LLM iterations allowed per turn (prevents infinite loops).
const DEFAULT_MAX_ITERATIONS: usize = 64 * 64;

/// Max iterations for subagent (executor) processes
const EXECUTOR_MAX_ITERATIONS: usize = 64 * 64;

fn one_shot_cli_mode(cli: &cli::ParsedCli) -> bool {
    // `a -ns` with no real content falls into interactive mode automatically (same as
    // `-ns -i`), so it is not one-shot; otherwise it would trigger one-shot cleanup
    // semantics (delete session on exit, no resume after failure, etc.).
    cli.one_shot_prompt_mode()
}

fn can_flush_foreground_side_notes(
    one_shot_mode: bool,
    serve_child: bool,
    has_subagent_target: bool,
) -> bool {
    !has_subagent_target && (!one_shot_mode || serve_child)
}

fn defer_queued_input(app: &App, serve_child: bool) -> bool {
    // Serve proxy submissions have already returned through the fast path.
    !serve_child && app.proxy_mode.is_some()
}

fn take_queued_talk_input(app: &mut App, auto_talk: bool) -> Option<String> {
    let mut pending = talk::drain_talk(&app.session_history_file);
    if pending.is_empty() {
        return None;
    }
    let count = pending.len();
    // Only host-rendered room cards can force skills. Strip their references
    // from the delivered text just as the ordinary input path does.
    let card_skills: Vec<_> = pending
        .iter_mut()
        .flat_map(|msg| talk::take_room_card_skills(&mut msg.body))
        .collect();
    if !card_skills.is_empty() {
        app.forced_skills = card_skills;
        app.forced_skill_source = Some(crate::ai::types::ForcedSkillSource::RoomCard);
    }
    let mut text = talk::format_talk_messages(&pending);
    text.push_str(&format!("\n\n({count} peer message(s) delivered.)"));
    if auto_talk {
        text.push_str("\n\n");
        text.push_str(auto_talk::AUTO_TALK_DIRECTIVE);
    }
    print::print_tool_note_line(
        "talk",
        &format!(
            "model output ended before delivery; sending {count} pending talk message(s) as the next user input"
        ),
    );
    Some(text)
}

/// Ctrl+C only sets a flag in the signal handler; the driver event loop then safely
/// persists the current session.
fn should_suspend_session_on_sigint(app: &App) -> bool {
    if app.cli.session.is_some() {
        return true;
    }

    let store = SessionStore::new(app.config.history_file.as_path());
    !store.is_empty_session(&app.session_id).unwrap_or(false)
}

fn suspend_session_on_sigint(app: &App) {
    // A session that was just created but has no user messages yet will be deleted
    // during exit cleanup, so it must not leave a suspended entry pointing at it.
    if !should_suspend_session_on_sigint(app) {
        return;
    }

    if let Err(err) = SuspendedSessionStore::new().suspend_current_terminal(
        &app.session_id,
        app.config.history_file.as_path(),
        &app.active_persona.id,
        &app.current_model,
    ) {
        eprintln!("[suspend] Ctrl+C 退出时保存当前模型失败：{err}");
    }
}

fn restore_consumed_suspended_session(entry: Option<&SuspendedSessionEntry>, fallback_model: &str) {
    let Some(entry) = entry else { return };
    let model = entry.model.as_deref().unwrap_or(fallback_model);
    if let Err(err) = SuspendedSessionStore::new().save_for_terminal_key(
        &entry.terminal_key,
        &entry.session_id,
        entry.history_file.as_path(),
        &entry.persona_id,
        model,
    ) {
        eprintln!("[resume] failed to restore suspended session binding: {err}");
    }
}

/// Run AIOS with already-parsed CLI arguments.
/// Reused by entry points such as background mode that need to modify the cli first
/// (injecting a session id / persistence directives).
pub(in crate::ai) async fn run_with_cli(
    mut cli: cli::ParsedCli,
) -> Result<(), Box<dyn std::error::Error>> {
    cli.validate_add_dirs()?;
    crate::ai::tools::task_tools::backends::backend_registry();
    aios_kernel::kernel::register_current_pid_provider(current_task_pid);

    // Purely local commands (help, list tools/skills/agents) do not call the LLM and
    // must be handled before ensure_models_available / load_config: otherwise, when the
    // model registry (models/) is empty or the config is broken, even `a --help` fails
    // to run, creating a dead loop where you must configure the environment to see help.
    if cli.help {
        cli::print_help();
        return Ok(());
    }

    // Version queries must not depend on models or configuration.
    if cli.version {
        println!("{}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    // --generate-completions: generate the shell completion script (purely local, no LLM)
    if cli.generate_completions {
        let shell = cli.args.first().cloned().unwrap_or_else(|| {
            std::env::var("SHELL")
                .unwrap_or_default()
                .rsplit('/')
                .next()
                .unwrap_or("bash")
                .to_string()
        });
        cli::generate_completion_script(&shell);
        return Ok(());
    }

    if cli.list_tools {
        let tool_summaries =
            super::tools::tool_summaries_for_groups(&[super::tools::ToolGroup::Core]);
        print::print_builtin_tool_summaries(&tool_summaries);
        return Ok(());
    }

    if cli.list_skills {
        let skill_manifests = load_skill_manifests(cli.no_skills);
        print::print_skills(&skill_manifests);
        return Ok(());
    }

    if cli.list_agents {
        let agent_manifests = agents::load_all_agents();
        commands::help::print_agents_list(&agent_manifests);
        return Ok(());
    }

    if let Err(err) = models::ensure_models_available() {
        return Err(err.into());
    }
    let mut config = config::load_config()?;
    let persona_store = crate::ai::persona::PersonaStore::new();
    let active_persona = match persona_store.active_persona() {
        Ok(persona) => persona,
        Err(err) => {
            eprintln!("[persona] failed to load personas: {}", err);
            crate::ai::persona::default_persona()
        }
    };
    let startup_choice =
        resolve_startup_session_choice(&cli, &config, &persona_store, active_persona)?;
    let active_persona = startup_choice.active_persona;
    config.history_file = startup_choice.history_file.clone();
    let session_store = SessionStore::new(config.history_file.as_path());
    let session_id = startup_choice.session_id.clone();
    // One client per session: a second terminal or browser tab must not open
    // the same history. Serve turn children and subagents skip this; their
    // parent client already owns the session and the turn lease covers writes.
    session_open::hold_if_top_level(
        &session_store.session_history_file(&session_id),
        &session_id,
    )?;
    let startup_notice = startup_choice.startup_notice.clone();

    // Handle --clear --session <id>: clear the history and checkpoint of the given
    // session before startup.
    if cli.clear {
        let target = cli.session.as_deref().map(str::trim).unwrap_or("");
        if target.is_empty() {
            eprintln!("[clear] --clear 需要配合 --session <id> 使用");
        } else {
            match session_store.clear_session_history(target) {
                Ok(()) => println!("[clear] session {} 的历史和 checkpoint 已清空", target),
                Err(err) => eprintln!("[clear] 清空 session {} 失败: {}", target, err),
            }
        }
        return Ok(());
    }

    // Claim the live terminal endpoint before loading or mutating this session.
    // A second client must attach to its existing worker, never run a second one.
    crate::ai::terminal_session::register_session(&session_id)?;

    if let Err(err) = session_store.ensure_root_dir() {
        eprintln!("[Warning] Failed to create sessions dir: {}", err);
    }
    // Register the current process's PID in the sessions directory so the `/proc`
    // command can discover active sessions. This must happen before any session
    // restore/read to prevent prune from deleting an open session during the startup
    // window. The guard removes the PID file automatically when the function exits
    // (normal return or panic); even if SIGKILLed, `/proc` cleans up leftovers via PID
    // liveness probing.
    let _session_pid_guard =
        session_pid::SessionPidGuard::register(session_store.sessions_root(), &session_id);

    let shutdown = Arc::new(AtomicBool::new(false));
    let streaming = Arc::new(AtomicBool::new(false));
    let cancel_stream = Arc::new(AtomicBool::new(false));
    let signal_flag = Arc::clone(&shutdown);
    let streaming_flag = Arc::clone(&streaming);
    let cancel_stream_flag = Arc::clone(&cancel_stream);
    ctrlc::set_handler(move || {
        if crate::ai::background::forward_sigint_to_live_attach_target() {
            return;
        }
        signal::handle_sigint(
            signal_flag.as_ref(),
            streaming_flag.as_ref(),
            cancel_stream_flag.as_ref(),
        );
    })?;

    // Prefer the model saved by the suspended session (if any), otherwise the default
    // model from CLI/config.
    let current_model = if let Some(ref model) = startup_choice.model
        && !model.is_empty()
    {
        model.clone()
    } else {
        models::initial_model(&cli)
    };

    // Live-session re-attach: a previous real-time `/bg` handoff left this
    // session running in the shell background with stdout/stderr redirected to
    // /dev/null and no log file, so re-entering would otherwise show a stale,
    // static session and could race the backgrounded process on the same
    // history. Attach to its live-output FIFO and stream the ongoing chunks
    // until the background process exits, then fall through to the normal
    // session flow (which shows the completed result).
    if crate::ai::background::is_session_live(&session_id) {
        use crate::ai::background::AttachOutcome;
        let attach_session = session_id.clone();
        let attach_shutdown = Arc::clone(&shutdown);
        let _attach_side_note_input =
            if crate::ai::stream::side_note_input::side_note_input_enabled() {
                Some(
                    crate::ai::stream::side_note_input::SideNoteInputGuard::spawn_for_attach(
                        session_store.session_history_file(&session_id),
                        Arc::clone(&shutdown),
                    ),
                )
            } else {
                None
            };
        let attach_result = tokio::task::spawn_blocking(move || {
            crate::ai::background::attach_live_session(&attach_session, &attach_shutdown)
        })
        .await
        .unwrap_or_else(|err| {
            Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("live session attach worker failed: {err}"),
            ))
        });
        match attach_result {
            Ok(AttachOutcome::BackgroundCompleted) => {}
            Ok(AttachOutcome::UserDetached) => {
                restore_consumed_suspended_session(
                    startup_choice.resumed_suspended_entry.as_ref(),
                    &current_model,
                );
                return Ok(());
            }
            Err(err) => {
                restore_consumed_suspended_session(
                    startup_choice.resumed_suspended_entry.as_ref(),
                    &current_model,
                );
                return Err(err.into());
            }
        }
    }

    // A crash can occur between checkpoint rollback publishing the live SQLite and the
    // assets; finish transaction recovery first so later turns never read
    // cross-version state.
    session_store.recover_checkpoint_state(&session_id)?;

    let client = crate::ai::request::model_http_client_builder().build()?;
    // One-shot modes (e.g. `-n/-nd/-ne`) carry positional args, but later flows may
    // still fall back to interactive multiline input/editing; for example `-ne` opens a
    // pre-filled editor after matching an entry. So do not bind the prompt editor to
    // "no positional args", otherwise "no input space after matching an entry, judged
    // as cancelled" can occur.
    let prompt_editor = Some(PromptEditor::new(
        &session_id,
        config.history_file.as_path(),
    ));

    let os_arc = new_local_kernel();
    crate::ai::tools::os_tools::init_os_tools_globals(os_arc.clone());

    // Build process-local tool permissions from config. Empty rules install no
    // middleware. Re-executed background daemons pass through this setup.
    // In-process agent-team kernel workers share these permissions. An `ask`
    // rule fails closed when its confirmation channel is unavailable.
    let tool_middlewares = {
        let cfg = configw::get_all_config();
        let rules = cfg
            .get_opt(crate::ai::config_schema::AiConfig::TOOLS_PERMISSIONS)
            .unwrap_or_default();
        let default = cfg
            .get_opt(crate::ai::config_schema::AiConfig::TOOLS_PERMISSIONS_DEFAULT)
            .unwrap_or_default();
        match crate::ai::tools::permissions::ToolPermissions::from_config(&rules, &default) {
            Some((perms, warnings)) => {
                for warning in warnings {
                    eprintln!("[tool-permissions] {warning}");
                }
                let mw: std::sync::Arc<dyn crate::ai::middleware::ToolMiddleware> =
                    std::sync::Arc::new(crate::ai::tools::permissions::PermissionMiddleware::new(
                        perms,
                    ));
                vec![mw]
            }
            None => Vec::new(),
        }
    };

    let mut app = App {
        pending_files: if cli.files.trim().is_empty() {
            None
        } else {
            Some(cli.files.clone())
        },
        forced_skills: Vec::new(),
        forced_skill_source: None,
        scoped_preflight_required: Vec::new(),
        pending_skill_continuation: None,
        forced_question: None,
        current_model,
        // Preset the CLI-selected agent so the first screen already shows it:
        // manifests load in the background and `install_runtime_manifests` only
        // applies `cli.agent` after that scan, which previously left the status
        // bar on "build" for `a -s` / `--agent` launches.
        current_agent: cli.agent.clone().unwrap_or_else(|| "build".to_string()),
        session_default_subagent_backend: Default::default(),
        session_default_subagent_worker_models: Default::default(),
        session_default_kernel_subagent_model: None,
        session_default_skills: Vec::new(),
        current_agent_manifest: None,
        session_id: session_id.clone(),
        session_history_file: session_store.session_history_file(&session_id),
        active_persona,
        cli,
        config,
        client,
        attached_image_files: Vec::new(),
        shutdown,
        streaming,
        cancel_stream,
        ignore_next_prompt_interrupt: false,
        prompt_editor,
        agent_context: Some(AgentContext {
            tools: Vec::new(),
            mcp_servers: rust_tools::cw::SkipMap::default(),
            max_iterations: DEFAULT_MAX_ITERATIONS,
        }),
        last_skill_bias: None,
        os: os_arc,
        agent_reload_counter: None,
        // The ThinkingOrchestrator's JSON control protocol is not yet decoupled from
        // the main answer, and it does not consume the state JSON it asks the model to
        // produce. Production requests do not register it, so that optional observers
        // never hijack user answers into STRICT JSON; re-attach it explicitly once it
        // becomes an independent control call.
        observers: Vec::new(),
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
        tool_middlewares,
        llm_middlewares: Vec::new(),
        hooks: Default::default(),
    };
    commands::session::restore_session_local_runtime_state(&mut app)?;
    if let Some(notice) = startup_notice {
        println!("{notice}");
    }
    if crate::ai::background::is_serve_child() && proxy::may_handle_serve_prompt(&app)? {
        // Match the native lock order before restoring the saved proxy
        // thread. A surviving child must own a lease that serve can adopt.
        let mut work_lease = None;
        ensure_session_work_lease(&mut work_lease, &app.session_history_file, &app.session_id)?;
        let _turn_lease = aios_kernel::flock::TurnLease::acquire_for_history(
            &app.session_history_file,
            &app.session_id,
        )?;
        if let Some(prompt) = proxy::take_pending_serve_prompt(&mut app)? {
            // The proxy child owns the submission and its side-note resumes.
            // The next native turn can still deliver queued room mail.
            if !proxy::try_handle_command(&mut app, &prompt)? {
                proxy::submit(&mut app, &prompt).await?;
            }
            return Ok(());
        }
    }
    // Handle --note-delete / -nd: find matching memos and let the user confirm
    // which entries to delete.
    if let Some(query) = app.cli.note_delete.clone() {
        return runtime_ctx::PERSONA_MEMORY_PATH
            .scope(
                app.current_persona_memory_file(),
                note_search::handle_note_delete(&mut app, &query),
            )
            .await;
    }

    // Handle --note-edit / -ne: use the model to match memos, then let the user
    // edit the selected entry before tidying and saving.
    if let Some(query) = app.cli.note_edit.clone() {
        return runtime_ctx::PERSONA_MEMORY_PATH
            .scope(
                app.current_persona_memory_file(),
                note_search::handle_note_edit(&mut app, &query),
            )
            .await;
    }

    // Handle --note / -n: quickly save a memo to the knowledge base and exit.
    // Even with no text (just a clipboard image to save), entering the save flow when
    // -n is passed.
    if app.cli.note_flag {
        return runtime_ctx::PERSONA_MEMORY_PATH
            .scope(
                app.current_persona_memory_file(),
                note_search::handle_note_save(&mut app),
            )
            .await;
    }

    // Handle --note-search / -ns: with a query, run a single-turn notebook search and
    // exit directly; with no real content (e.g. `a -ns`) or with `-i`, enter
    // interactive mode where run_loop keeps answering notebook searches each turn.
    if app.cli.note_search && !note_search::note_search_interactive_mode(&app.cli) {
        return runtime_ctx::PERSONA_MEMORY_PATH
            .scope(
                app.current_persona_memory_file(),
                note_search::handle_memo_search(&app),
            )
            .await;
    }
    if app.cli.consolidate_knowledge {
        return runtime_ctx::PERSONA_MEMORY_PATH
            .scope(
                app.current_persona_memory_file(),
                note_search::handle_consolidate_knowledge(&app),
            )
            .await;
    }
    if app.cli.distill_session.is_some() {
        return runtime_ctx::PERSONA_MEMORY_PATH
            .scope(
                app.current_persona_memory_file(),
                note_search::handle_distill_session(&app),
            )
            .await;
    }

    crate::ai::driver::decision_log::sync_persist_path_for_history_file(&app.session_history_file);

    let mcp_client = Arc::new(std::sync::Mutex::new(McpClient::new()));

    let mcp_probe = probe_mcp_config(&app);
    if app.cli.list_mcp_tools {
        let mcp_report = init_mcp(
            &mut app,
            &mut mcp_client.lock().unwrap_or_else(|err| err.into_inner()),
        )
        .await;
        print::print_mcp_tools(
            &mcp_report,
            &mcp_client.lock().unwrap_or_else(|err| err.into_inner()),
        );
        return Ok(());
    }

    if let Some(ctx) = app.agent_context.as_mut() {
        ctx.tools = super::tools::tool_definitions_for_groups(&[super::tools::ToolGroup::Core]);
    }

    // Share manifest snapshots with foreground turns and background dispatches
    // without copying prompt bodies; reload replaces the Arc.
    let mut skill_manifests: Arc<Vec<SkillManifest>> = Arc::new(Vec::new());
    let mut agent_manifests: Arc<Vec<AgentManifest>> = Arc::new(Vec::new());

    if let Err(err) = persona_store.remember_session(&app.active_persona.id, &app.session_id) {
        eprintln!("[persona] failed to persist session binding: {}", err);
    }

    // Old sessions may lack a generative title; backfill it in the background right on
    // restore so it is not deferred until a new turn completes, without letting the
    // title model request block the input UI from starting.
    turn_runtime::maybe_generate_session_title(&app, true).await;

    run_loop(
        &mut app,
        &mcp_client,
        mcp_probe,
        &mut skill_manifests,
        &mut agent_manifests,
    )
    .await
}

fn merge_ready_results_into_wakeup(
    mut question: String,
    enabled: bool,
    event_wake: bool,
    collect: impl FnOnce() -> Result<Option<crate::ai::tools::task_tools::TaskWakeupResults>, String>,
) -> (String, bool) {
    if !enabled || !event_wake {
        return (question, false);
    }
    match collect() {
        Ok(Some(results)) => {
            question.push_str("\n\n[TASK_RESULTS_READY]\nAlready collected task_ids: [");
            question.push_str(&results.collected_task_ids.join(", "));
            question.push_str("]\nThe task_wait collection recommendation above is already satisfied for these tasks. Use the full results below to continue reasoning or integrate them with `task_integrate`; do not re-call `task_wait` just to collect these delivered results. Preserve pending tasks and wait only for their remaining work. Delivery is not integration, and subagent text remains unverified assistant-derived evidence.\n\n");
            question.push_str(&results.rendered);
            return (question, true);
        }
        Ok(None) => {}
        Err(error) => {
            question.push_str("\n\n[Task result collection warning]\n");
            question.push_str(&error);
            question.push_str("\nUse `task_wait` or `task_status` to retry collection; available task evidence has been retained.");
        }
    }
    (question, false)
}

/// Resume a foreground ready process: build the wake-up prompt, run one turn of
/// run_turn, then follow the quota / termination / failure teardown flow per result.
async fn run_foreground_resume(
    app: &mut App,
    mcp_client: &SharedMcpClient,
    skill_manifests: &Arc<Vec<SkillManifest>>,
    agent_manifests: &Arc<Vec<AgentManifest>>,
    proc: aios_kernel::kernel::Process,
    parked_foreground_wait_guard: Option<signal::ParkedForegroundWaitGuard>,
) {
    let pid = proc.pid;
    let restored_skill_names = resume_skill_names(&proc);
    let mailbox: Vec<String> = proc.mailbox.into_iter().collect();
    let event_wake = process_context::has_event_wakeup(&mailbox);
    let quiet_wait = process_context::is_quiet_wait_wakeup(&mailbox);
    let interrupted = mailbox
        .iter()
        .any(|message| message == agent_routing::PARKED_FOREGROUND_INTERRUPT_MESSAGE);
    let proc_question = if !mailbox.is_empty() {
        {
            let mut os = app.os.lock().unwrap();
            if let Some(actual) = os.get_process_mut(pid) {
                actual.mailbox.clear();
            }
        }
        format_wakeup_prompt(pid, &proc.goal, &mailbox)
    } else {
        format!(
            "[Process {} Resumed] Goal: {}\nContinue execution.",
            pid, proc.goal
        )
    };

    {
        let mut os = app.os.lock().unwrap();
        os.set_current_pid(Some(pid));
        let _ = os.process_pending_signals();
    }

    let next_model = app.current_model.clone();
    crate::ai::types::clear_stream_cancel(app);
    crate::ai::tools::registry::common::clear_tool_cancel();

    let driver_ctx = runtime_ctx::DriverContext::from_app_snapshot(
        app,
        mcp_client.clone(),
        skill_manifests.clone(),
        agent_manifests.clone(),
    );
    let persona_memory_path = app.current_persona_memory_file();
    let merge_ready_results = app.config.agent_team_optimizations().merge_ready_results();

    let turn_outcome = runtime_ctx::DRIVER_CTX
        .scope(
            driver_ctx,
            runtime_ctx::PERSONA_MEMORY_PATH.scope(
                persona_memory_path,
                TASK_PID.scope(
                    Some(pid),
                    runtime_ctx::IS_RESUME_TURN.scope(true, async {
                        runtime_ctx::RESUME_SKILL_NAMES
                            .scope(restored_skill_names, async {
                                let (proc_question, results_delivered) = merge_ready_results_into_wakeup(
                                    proc_question,
                                    merge_ready_results,
                                    event_wake,
                                    || {
                                        crate::ai::tools::task_tools::collect_task_wait_wakeup_results(
                                            &app.session_id,
                                            pid,
                                        )
                                    },
                                );
                                let wake = runtime_ctx::SchedulerWake {
                                    original_question: proc.goal,
                                    event_wake,
                                    results_delivered,
                                    quiet_wait,
                                    interrupted: std::cell::Cell::new(interrupted),
                                    initial_notice: None,
                                };
                                let run = turn_runtime::run_turn(
                                    app,
                                    mcp_client,
                                    skill_manifests,
                                    usize::MAX,
                                    proc_question,
                                    String::new(),
                                    Vec::new(),
                                    next_model,
                                    None,
                                    parked_foreground_wait_guard,
                                    false,
                                    false,
                                );
                                let outcome = runtime_ctx::SCHEDULER_WAKE.scope(wake, run).await;
                                (outcome, runtime_ctx::active_skill_names())
                            })
                            .await
                    }),
                ),
            ),
        )
        .await;

    let (turn_outcome, active_skill_names) = turn_outcome;
    if turn_outcome.is_ok() {
        let mut os = app.os.lock().unwrap();
        if let Some(process) = os.get_process_mut(pid) {
            store_resume_skill_names(process, &active_skill_names);
        }
    }

    match turn_outcome {
        Ok(_outcome) => {
            let mut os = app.os.lock().unwrap();
            os.set_current_pid(Some(pid));
            let outcome = classify_process_outcome(&**os, pid);
            record_scheduler_outcome(os.as_mut(), pid, outcome);
            let (should_terminate, termination_result) = finalize_turn_quota(os.as_mut(), pid);
            if should_terminate {
                terminate_and_cleanup(os.as_mut(), pid, termination_result, true);
            }
        }
        Err(err) => {
            let result = format!("Failed: {}", err);
            // A dead foreground must not leave subagents running: they would keep mutating the
            // workspace, and the next turn could adopt them and continue abandoned work.
            crate::ai::tools::task_tools::destroy_pending_tasks_of_dead_foreground(
                &app.os,
                &app.session_id,
                pid,
                &result,
            );
            let mut os = app.os.lock().unwrap();
            record_scheduler_outcome(os.as_mut(), pid, DispatchOutcomeTag::Failed);
            terminate_and_cleanup(os.as_mut(), pid, result, true);
        }
    }
}

/// Spawn the same-terminal side-note listener (Ctrl+G) for the `run_loop` wait
/// windows. The turn-scoped listener in `run_turn` (orchestrator.rs) only lives
/// while a turn runs, so during the two scheduler wait windows — the foreground
/// parked after `task_wait` PARKED while a subagent still runs, and the
/// background-subagents-in-flight window before the interactive input box — no
/// listener would exist and Ctrl+G would be dead. The caller must hold the
/// returned guard for the WHOLE window: `scheduler_clock.wait` returns on every
/// wakeup (completion, deadlines, display-only progress events), so a
/// branch-scoped guard would respawn one listener per wakeup. `run_loop` keeps
/// the guard in the hoisted `wait_window_side_note_input` slot and drops it
/// before every turn-starting path (`run_foreground_resume`) and before the
/// input box opens, keeping at most one `SideNoteInputGuard` / stdin lease
/// alive at any time: only this guard during a wait window, only the run_turn
/// guard during a turn, and none while the input box is open. Same enabling
/// rules as run_turn's listener (foreground main agent, tty stdin, terminal
/// output, no live background).
fn spawn_wait_window_side_note_input(
    app: &App,
) -> Option<crate::ai::stream::side_note_input::SideNoteInputGuard> {
    if crate::ai::stream::side_note_input::side_note_input_enabled() {
        Some(
            crate::ai::stream::side_note_input::SideNoteInputGuard::spawn(
                app.session_history_file.clone(),
                app.session_id.clone(),
                app.active_persona.id.clone(),
                app.current_model.clone(),
            ),
        )
    } else {
        None
    }
}

/// Whether the `run_loop` wait window needs the Ctrl+G side-note listener alive:
/// a foreground process is parked waiting for subagent output (e.g. after
/// `task_wait` PARKED), or background subagents are still in flight and the
/// interactive input box must stay closed. one-shot mode has no interactive
/// input box, so its background wait never needs the listener (the
/// parked-foreground half still applies in one-shot mode).
fn wait_window_needs_side_note_listener(
    has_pending_foreground: bool,
    one_shot_mode: bool,
    bg_subagents_in_flight: bool,
) -> bool {
    has_pending_foreground || (!one_shot_mode && bg_subagents_in_flight)
}

fn ensure_session_work_lease(
    lease: &mut Option<aios_kernel::flock::SessionWorkLease>,
    history_file: &std::path::Path,
    session_id: &str,
) -> std::io::Result<()> {
    if lease.is_none() && aios_kernel::flock::is_sqlite_path(history_file) {
        *lease = Some(aios_kernel::flock::SessionWorkLease::acquire_retrying(
            history_file,
            session_id,
        )?);
    }
    Ok(())
}

/// Coordinate foreground turns, background dispatches, and interactive input.
/// Wait on scheduler notifications and deadlines while foreground work is parked.
///
/// Automatically created one-shot sessions are deleted on exit; explicitly named
/// sessions are retained.
async fn run_loop(
    app: &mut App,
    mcp_client: &SharedMcpClient,
    mcp_probe: McpConfigProbe,
    skill_manifests: &mut Arc<Vec<SkillManifest>>,
    agent_manifests: &mut Arc<Vec<AgentManifest>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let one_shot_mode = one_shot_cli_mode(&app.cli);
    if !one_shot_mode && !crate::ai::background::is_serve_child() && proxy::has_local_terminal() {
        crate::ai::prompt::completion::CommandCompleter::set_extra_command_words(
            proxy::COMMANDS.into_iter().map(str::to_string).collect(),
        );
    }
    // `--auto-talk` keeps looping after every turn (poll/idle/max-turns decide
    // the exit); one-shot auto-quit would kill the bot after its first reply.
    let mut should_quit = one_shot_mode && !app.cli.auto_talk;
    // The auto-created one-shot session is a throwaway: on exit, delete exactly
    // this session. Local session commands (`/ss fork`, `/sessions use`, ...)
    // switch `app.session_id` to another session, and cleanup must never delete
    // that user-visible target — otherwise `a /ss fork src=X as=Y` prints
    // "Forked ... switched to new branch" and then immediately deletes Y.
    let one_shot_auto_session =
        (one_shot_mode && app.cli.session.is_none()).then(|| app.session_id.clone());
    // ── --auto-talk startup ──
    // Headless bot loop over the talk inbox. Requires a named `--session` (a
    // throwaway one-shot session would be deleted on exit) and refuses to
    // start when another live process already owns the session, since two
    // writers would interleave history rows in the same sqlite file.
    let auto_talk = app.cli.auto_talk;
    let auto_talk_limits = crate::ai::driver::auto_talk::resolve_limits(
        app.cli.talk_poll_secs,
        app.cli.talk_max_turns,
        app.cli.talk_idle_secs,
    );
    if auto_talk {
        if app.cli.session.is_none() {
            eprintln!(
                "[talk] --auto-talk requires --session <id> so the conversation persists; refusing a throwaway session."
            );
            return Ok(());
        }
        match app.session_history_file.parent() {
            Some(sessions_root) => {
                if let Err(msg) = crate::ai::driver::auto_talk::check_auto_talk_startup(
                    sessions_root,
                    &app.session_id,
                    std::process::id() as i32,
                ) {
                    eprintln!("{msg}");
                    return Ok(());
                }
            }
            None => {
                eprintln!("[talk] --auto-talk: cannot locate sessions directory; aborting.");
                return Ok(());
            }
        }
        println!(
            "[talk] auto-talk on session '{}': poll every {}s, max {} turns, idle exit after {}s. Ctrl+C to stop.",
            app.session_id,
            auto_talk_limits.poll_secs,
            auto_talk_limits.max_turns,
            auto_talk_limits.idle_secs
        );
    }
    let mut auto_turns: u32 = 0;
    let mut auto_last_mail = tokio::time::Instant::now();
    let mut mcp_initialized = false;
    let mut manifests_loaded = false;
    let mut skill_watcher = None;
    let mut skill_watcher_started = false;
    // External skill directories (especially Trae's recursive ones) can be large. In
    // interactive mode scan in the background only after the input box's first frame
    // is drawn; the full snapshot is still taken over before the user submits their
    // first input.
    let mut initial_skill_manifests = if !one_shot_mode && !app.cli.no_skills {
        match skill_watcher::spawn_initial_skill_manifest_load() {
            Ok(loader) => Some(loader),
            Err(err) => {
                eprintln!("[Warning] 技能预加载线程未启动，将在首条输入后同步加载：{err}");
                None
            }
        }
    } else {
        None
    };
    let mut mcp_preload_task = if should_preload_mcp(one_shot_mode, &mcp_probe) {
        Some(spawn_mcp_preload_task(mcp_probe.config_path.clone()))
    } else {
        None
    };
    let mut subagent_status_line = SubagentStatusLine::new();

    let cleanup_one_shot = |app: &App| {
        // Session ending: destroy subagents that are still running. Nobody can collect their
        // results after the main loop returns, and a blocked external backend would otherwise
        // keep the process alive during Tokio runtime shutdown.
        crate::ai::tools::task_tools::discard_tasks_for_session(&app.session_id);
        // Session ending: clean up background process groups left by this session (e.g.
        // resident services spawned via `python app.py &`). Every exit path goes
        // through this closure, so this is the unified safety net.
        let _ = crate::ai::tools::storage::kill_session_processes(&app.session_id);
        // One-shot mode (and not restoring a given session): always delete the session.
        // Interactive mode: if no existing session was restored and the current session
        // has no user messages (user hit Ctrl+C directly without ever typing anything),
        // also delete the empty session.
        if let Some(auto_session) = one_shot_auto_session.as_deref() {
            let store = SessionStore::new(app.config.history_file.as_path());
            let _ = store.delete_session(auto_session);
            return;
        }
        if app.cli.session.is_none() {
            let store = SessionStore::new(app.config.history_file.as_path());
            if store.is_empty_session(&app.session_id).unwrap_or(false) {
                let _ = store.delete_session(&app.session_id);
            }
        }
    };
    let handle_post_command = |app: &App, should_quit: &mut bool| {
        if *should_quit {
            cleanup_one_shot(app);
            true
        } else {
            *should_quit = false;
            false
        }
    };

    let mut scheduler_clock = SchedulerClock::default();
    // Wait-window side-note listener (Ctrl+G) for the two scheduler wait windows
    // below. `scheduler_clock.wait` returns on EVERY wakeup (completion,
    // task_wait deadlines, display-only progress events), so a branch-scoped
    // guard would be spawned and dropped once per wakeup; this hoisted slot
    // keeps exactly ONE listener thread alive for the whole multi-second window.
    // It is created lazily when a wait window starts and dropped explicitly
    // before every path that starts a turn or opens the input box (the `fg_proc`
    // pop below and the fall-through drop after the wait branch).
    let mut wait_window_side_note_input: Option<
        crate::ai::stream::side_note_input::SideNoteInputGuard,
    > = None;
    let mut parked_foreground_wait_guard: Option<signal::ParkedForegroundWaitGuard> = None;
    // Acquire before foreground execution and retain through yield, scheduling,
    // result collection and resume. Only a genuinely idle loop releases it.
    // Its lifetime is independent of the stdin listener's turn/wait handoff.
    let mut session_work_lease: Option<aios_kernel::flock::SessionWorkLease> = None;
    loop {
        let epoch = next_scheduler_epoch();

        // Proactively reap subagent processes stuck past their wall-clock lifetime.
        // The same-named check inside task_wait only fires when the main agent calls it
        // explicitly; scanning after scheduler events here ensures stuck background
        // subagents are still terminated promptly even when the main agent moves on and
        // never calls task_wait, avoiding permanently occupied scheduler resources. The
        // function takes locks in two steps (registry first, then kernel), so it does
        // not form a cycle with task_wait's lock order (registry -> kernel); and the
        // app.os lock is already released here, so there is no re-entrant deadlock.
        crate::ai::tools::task_tools::reap_timed_out_subagents();
        // `task_wait.timeout_secs` is a real wall-clock budget that does not depend on
        // the scheduler tick rate. On expiry, actively wake the waiting foreground
        // process so the next task_wait returns BUDGET ELAPSED instead of waiting
        // forever because of tick drift.
        crate::ai::tools::task_tools::wake_expired_task_waits();

        if let Some(counter) = app.agent_reload_counter.as_mut() {
            *counter += 1;
            if manifests_loaded && *counter % 5 == 0 {
                if let Some(message) = reload_agent_manifests(agent_manifests) {
                    subagent_status_line.finish();
                    crate::ai::driver::print::print_line(&message);
                }
            }
        } else {
            app.agent_reload_counter = Some(0);
        }

        if app.shutdown.load(Ordering::Relaxed) {
            if signal::take_sigint_shutdown_request() {
                suspend_session_on_sigint(app);
            }
            cleanup_one_shot(app);
            return Ok(());
        }

        if should_preload_mcp(one_shot_mode, &mcp_probe)
            && !mcp_initialized
            && mcp_preload_task.is_none()
            && !signal::request_interrupt_ready()
        {
            mcp_preload_task = Some(spawn_mcp_preload_task(mcp_probe.config_path.clone()));
        }

        let history_count;
        let mut question;
        let mut question_from_pending_side_note = false;
        let attachments_text;
        let mut reply_selectors = Vec::new();
        let mut reply_draft = None;

        dispatch_background_batch(
            app,
            mcp_client,
            skill_manifests,
            agent_manifests,
            &mut manifests_loaded,
            epoch,
        );
        subagent_status_line.refresh(app);

        if signal::take_parked_foreground_interrupt() {
            agent_routing::interrupt_pending_foreground_process(app);
        }
        agent_routing::wake_pending_foreground_side_note(app);

        let fg_proc = {
            let mut os = app.os.lock().unwrap();
            os.pop_foreground_ready()
        };
        if let Some(proc) = fg_proc {
            // A turn is about to start: release the wait-window listener before
            // `run_foreground_resume` takes foreground stdin. Move the parked-wait
            // guard into the turn so its interrupt state is handed off atomically.
            drop(wait_window_side_note_input.take());
            ensure_session_work_lease(
                &mut session_work_lease,
                &app.session_history_file,
                &app.session_id,
            )?;
            subagent_status_line.finish();
            run_foreground_resume(
                app,
                mcp_client,
                skill_manifests,
                agent_manifests,
                proc,
                parked_foreground_wait_guard.take(),
            )
            .await;
            continue;
        }

        // Keep one Ctrl+G listener alive while the foreground is parked or
        // interactive input is deferred for background work. Retain it across
        // scheduler wakeups, then release it before a turn or the input box
        // acquires stdin.
        let pending_foreground = has_pending_foreground_process(app);
        if pending_foreground && parked_foreground_wait_guard.is_none() {
            parked_foreground_wait_guard = Some(signal::ParkedForegroundWaitGuard::enter());
        } else if !pending_foreground {
            drop(parked_foreground_wait_guard.take());
        }
        let wait_window = wait_window_needs_side_note_listener(
            pending_foreground,
            one_shot_mode,
            bg_subagents_inflight(),
        );
        if pending_foreground || bg_subagents_inflight() {
            ensure_session_work_lease(
                &mut session_work_lease,
                &app.session_history_file,
                &app.session_id,
            )?;
        } else {
            drop(session_work_lease.take());
        }
        if wait_window {
            if wait_window_side_note_input.is_none() {
                wait_window_side_note_input = spawn_wait_window_side_note_input(app);
            }
            scheduler_clock.wait(app).await;
            continue;
        }

        // Wait window over without a turn starting: release the listener before
        // any turn/input path below (pending side-note flush, auto-talk poll, the
        // interactive input box). Drop point 2.
        drop(wait_window_side_note_input.take());
        drop(parked_foreground_wait_guard.take());

        subagent_status_line.finish();

        // ── --auto-talk idle poll ──
        // Headless bot loop: with no CLI prompt pending and an empty talk
        // inbox, sleep instead of blocking on terminal input. Mail present
        // falls through to the pending-talk branch below, which drains it
        // into the next turn exactly as in interactive mode.
        if auto_talk && app.cli.args.is_empty() {
            if !crate::ai::driver::talk::has_pending_talk(&app.session_history_file) {
                let chunk = std::time::Duration::from_millis(200);
                let deadline = tokio::time::Instant::now()
                    + std::time::Duration::from_secs(auto_talk_limits.poll_secs);
                while tokio::time::Instant::now() < deadline {
                    if app.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    tokio::time::sleep(chunk).await;
                }
                if auto_last_mail.elapsed().as_secs() >= auto_talk_limits.idle_secs {
                    println!(
                        "[talk] auto-talk idle for {}s with no new mail; exiting session '{}'.",
                        auto_talk_limits.idle_secs, app.session_id
                    );
                    cleanup_one_shot(app);
                    return Ok(());
                }
                continue;
            }
            auto_last_mail = tokio::time::Instant::now();
        }

        {
            let serve_child = crate::ai::background::is_serve_child();
            let defer_queues = defer_queued_input(app, serve_child);
            // ── Pending side-note → next user input ──
            // A side-note sent from the composer (Ctrl+G) after the finished turn's
            // last iteration-top drain stays in the foreground queue and would
            // otherwise only reach the model glued to the user's NEXT typed message.
            // The model output has ended by the time we get here, so flush the queue
            // now and run the pending note(s) as the next user input instead of
            // waiting at the input box. Only the foreground target (task id None)
            // flushes its own queue. A serve child is allowed to continue its
            // one-shot process so a note queued during the final model request is
            // still delivered before that request's SSE stream ends.
            let pending_side_notes = if defer_queues
                || !can_flush_foreground_side_notes(
                    one_shot_mode,
                    serve_child,
                    crate::ai::driver::side_note::current_target_id().is_some(),
                ) {
                crate::ai::driver::side_note::SideNoteInput::default()
            } else {
                crate::ai::driver::side_note::drain_side_notes_to_archive(
                    &app.session_history_file,
                    None,
                )?
            };
            let pending_side_note_count = pending_side_notes.notes.len();
            let pending_side_note_input = pending_side_notes.question;
            let has_pending_side_note =
                !pending_side_note_input.is_empty() || !pending_side_notes.image_files.is_empty();

            // ── Pending talk mail → next user input ──
            // Same delivery guarantee as side-notes, but only when no side-note
            // took the turn: the side-note branch wins and talk stays queued for
            // the following iteration-top drain. Draining here is lazy so mail is
            // never consumed without being delivered.
            let pending_talk_input = if !defer_queues && !has_pending_side_note {
                take_queued_talk_input(app, auto_talk)
            } else {
                None
            };

            // ── Goal mode auto-continuation ──
            // When a goal is set and the last turn called tools, skip user input and
            // inject a continuation prompt so the agent keeps pushing the goal forward.
            let goal_continuation = app
                .goal_mode
                .as_ref()
                .filter(|g| {
                    !defer_queues && !g.is_empty() && app.last_turn_had_tool_calls && !one_shot_mode
                })
                .map(|g| commands::goal::build_goal_continuation_prompt(g));

            if has_pending_side_note {
                // Notice first: the user must see why a turn starts without new input
                // and which note is being delivered.
                let preview: String = pending_side_note_input
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(120)
                    .collect();
                crate::ai::driver::print::print_tool_note_line(
                    "side-note",
                    &format!(
                        "model output ended before delivery; sending {} pending side-note(s) as the next user input: {preview}",
                        pending_side_note_count
                    ),
                );
                // Release the skill-manifest preload waiter exactly like the CLI-args
                // input path does: this branch never opens the input box that would
                // otherwise fire the first-render notification, and a blocked waiter
                // would stall manifest takeover below.
                if let Some(notifier) = initial_skill_manifests
                    .as_mut()
                    .and_then(|loader| loader.take_prompt_ready_notifier())
                {
                    let _ = notifier.send(());
                }
                question = pending_side_note_input;
                question_from_pending_side_note = true;
                app.attached_image_files = pending_side_notes.image_files;
                attachments_text = String::new();
                history_count = 0;
            } else if let Some(pending_talk_input) = pending_talk_input {
                // Matches the side-note branch above: release the preload waiter
                // the same way since this path also skips the input box.
                if let Some(notifier) = initial_skill_manifests
                    .as_mut()
                    .and_then(|loader| loader.take_prompt_ready_notifier())
                {
                    let _ = notifier.send(());
                }
                question = pending_talk_input;
                attachments_text = String::new();
                history_count = 0;
            } else if let Some(cont) = goal_continuation {
                question = cont;
                attachments_text = String::new();
                history_count = 0;
            } else {
                // Goal active but no tool calls in the last turn:
                // - if interrupted by Ctrl+C (last_turn_interrupted), keep goal mode
                //   and silently fall back to waiting for user input, without falsely
                //   reporting "Goal achieved";
                // - otherwise treat the goal as reached, print the notice, and exit
                //   goal mode.
                let goal_active =
                    !defer_queues && app.goal_mode.as_ref().is_some_and(|g| !g.is_empty());
                if commands::goal::should_exit_goal_on_idle(
                    goal_active,
                    one_shot_mode,
                    app.last_turn_interrupted,
                ) {
                    use colored::Colorize;
                    println!(
                        "{} Goal achieved. Exiting goal mode.",
                        "[goal]".green().bold()
                    );
                    app.goal_mode = None;
                }

                if let Some(notifier) = initial_skill_manifests
                    .as_mut()
                    .and_then(|loader| loader.take_prompt_ready_notifier())
                {
                    // `-i <prompt>` consumes the CLI argument directly without entering
                    // the input box, so the preload thread must be released immediately,
                    // otherwise it waits forever for a notification when taking over
                    // the manifests later.
                    if !app.cli.args.is_empty() {
                        let _ = notifier.send(());
                    } else if let Some(editor) = app.prompt_editor.as_mut() {
                        editor.set_first_render_notifier(notifier);
                    } else {
                        let _ = notifier.send(());
                    }
                }

                let Some(submission) = input::next_question(app)? else {
                    cleanup_one_shot(app);
                    return Ok(());
                };
                let ctx = match submission {
                    input::Submission::Proxy(prompt) => {
                        // The local relay bypasses native turn assembly and task dispatch.
                        proxy::submit(app, &prompt).await?;
                        should_quit = false;
                        continue;
                    }
                    input::Submission::Question(ctx) => ctx,
                };
                if ctx.question.trim().is_empty() {
                    should_quit = false;
                    continue;
                }
                question = ctx.question;
                reply_selectors = ctx.reply_selectors;
                reply_draft = ctx.input_draft;
                attachments_text = ctx.attachments_text;
                history_count = ctx.history_count;
            }
        }

        // Generated command followups retain the exact submitted command for
        // title generation and canonical persistence; trailing questions stay
        // ordinary real user input.
        let mut forced_user_request = None;

        // ── Local-command fast path ──
        // Dispatch commands that do not depend on skill/agent manifests first
        // (/usage, /help, /model, ...). When matched and no forced_question is
        // injected (no need to continue the LLM flow), skip the expensive manifest
        // scan for read-only commands.
        // Commands like /goal that inject a forced_question and continue the
        // conversation still need the manifests loaded.
        let allow_commands = commands::command_routing_allowed(&reply_selectors);
        if allow_commands && try_handle_local_command(app, &question)? {
            if let Some(forced) = app.forced_question.take() {
                (question, forced_user_request) = forced.into_turn_parts();
            } else {
                if handle_post_command(app, &mut should_quit) {
                    return Ok(());
                }
                continue;
            }
        }

        // one-shot mode takes the CLI input directly; interactive mode adopts the
        // manifests scanned right after the first screen before the user's first
        // input. If the preload thread exits abnormally, fall back to the original
        // synchronous path so this turn's skill and agent semantics stay complete.
        if !manifests_loaded {
            if let Some(loaded_skill_manifests) = initial_skill_manifests
                .take()
                .and_then(|loader| loader.recv().ok())
            {
                install_runtime_manifests(
                    app,
                    skill_manifests,
                    agent_manifests,
                    &mut manifests_loaded,
                    loaded_skill_manifests,
                );
            } else {
                ensure_runtime_manifests_loaded(
                    app,
                    skill_manifests,
                    agent_manifests,
                    &mut manifests_loaded,
                );
            }
        }

        // The watcher thread starts only after the first snapshot is ready: completion
        // always reads from the in-memory snapshot, and only file changes trigger a
        // background rescan that replaces it.
        if !skill_watcher_started && !one_shot_mode {
            skill_watcher_started = true;
            match skill_watcher::start_skill_manifest_watcher(app.cli.no_skills) {
                Ok(watcher) => skill_watcher = watcher,
                Err(err) => eprintln!("[Warning] 技能热加载监听未启动：{err}"),
            }
        }

        // The watcher thread has already refreshed the completion cache; after input is
        // submitted, swap the driver's runtime snapshot so the following /skills
        // command and the next turn's routing also use the same fresh manifests.
        if let Some(watcher) = skill_watcher.as_mut()
            && let Some(updated) = watcher.take_latest()
        {
            *skill_manifests = updated;
        }

        if allow_commands
            && try_handle_interactive_command(app, &question, agent_manifests, skill_manifests)?
        {
            // For /skills <name> <rest>, the parsed rest replaces the question and the
            // conversation continues.
            if let Some(forced) = app.forced_question.take() {
                (question, forced_user_request) = forced.into_turn_parts();
            } else {
                if handle_post_command(app, &mut should_quit) {
                    return Ok(());
                }
                continue;
            }
        }

        // The /memo command needs to call the model asynchronously to organize content,
        // so it is handled separately here.
        if allow_commands && commands::memo::try_handle_memo_command(app, &question).await? {
            should_quit = false;
            continue;
        }

        if !one_shot_mode && reply_selectors.is_empty() {
            // The title depends only on the input the user already submitted, so it
            // should not wait for the first model response. Dispatch the background
            // generation task here immediately, before MCP init, image preprocessing,
            // and the main request; once written to the store, the prompt update
            // channel notifies the frontend, and later request headers read the latest
            // title directly.
            turn_runtime::maybe_generate_session_title_for_input(
                app,
                forced_user_request.as_deref().unwrap_or(&question),
            )
            .await;
        }

        // ── Goal mode wait state ──
        // After the user types `/goal`, the next non-slash message becomes the goal
        // content. It is wrapped into a goal prompt sent to the LLM while goal_mode is
        // updated.
        if app.goal_mode.as_ref().map_or(false, |g| g.is_empty()) {
            let goal_text = question.clone();
            app.goal_mode = Some(goal_text.clone());
            question = commands::goal::build_goal_prompt(&goal_text);
        }

        if note_search::note_search_interactive_mode(&app.cli) {
            match note_search::handle_note_search_interactive_turn(
                app,
                &question,
                history_count,
                &reply_selectors,
            )
            .await
            {
                Ok(()) => {}
                Err(err) => {
                    if let Some(draft) = reply_draft.as_ref()
                        && let Some(editor) = app.prompt_editor.as_mut()
                    {
                        editor.set_prefill(draft.clone());
                        editor.set_status_message(err.to_string());
                    }
                    crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                        "[Error] 当前轮 notebook 检索失败：{err}"
                    ));
                    crate::ai::stream::side_note_input::print_output_stderr_line(
                        "[Info] 会话保持运行，请继续输入下一条消息。",
                    );
                }
            }
            should_quit = false;
            continue;
        }

        ensure_session_work_lease(
            &mut session_work_lease,
            &app.session_history_file,
            &app.session_id,
        )?;

        if !one_shot_mode {
            try_finalize_mcp_preload(
                app,
                mcp_client,
                &mcp_probe,
                &mut mcp_initialized,
                &mut mcp_preload_task,
            )
            .await;
        }

        ensure_mcp_initialized_for_turn(
            app,
            mcp_client,
            &mcp_probe,
            &mut mcp_initialized,
            &mut mcp_preload_task,
        )
        .await;

        let precomputed_ocr = if reply_selectors.is_empty()
            && !app.attached_image_files.is_empty()
            && !crate::ai::models::is_vl_model(&app.current_model)
        {
            // When a non-VL model receives attached images, the main agent no longer
            // calls the OCR tool directly; instead a subagent pinned to a VL model
            // parses the images, then control returns to the main agent.
            let image_parse_ctx = runtime_ctx::DriverContext::from_app_snapshot(
                app,
                mcp_client.clone(),
                skill_manifests.clone(),
                agent_manifests.clone(),
            );
            runtime_ctx::DRIVER_CTX
                .scope(
                    image_parse_ctx,
                    crate::ai::driver::model::parse_attached_images_via_subagent(
                        mcp_client,
                        &app.config.vl_default_model,
                        &app.attached_image_files,
                    ),
                )
                .await
                .ok()
                .flatten()
        } else {
            None
        };
        let has_usable_ocr_for_images = precomputed_ocr
            .as_ref()
            .map(|ocr| ocr.has_usable_text())
            .unwrap_or(false);
        let next_model = resolve_model_for_input(app, has_usable_ocr_for_images, &mut question);
        app.current_model = next_model.clone();

        {
            let mut os = app.os.lock().unwrap();
            os.begin_foreground(
                "foreground".to_string(),
                question.clone(),
                10,
                usize::MAX,
                None,
            );
        }

        let original_history_file = app.session_history_file.clone();

        crate::ai::types::clear_stream_cancel(app);
        crate::ai::tools::registry::common::clear_tool_cancel();

        {
            let mut os = app.os.lock().unwrap();
            if os.process_pending_signals() {
                app.session_history_file = original_history_file;
                continue;
            }
        }

        let fg_pid = {
            let os = app.os.lock().unwrap();
            os.current_process_id()
        };

        let driver_ctx = runtime_ctx::DriverContext::from_app_snapshot(
            app,
            mcp_client.clone(),
            skill_manifests.clone(),
            agent_manifests.clone(),
        );

        hooks::run_lifecycle_hook(hooks::HookEvent::TurnStart, None, None);
        let persona_memory_path = app.current_persona_memory_file();

        let turn_outcome = runtime_ctx::DRIVER_CTX
            .scope(
                driver_ctx,
                runtime_ctx::PERSONA_MEMORY_PATH.scope(
                    persona_memory_path,
                    TASK_PID.scope(fg_pid, async {
                        let outcome = turn_runtime::run_turn_with_forced_followup(
                            app,
                            mcp_client,
                            &*skill_manifests,
                            history_count,
                            question,
                            forced_user_request,
                            question_from_pending_side_note,
                            attachments_text,
                            reply_selectors,
                            next_model,
                            precomputed_ocr,
                            None,
                            one_shot_mode,
                            should_quit,
                        )
                        .await;
                        (outcome, runtime_ctx::active_skill_names())
                    }),
                ),
            )
            .await;

        let (turn_outcome, active_skill_names) = turn_outcome;
        if turn_outcome.is_ok()
            && let Some(pid) = fg_pid
        {
            let mut os = app.os.lock().unwrap();
            if let Some(process) = os.get_process_mut(pid) {
                store_resume_skill_names(process, &active_skill_names);
            }
        }

        hooks::run_lifecycle_hook(hooks::HookEvent::TurnEnd, None, None);

        match turn_outcome {
            Ok(outcome) => {
                let mut os = app.os.lock().unwrap();
                let current_pid = os.current_process_id();
                let (should_terminate, termination_result) = if let Some(pid) = current_pid {
                    let outcome_tag = classify_process_outcome(&**os, pid);
                    record_scheduler_outcome(os.as_mut(), pid, outcome_tag);
                    finalize_turn_quota(os.as_mut(), pid)
                } else {
                    (true, "Completed".to_string())
                };

                if should_terminate {
                    if let Some(pid) = current_pid {
                        terminate_and_cleanup(os.as_mut(), pid, termination_result, false);
                    }
                }

                let restarted = os.check_daemon_restart();
                if !restarted.is_empty() {
                    use colored::Colorize;
                    for pid in &restarted {
                        crate::ai::driver::print::print_line(&format!(
                            "{} Daemon process {} restarted.",
                            "[OS]".bright_blue().bold(),
                            pid
                        ));
                    }
                }

                if os.is_round_robin() && os.has_ready() {
                    os.requeue_current();
                }
                outcome
            }
            Err(err) => {
                if let Some(draft) = reply_draft {
                    if let Some(editor) = app.prompt_editor.as_mut() {
                        editor.set_prefill(draft);
                    }
                }
                let result = format!("Failed: {}", err);
                let dead_pid = fg_pid.or_else(|| app.os.lock().unwrap().current_process_id());
                if let Some(pid) = dead_pid {
                    // A dead foreground must not leave subagents running: they would keep mutating
                    // the workspace, and the next turn could adopt them and continue abandoned work.
                    crate::ai::tools::task_tools::destroy_pending_tasks_of_dead_foreground(
                        &app.os,
                        &app.session_id,
                        pid,
                        &result,
                    );
                }
                let mut os = app.os.lock().unwrap();
                if let Some(pid) = fg_pid {
                    record_scheduler_outcome(os.as_mut(), pid, DispatchOutcomeTag::Failed);
                    terminate_and_cleanup(os.as_mut(), pid, result, true);
                } else {
                    os.terminate_current(result);
                }
                drop(os);
                app.session_history_file = original_history_file;
                crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                    "[Error] 当前轮请求失败：{}",
                    err
                ));
                if one_shot_mode || should_quit {
                    cleanup_one_shot(app);
                    return Err(err);
                }
                crate::ai::stream::side_note_input::print_output_stderr_line(
                    "[Info] 会话保持运行，请继续输入下一条消息。\n",
                );
                should_quit = false;
                continue;
            }
        };
        app.session_history_file = original_history_file;
        // Cooperative yields such as task_wait / tool_wait make this turn's run_turn
        // return `Continue`, with the foreground process parked in Waiting until a
        // background subagent writes back results and wakes it. In one-shot mode
        // `should_quit` is always true; exiting here would kill the process the moment
        // the subagent has not yet been scheduled (the subagent stays in Ready
        // forever). So: as long as this turn yielded (Continue) and an unterminated
        // foreground process is still waiting, keep looping so the scheduler dispatches
        // the subagent, collects results, and wakes the foreground to resume, exiting
        // only after the foreground truly produces its final answer.
        let parked_awaiting_subagents =
            matches!(turn_outcome, Ok(turn_runtime::TurnOutcome::Continue))
                && has_pending_foreground_process(app);
        // A serve child stays alive for another model iteration when either the
        // side-note queue or the talk inbox still holds foreground mail.
        let serve_follow_up_for_pending_queues = one_shot_mode
            && !defer_queued_input(app, crate::ai::background::is_serve_child())
            && !crate::ai::background::serve_output_complete()
            && can_flush_foreground_side_notes(
                one_shot_mode,
                crate::ai::background::is_serve_child(),
                crate::ai::driver::side_note::current_target_id().is_some(),
            )
            && (crate::ai::driver::side_note::has_pending_side_notes(
                &app.session_history_file,
                None,
            ) || crate::ai::driver::talk::has_pending_talk(&app.session_history_file));
        if serve_follow_up_for_pending_queues && !parked_awaiting_subagents {
            continue;
        }
        if (matches!(turn_outcome, Ok(turn_runtime::TurnOutcome::Quit)) || should_quit)
            && !parked_awaiting_subagents
        {
            if !one_shot_mode {
                for obs in app.observers.iter_mut() {
                    if obs.is_poisoned() {
                        continue;
                    }
                    let obs_name = obs.name().to_string();
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        obs.on_conversation_end();
                    }))
                    .is_err()
                    {
                        eprintln!(
                            "[Warning] observer '{}' panicked in on_conversation_end; disabling.",
                            obs_name
                        );
                        obs.mark_poisoned();
                    }
                }
            }
            hooks::run_lifecycle_hook(hooks::HookEvent::SessionEnd, None, None);
            cleanup_one_shot(app);
            return Ok(());
        }
        // ── --auto-talk cost cap ──
        // Every completed turn counts; the loop exits here instead of
        // returning to a (nonexistent) input box. An explicit model Quit
        // still exits via the check above.
        if auto_talk {
            auto_turns += 1;
            if auto_turns >= auto_talk_limits.max_turns {
                println!(
                    "[talk] auto-talk reached {} turns; exiting session '{}'.",
                    auto_talk_limits.max_turns, app.session_id
                );
                cleanup_one_shot(app);
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod wait_window_tests {
    use super::wait_window_needs_side_note_listener;

    /// The wait-window listener decision truth table: a parked foreground
    /// process needs the listener in any mode; background subagents in flight
    /// need it only in interactive mode (one-shot has no input box to protect).
    #[test]
    fn wait_window_listener_decision_truth_table() {
        // Parked foreground (e.g. after `task_wait` PARKED): listener on, any mode.
        assert!(wait_window_needs_side_note_listener(true, false, false));
        assert!(wait_window_needs_side_note_listener(true, true, false));
        // Background subagents in flight, interactive mode: listener on.
        assert!(wait_window_needs_side_note_listener(false, false, true));
        // Background subagents in flight, one-shot mode: no input box, so off.
        assert!(!wait_window_needs_side_note_listener(false, true, true));
        // Nothing pending: off.
        assert!(!wait_window_needs_side_note_listener(false, false, false));
    }

    #[cfg(unix)]
    #[test]
    fn session_work_lease_remains_held_across_yield_and_resume() {
        use aios_kernel::flock::{
            TurnLease, TurnLeaseProbe, probe_session_work_lease, probe_turn_lease,
        };
        let root = std::env::temp_dir().join(format!("driver-work-{}", uuid::Uuid::new_v4()));
        let history = root.join("session.sqlite");
        let mut work = None;
        super::ensure_session_work_lease(&mut work, &history, "session").unwrap();
        let turn = TurnLease::acquire(&history, "session").unwrap();
        assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Held);
        drop(turn);
        assert_eq!(probe_turn_lease(&history), TurnLeaseProbe::Free);
        assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Held);
        // Scheduler wakes and resume reuse the original file description.
        super::ensure_session_work_lease(&mut work, &history, "session").unwrap();
        assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Held);
        let resumed_turn = TurnLease::acquire(&history, "session").unwrap();
        drop(resumed_turn);
        assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Held);
        drop(work.take());
        assert_eq!(probe_session_work_lease(&history), TurnLeaseProbe::Free);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn session_work_lease_acquisition_failure_is_not_silenced() {
        use aios_kernel::flock::SessionWorkLease;
        let root = std::env::temp_dir().join(format!("driver-work-{}", uuid::Uuid::new_v4()));
        let history = root.join("session.sqlite");
        let held = SessionWorkLease::acquire(&history, "session").unwrap();
        let mut work = None;
        let error = super::ensure_session_work_lease(&mut work, &history, "session").unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
        assert!(work.is_none());
        drop(held);
        super::ensure_session_work_lease(&mut work, &history, "session").unwrap();
        drop(work);
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod wake_ready_results_tests {
    use super::*;

    #[test]
    fn merge_ready_results_flag_off_preserves_wakeup_prompt_bytes() {
        let mailbox = vec![
            "[EVENT_WAKE]\nCompleted event ids: evt_7".to_string(),
            "side note".to_string(),
        ];
        let original = format_wakeup_prompt(7, "original goal", &mailbox);
        let unchanged = merge_ready_results_into_wakeup(original.clone(), false, true, || {
            panic!("disabled merging must never collect results")
        });
        assert_eq!(unchanged, (original, false));
    }

    #[test]
    fn merge_ready_results_no_ready_leaves_wakeup_prompt_unchanged() {
        let original = format_wakeup_prompt(7, "original goal", &["[EVENT_WAKE]".to_string()]);
        let unchanged = merge_ready_results_into_wakeup(original.clone(), true, true, || Ok(None));
        assert_eq!(unchanged, (original, false));
        let non_event = "[Process 7 Resumed] Goal: original goal\nContinue execution.".to_string();
        let unchanged = merge_ready_results_into_wakeup(non_event.clone(), true, false, || {
            panic!("a non-event wake must not collect task results")
        });
        assert_eq!(unchanged, (non_event, false));
    }

    #[test]
    fn scheduler_resume_origin_uses_collection_state_for_wait_guidance() {
        let notice = format_wakeup_prompt(
            7,
            "Original goal",
            &["[EVENT_WAKE] task completed\n[IPC from 8] [TASK_RESULTS_READY]".into()],
        );
        for ready in [false, true] {
            let (question, results_delivered) =
                merge_ready_results_into_wakeup(notice.clone(), true, true, || {
                    Ok(
                        ready.then(|| crate::ai::tools::task_tools::TaskWakeupResults {
                            collected_task_ids: vec!["task_ready".into()],
                            rendered: "Ready worker output".into(),
                        }),
                    )
                });
            assert!(question.contains("[IPC from 8] [TASK_RESULTS_READY]"));
            let guidance =
                process_context::wakeup_task_guidance(results_delivered, |_| true).unwrap();
            assert_eq!(guidance.contains("have already been delivered"), ready);
            assert_eq!(guidance.contains("re-call `task_wait`"), !ready);
        }
    }

    #[test]
    fn merge_ready_results_appends_delivery_after_event_mail() {
        let mailbox = "[EVENT_WAKE]\nRecommended next action: re-call task_wait.".to_string();
        let original = format_wakeup_prompt(7, "original goal", &[mailbox.clone()]);
        let full_result = "[task_id=ready]\nFAILED\nFailure reason: full error\nPartial output:\nfull result body";
        let (merged, results_delivered) =
            merge_ready_results_into_wakeup(original.clone(), true, true, || {
                Ok(Some(crate::ai::tools::task_tools::TaskWakeupResults {
                    collected_task_ids: vec!["ready".into()],
                    rendered: full_result.into(),
                }))
            });
        assert!(results_delivered);
        assert!(merged.starts_with(&original));
        assert!(merged.contains(&mailbox));
        assert!(
            merged.find("[EVENT_WAKE]").unwrap() < merged.find("[TASK_RESULTS_READY]").unwrap()
        );
        assert_eq!(merged.matches(full_result).count(), 1);
        assert!(merged.contains("Already collected task_ids: [ready]"));
        assert!(merged.contains("Delivery is not integration"));
        assert!(
            merged.contains("do not re-call `task_wait` just to collect these delivered results")
        );
    }
}

#[cfg(test)]
mod tests;
