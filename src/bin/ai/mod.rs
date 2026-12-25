#![cfg_attr(not(all(feature = "serve", test)), allow(dead_code))]
mod agents;
mod background;
mod terminal_session;
mod cli;
mod config;
pub mod config_schema;
mod driver;
mod errors;
mod exe_path;
mod files;
mod front_matter;
mod history;
mod knowledge;
mod mcp;
mod middleware;
mod model_names;
mod models;
mod path_utils;
mod persona;
mod pipeline;
mod plugins;
mod ports;
mod prompt;
mod provider;
mod request;
mod request_protocol;
#[cfg(any(feature = "serve", feature = "serve-client"))]
pub(in crate::ai) mod serve;
mod serve_confirm;
mod session_mcp;
mod shell_quote;
mod skills;
mod stream;
mod theme;
pub(crate) mod tools;
mod types;
mod write_roots;

/// Kill child processes owned by persistent command sessions. The caller owns
/// the process-exit path; sessions have no other way to outlive a normal exit
/// cleanly because they are stored in a process-global registry.
pub(crate) fn shutdown_command_sessions() {
    tools::storage::command_session::shutdown_all();
}

pub(crate) fn shutdown_command_sessions_best_effort() {
    tools::storage::command_session::shutdown_all_best_effort();
}

/// Whole seconds since the Unix epoch; `0` when the system clock reads before
/// the epoch. The one wall-clock helper for the `ai` runtime.
pub(crate) fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(in crate::ai) use rust_tools_macros::{agent_hang_debug, agent_hang_span};

#[cfg(test)]
mod tests;

// Install the rustls ring crypto provider before any test in this binary
// runs. Test processes have no main(), and reqwest (built with
// rustls-no-provider, see root Cargo.toml) panics at Client::build() when no
// crypto provider is installed. #[ctor] runs before the test harness starts.
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn install_rustls_provider_for_tests() {
    rust_tools::ensure_rustls_provider();
}

#[cfg(test)]
mod test_support {
    use std::sync::{LazyLock, Mutex};

    pub(super) static ENV_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
}

/// Synchronous entry point: decides whether to enter background mode before creating
/// the tokio runtime. Background mode does not fork: the parent re-execs a fresh
/// `a --daemon-child <session>` as the daemon via posix_spawn (see
/// `background::spawn_daemon_child`), avoiding fork carrying the parent's
/// half-initialized CF/os_log/objc state into the child.
pub fn entry() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().collect();
    if cli::try_complete_subagent_models(&args, std::io::stdout().lock()) {
        return Ok(());
    }

    // Serve-mode chunk streaming handoff: no-op unless this process was
    // spawned by the serve SSE endpoint with `A_SERVE_LIVE_FIFO` set.
    background::open_serve_live_fifo_from_env();
    // Serve-child marker: no-op unless spawned by either serve turn endpoint
    // with `A_SERVE_CHILD` set. Read (and scrubbed) here alongside the FIFO
    // handoff so the flag is settled before any thread spawns.
    background::mark_serve_child_from_env();
    // Internal helper used only by a live side-note `/bg` handoff. It is a fresh
    // process so it can safely resume the still-running parent without inheriting
    // the parent's runtime state; it must not parse normal CLI arguments.
    if let Some(code) = terminal_session::prepare_entry(&mut args)? {
        std::process::exit(code);
    }
    if args.get(1).map(String::as_str) == Some("--resume-detached-parent") {
        if args.len() != 2 {
            return Err("--resume-detached-parent is an internal command".into());
        }
        return background::resume_detached_parent();
    }

    // Internal stdio MCP server exposing the read-only session tools to
    // external subagent backends. It must not parse normal CLI args.
    if args.get(1).map(String::as_str) == Some("--session-mcp-server") {
        if args.len() != 3 {
            return Err(
                "--session-mcp-server is an internal command: expects <history-file>".into(),
            );
        }
        return session_mcp::run(&args[2]);
    }

    // Internal daemon marker for `a --serve-start`: the parent re-execs
    // `<exe> --serve-detached --serve [--serve-bind <addr>]`; strip it here so
    // the child parses the rest normally, then detaches below like the
    // `--daemon-child` worker.
    let serve_detached = args.get(1).map(String::as_str) == Some("--serve-detached");
    if serve_detached {
        args.remove(1);
    }

    // Internal daemon marker: the background-mode parent prepends
    // `--daemon-child <session_id>` to the arguments; strip it here, parse the rest
    // normally, then route to the daemon child entry point
    // (`background::run_background_child`).
    let daemon_session = if args.get(1).map(String::as_str) == Some("--daemon-child") {
        let sid = args.get(2).cloned();
        args.drain(1..3);
        sid
    } else {
        None
    };

    // The freshly exec'd children (`--daemon-child` worker and `--serve-detached`
    // server alike) must establish their own session before parsing the
    // CLI / creating the runtime. `process_group(0)` is not a substitute: it only
    // sets the PGID and would make `setsid` fail.
    if daemon_session.is_some() || serve_detached {
        background::detach_daemon_session()?;
    }

    let mut cli = cli::try_parse_cli_args(args.clone().into_iter())?;

    // Attach before loading session history or creating a runtime: a live worker
    // remains the sole owner of its conversation and in-flight model request.
    if daemon_session.is_none()
        && !serve_detached
        && let Some(code) = terminal_session::maybe_run_client(&cli, &args)?
    {
        std::process::exit(code);
    }

    // `ai.prompt.pure_mode = true` starts with the pure agent unless this run
    // already names an agent or opts out with `--no-pure`. Applied after the
    // terminal-session attach decision so a persisted default never changes
    // attach eligibility, and before App construction so the agent preset,
    // session restore, and manifest activation all see the same selection.
    if cli.agent.is_none() && !cli.no_pure && config::pure_startup_default_enabled() {
        cli.agent = Some("pure".to_string());
    }

    if let Some(session_id) = daemon_session {
        return background::run_background_child(cli, session_id);
    }
    if cli.background {
        return background::run_background(cli);
    }
    if let Some(ref session_id) = cli.stop_session {
        if session_id.is_empty() {
            return Err("--stop 需要指定 session id，例如：a --stop <session-id>".into());
        }
        eprintln!("[stop] 正在停止 session {session_id}...");
        background::stop_background(session_id)?;
        return Ok(());
    }

    if cli.serve_tls_init {
        #[cfg(feature = "serve")]
        {
            return serve::run_serve_tls_init(&cli);
        }
        #[cfg(not(feature = "serve"))]
        {
            return Err("this binary was built without the `serve` feature; rebuild with --features serve".into());
        }
    }

    if cli.serve_start || cli.serve_stop || cli.serve_restart || cli.serve_status {
        #[cfg(feature = "serve")]
        {
            return serve::ctl::run_serve_ctl(&cli);
        }
        #[cfg(not(feature = "serve"))]
        {
            return Err("this binary was built without the `serve` feature; rebuild with --features serve".into());
        }
    }

    if cli.serve && (cli.serve_chat || cli.serve_sessions) {
        return Err("cannot combine --serve with --serve-chat/--serve-sessions; run the server in one terminal and the client in another".into());
    }
    if cli.serve_chat && cli.serve_sessions {
        return Err(
            "cannot combine --serve-chat and --serve-sessions; --serve-sessions already lists sessions non-interactively"
                .into(),
        );
    }
    if cli.serve_chat {
        #[cfg(any(feature = "serve", feature = "serve-client"))]
        {
            return serve::chat::run_serve_chat(cli);
        }
        #[cfg(not(any(feature = "serve", feature = "serve-client")))]
        {
            return Err("this binary was built without serve-chat support; rebuild with --features serve-client or serve".into());
        }
    }
    if cli.serve_sessions {
        #[cfg(any(feature = "serve", feature = "serve-client"))]
        {
            return serve::chat::run_serve_sessions(&cli);
        }
        #[cfg(not(any(feature = "serve", feature = "serve-client")))]
        {
            return Err("this binary was built without serve-sessions support; rebuild with --features serve-client or serve".into());
        }
    }
    if cli.serve {
        #[cfg(feature = "serve")]
        {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            return runtime.block_on(serve::run_serve(cli));
        }
        #[cfg(not(feature = "serve"))]
        {
            return Err("this binary was built without the `serve` feature; rebuild with --features serve".into());
        }
    }

    let one_shot = background::is_serve_child() || cli.one_shot_prompt_mode();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(driver::run_with_cli(cli));
    // A reader may outlive the display drain when a descendant holds its
    // pipe. One-shot exit gives the reader and persistence a shared deadline.
    // Ordinary usage telemetry is best-effort; only receipted usage can fail
    // the process when its exactly-once settlement remains incomplete.
    let deadline = std::time::Instant::now() + tools::task_tools::USAGE_SETTLEMENT_TIMEOUT;
    let settlement = tools::task_tools::flush_pending_usage_settlements(deadline, one_shot)
        .map_err(|error| {
            std::io::Error::other(format!(
                "[TokenUsage] shutdown left usage unsettled: {error}"
            ))
        });
    if one_shot {
        // Share the flush deadline with runtime shutdown. Work that exceeds
        // it can no longer hold the one-shot process open.
        runtime.shutdown_timeout(deadline.saturating_duration_since(std::time::Instant::now()));
    }
    background::cleanup_live_background_pid_file();
    if let Err(error) = settlement {
        if one_shot && result.is_ok() {
            shutdown_command_sessions_best_effort();
            return Err(error.into());
        }
        eprintln!("{error}");
    }
    result
}
