//! Background mode: detaches the agent from the terminal so the agent keeps
//! running after the terminal closes.
//!
//! Implementation: do not use libc::fork (fork copies the parent's
//! half-initialized CF/os_log/objc state into the child; once the background
//! task hits paths like getaddrinfo / Foundation it SIGBUSes / aborts — the
//! objc_initializeAfterForkError / "child side of fork pre-exec" crashes
//! previously seen under `-bg`). Instead, use posix_spawn to re-exec a fresh
//! `a --daemon-child <session>` process as the daemon (see
//! [`spawn_daemon_child`]). The module entry points are therefore synchronous:
//! the parent only spawns the child and redirects the standard streams; the
//! daemon child calls `setsid` before parsing the CLI to create its own
//! session, then runs the task.

use std::{
    ffi::CString,
    fs::File,
    io::{Read, Write},
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    path::{Path, PathBuf},
    process,
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicBool, AtomicI32, Ordering},
    },
    time::Duration,
};

use crate::ai::cli::ParsedCli;
use crate::ai::driver;

/// Guidance injected into a turn after it has lost its interactive terminal.
///
/// Keep this English because it is model-visible runtime context.
pub(crate) const BACKGROUND_CONTINUATION_NOTE: &str = "[Background mode] The user moved this session to the background. Continue the current task autonomously until it is actually complete. Do not wait for interactive input; investigate and use available tools to resolve issues, then produce the final result.";

/// The "do not stop midway" directive appended to a newly started `a -bg` task.
const BACKGROUND_DIRECTIVE: &str = BACKGROUND_CONTINUATION_NOTE;

/// The foreground process registers this only after a live `/bg` handoff has
/// succeeded. `entry` removes the file after the normal driver loop exits, matching
/// the cleanup performed by `run_background_child` for a fresh `a -bg` daemon.
static LIVE_BACKGROUND_PID_FILE: LazyLock<Mutex<Option<PathBuf>>> =
    LazyLock::new(|| Mutex::new(None));

static LIVE_BACKGROUND_ACTIVE: AtomicBool = AtomicBool::new(false);
static LIVE_STDIO_RELAY_ACTIVE: AtomicBool = AtomicBool::new(false);
static LIVE_ATTACH_TARGET_PID: AtomicI32 = AtomicI32::new(0);

/// The helper must give an interactive shell enough time to observe the stopped job,
/// reclaim the foreground process group, and print its prompt before the agent resumes.
const LIVE_BACKGROUND_RESUME_DELAY: Duration = Duration::from_millis(250);

/// Live-output FIFO for a real-time `/bg` handoff (see [`detach_live_session`]).
///
/// After the handoff stdout/stderr are drained by an in-process relay without
/// an output log. A named pipe lets [`attach_live_session`] watch new chunks
/// without persisting the stream on disk; chunks produced without an attached
/// reader are dropped.
static LIVE_OUTPUT_FIFO: LazyLock<Mutex<Option<LiveOutputFifo>>> =
    LazyLock::new(|| Mutex::new(None));

struct LiveOutputFifo {
    /// Writer fd, cached after the first successful open; dropped and reopened
    /// on demand when the attach reader goes away (EPIPE) — see
    /// [`publish_live_output`].
    fd: Option<OwnedFd>,
    path: PathBuf,
}

/// Session-scoped FIFO inode name (working-directory based, next to the
/// live-handoff `.pid` file, so a same-directory `a` re-entry can find both).
fn live_fifo_path_for_session(session_id: &str) -> PathBuf {
    PathBuf::from(format!("{session_id}.live"))
}

/// Parent-process entry for background mode (synchronous): spawns the daemon child before creating the tokio runtime.
///
/// If no task was passed positionally, read it while the TTY is still held.
/// [`spawn_daemon_child`] then re-execs the worker and the parent exits so the
/// shell regains control. The task body lives in [`run_background_child`].
pub(super) fn run_background(mut cli: ParsedCli) -> Result<(), Box<dyn std::error::Error>> {
    // Generate the session id (also used as the log file name).
    let session_id = cli
        .session
        .get_or_insert_with(|| uuid::Uuid::new_v4().to_string())
        .clone();

    // Background mode: prefer positional args as the task description; if none
    // is provided, read multi-line input interactively (while the TTY is still
    // held) before spawning the child — the child's stdin is redirected to
    // /dev/null, so interactive input is no longer possible there.
    if cli.args.is_empty() {
        match read_task_interactively(&cli, &session_id)? {
            Some(s) if !s.trim().is_empty() => cli.args = vec![s],
            _ => {
                eprintln!("[background] 输入为空，已取消。");
                return Ok(());
            }
        }
    }

    let log_path = std::path::PathBuf::from(format!("{session_id}.log"));

    // Before spawning, print the log location on the original terminal so the user can tail it for progress.
    eprintln!("[background] session id : {session_id}");
    eprintln!("[background] log file   : {}", log_path.display());
    eprintln!("[background] 正在脱离终端，关闭本终端不会影响 agent 运行。");

    spawn_daemon_child(&cli, &session_id, &log_path)?;

    process::exit(0)
}

/// Daemon child entry point: called by `ai::entry` when it detects `--daemon-child <session_id>`.
///
/// This process is freshly exec'd without any fork, so it does not inherit the
/// parent's half-initialized CF/os_log/objc state and cannot hit crashes like
/// `objc_initializeAfterForkError` or "child side of fork pre-exec".
pub(super) fn run_background_child(
    mut cli: ParsedCli,
    session_id: String,
) -> Result<(), Box<dyn std::error::Error>> {
    cli.session = Some(session_id.clone());

    // Append the "do not stop midway" directive to the user's question (next_question joins cli.args).
    cli.args.push(BACKGROUND_DIRECTIVE.to_string());

    let pid_path = pid_path_for_session(&session_id);
    write_pid_file(&pid_path)?;

    let result = {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;
        runtime.block_on(driver::run_with_cli(cli))
    };

    // Remove the PID marker once the driver returns, including driver errors.
    let _ = std::fs::remove_file(&pid_path);

    result
}

/// Move the already-running interactive process into the shell background without
/// replacing it or writing an output log.
///
/// A live turn has in-memory HTTP streams, scheduler state, and Tokio tasks, so it
/// cannot be transferred to the fresh child process used by `a -bg`. Forking that
/// state is unsafe on macOS because Objective-C/CoreFoundation may already be
/// initialized. Instead, a fresh minimal helper is spawned with `posix_spawn`; this
/// process redirects stdin to `/dev/null` and stdout/stderr to a relay pipe, ignores
/// terminal hangups, then stops itself with `SIGTSTP`. The shell observes the stopped
/// job and returns to its prompt; the helper sends `SIGCONT` shortly afterwards,
/// leaving this same process running as a background job with its active turn intact.
///
/// The caller must have released all terminal input ownership before invoking this
/// function. It is deliberately Unix-only, matching `a -bg`.
#[cfg(unix)]
pub(crate) fn detach_live_session(session_id: &str) -> std::io::Result<()> {
    let pid_path = pid_path_for_session(session_id);

    // Start the resume helper and publish the PID before redirecting streams;
    // failure here leaves the original terminal descriptors intact.
    spawn_resume_helper()?;
    write_pid_file(&pid_path)?;

    // Best-effort: opening the live-output FIFO before the stop lets a later
    // `a` re-entry watch this session; a failure only disables watching. Do
    // this before stdout/stderr are redirected to the relay so the warning is visible.
    if let Err(err) = open_live_output_fifo(session_id) {
        eprintln!("[background] warning: cannot open live output pipe: {err}");
    }

    eprintln!(
        "[background] session {session_id} will continue in the shell background (no log file)."
    );
    if let Err(err) = redirect_standard_streams_for_live_background() {
        let _ = std::fs::remove_file(&pid_path);
        close_live_output_fifo();
        return Err(err);
    }
    ignore_terminal_hangups();

    {
        let mut registered = LIVE_BACKGROUND_PID_FILE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *registered = Some(pid_path);
    }
    LIVE_BACKGROUND_ACTIVE.store(true, Ordering::Relaxed);

    // `raise(SIGTSTP)` stops every thread in this process. It returns only after the
    // helper has resumed us with SIGCONT, so the caller can immediately enqueue the
    // background-continuation side note without interrupting the active model request.
    if unsafe { libc::raise(libc::SIGTSTP) } != 0 {
        cleanup_live_background_pid_file();
        LIVE_BACKGROUND_ACTIVE.store(false, Ordering::Relaxed);
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn detach_live_session(_session_id: &str) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "live background handoff is unix-only",
    ))
}

/// Internal entry point for the freshly spawned helper. It deliberately obtains the
/// parent PID itself rather than accepting a PID argument, so this internal command
/// cannot be used to signal an arbitrary process.
#[cfg(unix)]
pub(super) fn resume_detached_parent() -> Result<(), Box<dyn std::error::Error>> {
    let parent = unsafe { libc::getppid() };
    if parent <= 1 {
        return Err("live background helper lost its parent before it could resume it".into());
    }
    std::thread::sleep(LIVE_BACKGROUND_RESUME_DELAY);
    if unsafe { libc::kill(parent, libc::SIGCONT) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn resume_detached_parent() -> Result<(), Box<dyn std::error::Error>> {
    Err("live background helper is unix-only".into())
}

/// Delete the current process's live-handoff PID file after the foreground driver
/// eventually finishes. Fresh `a -bg` children use their own local cleanup instead.
pub(super) fn cleanup_live_background_pid_file() {
    LIVE_BACKGROUND_ACTIVE.store(false, Ordering::Relaxed);
    LIVE_STDIO_RELAY_ACTIVE.store(false, Ordering::Relaxed);
    let pid_path = LIVE_BACKGROUND_PID_FILE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    if let Some(pid_path) = pid_path {
        let _ = std::fs::remove_file(&pid_path);
        // The live `/bg` handoff wrote a suspended-session binding keyed by the
        // terminal; this process is the session's only runner, so its exit means
        // the session is over. Drop the binding, otherwise a later terminal that
        // reuses the same key would silently resume a finished session. On the
        // handoff-failure path the binding was already rolled back, so this is a
        // no-op there. SIGKILL skips this cleanup and leaves the binding in place.
        if let Some(session_id) = pid_path.file_stem().and_then(|s| s.to_str()) {
            let _ = crate::ai::history::SuspendedSessionStore::new()
                .remove_for_session(session_id, None);
        }
    }
    // Also close the live-output FIFO and remove its inode, so a subsequent
    // `a` re-entry never attaches to a stale pipe after this process exits.
    close_live_output_fifo();
}

/// Create (or reuse) the FIFO inode this process publishes live output into
/// after a real-time `/bg` handoff. The writer fd is deliberately NOT opened
/// here: on macOS an `O_WRONLY|O_NONBLOCK` FIFO open fails with ENXIO while no
/// reader holds the pipe, which `publish_live_output` uses as the exact
/// "nobody is attached" signal.
#[cfg(unix)]
fn open_live_output_fifo(session_id: &str) -> std::io::Result<()> {
    let path = live_fifo_path_for_session(session_id);
    let c_path = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "fifo path contains NUL")
    })?;
    if unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) } != 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(err);
        }
    }
    let mut guard = LIVE_OUTPUT_FIFO.lock().unwrap_or_else(|p| p.into_inner());
    *guard = Some(LiveOutputFifo { fd: None, path });
    Ok(())
}

#[cfg(not(unix))]
fn open_live_output_fifo(_session_id: &str) -> std::io::Result<()> {
    Ok(())
}

/// Best-effort raw assistant-text publishing with nonblocking pipe writes.
/// Chunks are dropped when no reader is attached. A live `/bg` stdio relay
/// and serve streaming both own their output and bypass this path.
pub(crate) fn publish_live_output(text: &str) {
    if text.is_empty() {
        return;
    }
    if LIVE_STDIO_RELAY_ACTIVE.load(Ordering::Relaxed) {
        // After live `/bg` handoff stdout/stderr are already mirrored through the
        // relay pipe. Suppress legacy assistant-chunk publishing to avoid
        // duplicating visible assistant text on reattach.
        return;
    }
    if serve_live_streaming() {
        if SERVE_LIVE_DELTA.load(Ordering::Relaxed) {
            publish_serve_frame(ServeLiveKind::Delta, text);
        }
        return;
    }
    publish_live_output_bytes(text.as_bytes());
}

/// Publish the accepted assistant body to a serve client. The driver may have
/// streamed provisional prose earlier, so this replaces the whole remote body
/// with the final accepted text (an empty replacement clears rejected prose).
pub(crate) fn publish_committed_serve_output(text: &str) {
    for (kind, payload) in serve_body_frames(text) {
        publish_serve_frame(kind, payload);
    }
}

/// Publish complete backend messages as deltas, allowing the FIFO reader time
/// to drain when a single message spans several frames.
pub(crate) fn publish_serve_proxy_delta(text: &str, input_message_id: Option<i64>) {
    let (kind, prefix) = input_message_id.map_or((ServeLiveKind::Delta, String::new()), |id| {
        (ServeLiveKind::ProxyDelta, format!("{id}\n"))
    });
    for chunk in serve_payload_chunks_with_limit(text, MAX_SERVE_FRAME_BYTES - prefix.len()) {
        let payload = if prefix.is_empty() {
            std::borrow::Cow::Borrowed(chunk)
        } else {
            std::borrow::Cow::Owned(format!("{prefix}{chunk}"))
        };
        if !write_serve_frame_inner(kind, &payload, true) {
            break;
        }
    }
}

/// Frame plan for the committed body. A client applies `replace` to the whole
/// body, so a body that does not fit one atomic frame must be tagged as a
/// start/chunk/end sequence for the serve decoder to reassemble; sending bare
/// `Replace` fragments would make each fragment overwrite the previous one and
/// leave only the tail visible.
pub(crate) fn serve_body_frames(text: &str) -> Vec<(ServeLiveKind, &str)> {
    let chunks = serve_payload_chunks(text);
    if chunks.len() <= 1 {
        return vec![(ServeLiveKind::Replace, text)];
    }
    let last = chunks.len() - 1;
    chunks
        .into_iter()
        .enumerate()
        .map(|(index, chunk)| {
            let kind = if index == 0 {
                ServeLiveKind::ReplaceStart
            } else if index == last {
                ServeLiveKind::ReplaceEnd
            } else {
                ServeLiveKind::ReplaceChunk
            };
            (kind, chunk)
        })
        .collect()
}

/// Payload slices of at most [`MAX_SERVE_FRAME_BYTES`], each boundary backed up
/// to a char boundary: one frame is one atomic pipe write, and a frame never
/// splits a character.
fn serve_payload_chunks(text: &str) -> Vec<&str> {
    serve_payload_chunks_with_limit(text, MAX_SERVE_FRAME_BYTES)
}

fn serve_payload_chunks_with_limit(text: &str, limit: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        let mut end = (start + limit).min(text.len());
        while end < text.len() && !text.is_char_boundary(end) {
            end -= 1;
        }
        chunks.push(&text[start..end]);
        start = end;
    }
    chunks
}

fn publish_live_output_bytes(bytes: &[u8]) {
    let _ = publish_live_output_bytes_impl(bytes, false);
}

fn publish_live_output_bytes_impl(bytes: &[u8], wait_for_reader: bool) -> bool {
    if bytes.is_empty() {
        return true;
    }
    let mut guard = LIVE_OUTPUT_FIFO.lock().unwrap_or_else(|p| p.into_inner());
    let Some(fifo) = guard.as_mut() else {
        return false;
    };
    if fifo.fd.is_none() {
        // Open the writer on demand. On macOS an O_WRONLY|O_NONBLOCK FIFO open
        // fails with ENXIO while no reader holds the pipe: exactly the
        // "nobody is attached" signal, so the chunk is dropped, never queued.
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&fifo.path)
        {
            Ok(fd) => fifo.fd = Some(fd.into()),
            Err(_) => return false,
        }
    }
    let mut written = 0usize;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while written < bytes.len() {
        // Rust's std ignores SIGPIPE, so EPIPE (reader gone) is a plain error.
        let n = unsafe {
            libc::write(
                fifo.fd.as_ref().expect("fd set above").as_raw_fd(),
                bytes[written..].as_ptr().cast(),
                bytes.len() - written,
            )
        };
        if n <= 0 {
            let error = std::io::Error::last_os_error().raw_os_error();
            if error == Some(libc::EINTR) {
                continue;
            }
            if wait_for_reader
                && error == Some(libc::EAGAIN)
                && std::time::Instant::now() < deadline
            {
                let mut poll = libc::pollfd {
                    fd: fifo.fd.as_ref().expect("fd set above").as_raw_fd(),
                    events: libc::POLLOUT,
                    revents: 0,
                };
                // A connected reader can drain a large structured result between atomic writes.
                if unsafe { libc::poll(&mut poll, 1, 100) } >= 0 {
                    continue;
                }
            }
            if error == Some(libc::EPIPE) {
                // The attach reader closed: drop the cached fd so the next
                // chunk re-probes (and finds ENXIO until a new reader attaches).
                fifo.fd = None;
            }
            return false;
        }
        written += n as usize;
    }
    true
}

/// Internal FIFO handoff from `serve::post_turn_sse`: the SSE endpoint
/// pre-creates a per-turn pipe before spawning its one-shot child.
/// [`publish_serve_frame`] and [`publish_serve_json_frame`] write framed events
/// for the daemon to forward to the client.
pub(crate) const SERVE_LIVE_FIFO_ENV: &str = "A_SERVE_LIVE_FIFO";
/// Opt-in marker accompanying [`SERVE_LIVE_FIFO_ENV`]: publish provisional
/// assistant text as append-only `Delta` frames instead of withholding it.
pub(crate) const SERVE_LIVE_DELTA_ENV: &str = "A_SERVE_LIVE_DELTA";

/// Marker for any one-shot child spawned by `serve` (both the SSE and the
/// plain turn endpoints). Unlike [`SERVE_LIVE_FIFO_ENV`], it is set even when
/// no live FIFO exists, so serve children can skip work that would otherwise
/// hold the server's per-session lock (model session titles) without changing
/// local CLI behavior. Skipped work is not dropped: the serve daemon generates
/// the session title itself once the child has been reaped and the lock
/// released. Never set by users; only by `serve`.
pub(crate) const SERVE_CHILD_ENV: &str = "A_SERVE_CHILD";
pub(crate) const SERVE_SSE_CHILD_VALUE: &str = "sse";
pub(crate) const SERVE_NATIVE_SKILL_PREFIX_ENV: &str = "A_SERVE_NATIVE_SKILL_PREFIX";
pub(crate) const SERVE_PROXY_BACKEND_PREFIX_ENV: &str = "A_SERVE_PROXY_BACKEND_PREFIX";
pub(crate) const SERVE_PROXY_IMAGES_ENV: &str = "A_SERVE_PROXY_IMAGES";

/// Display width (in columns) of the client that renders a serve turn's
/// output. The daemon passes the width the client reported with its turn
/// request: a turn child's own stdout is a pipe, so no local probe can
/// report the width of the terminal the user actually sees, and the child
/// would lay its rows out for a much narrower screen. Never set by users;
/// only by `serve`.
pub(crate) const SERVE_TERM_COLS_ENV: &str = "A_SERVE_TERM_COLS";

/// PID of the serve-spawned turn process. Unlike [`SERVE_CHILD_ENV`], this is
/// intentionally inherited by tool subprocesses so a serve management command
/// can defer a daemon restart until the turn that requested it has exited.
pub(crate) const SERVE_TURN_OWNER_PID_ENV: &str = "A_SERVE_TURN_OWNER_PID";

/// Set while this process is a serve-spawned turn child (see [`SERVE_CHILD_ENV`]).
static SERVE_CHILD: AtomicBool = AtomicBool::new(false);
static SERVE_SSE_CHILD: AtomicBool = AtomicBool::new(false);
static SERVE_NATIVE_SKILL_PREFIX: AtomicBool = AtomicBool::new(false);
static SERVE_PROXY_BACKEND_PREFIX: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static SERVE_PROXY_IMAGES: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Whether this process runs as a serve-spawned turn child.
pub(crate) fn is_serve_child() -> bool {
    SERVE_CHILD.load(Ordering::Relaxed)
}

/// SSE can recover the proxy transcript from history even without a live FIFO.
pub(crate) fn is_serve_sse_child() -> bool {
    SERVE_SSE_CHILD.load(Ordering::Relaxed)
}

pub(crate) fn serve_prompt_has_native_skill_prefix() -> bool {
    SERVE_NATIVE_SKILL_PREFIX.load(Ordering::Relaxed)
}

pub(crate) fn serve_proxy_images() -> Option<&'static str> {
    SERVE_PROXY_IMAGES.get().map(String::as_str)
}

/// Test-only control for the serve-child marker; production sets it once at
/// process entry via [`mark_serve_child_from_env`].
#[cfg(test)]
pub(crate) fn set_serve_child_for_test(value: bool) {
    SERVE_CHILD.store(value, Ordering::Relaxed);
}

/// Read [`SERVE_CHILD_ENV`] / [`SERVE_CONFIRM_ENV`] once at process entry and
/// scrub them, mirroring [`open_serve_live_fifo_from_env`]: exec'd
/// grandchildren (MCP servers, nested tool processes, re-exec'd daemons) must
/// not inherit those role markers. Tool subprocesses intentionally inherit
/// [`SERVE_TURN_OWNER_PID_ENV`] so a restart can be deferred safely.
pub(crate) fn mark_serve_child_from_env() {
    let serve_child = std::env::var(SERVE_CHILD_ENV).ok();
    if let Some(kind) = &serve_child {
        SERVE_CHILD.store(true, Ordering::Relaxed);
        SERVE_SSE_CHILD.store(kind == SERVE_SSE_CHILD_VALUE, Ordering::Relaxed);
        SERVE_NATIVE_SKILL_PREFIX.store(
            std::env::var_os(SERVE_NATIVE_SKILL_PREFIX_ENV).is_some(),
            Ordering::Relaxed,
        );
        if let Ok(images) = std::env::var(SERVE_PROXY_IMAGES_ENV) {
            let _ = SERVE_PROXY_IMAGES.set(images);
        }
        if kind == SERVE_SSE_CHILD_VALUE
            && let Ok(prefix) = std::env::var(SERVE_PROXY_BACKEND_PREFIX_ENV)
            && !prefix.is_empty()
        {
            let _ = SERVE_PROXY_BACKEND_PREFIX.set(prefix);
        }
    }
    if std::env::var(SERVE_CONFIRM_ENV).is_ok() {
        SERVE_CONFIRM.store(true, Ordering::Relaxed);
    }
    // SAFETY: runs once at process entry before any other thread spawns, so
    // no concurrent env access can exist yet.
    unsafe {
        if serve_child.is_some() {
            std::env::set_var(SERVE_TURN_OWNER_PID_ENV, std::process::id().to_string());
        }
        std::env::remove_var(SERVE_CHILD_ENV);
        std::env::remove_var(SERVE_NATIVE_SKILL_PREFIX_ENV);
        std::env::remove_var(SERVE_PROXY_BACKEND_PREFIX_ENV);
        std::env::remove_var(SERVE_PROXY_IMAGES_ENV);
        std::env::remove_var(SERVE_CONFIRM_ENV);
    }
}

/// Environment handoff for remote confirmations: the serve side sets it while
/// spawning an SSE turn child whose stdin is a pipe the daemon answers on, so
/// gated actions (`git commit` / `git push` / `git stash`) can ask the serve client instead
/// of failing closed on the missing terminal. See `ai::serve_confirm`.
pub(crate) const SERVE_CONFIRM_ENV: &str = "A_SERVE_CONFIRM";

/// Set for a serve turn child whose client declared native phone actions.
/// Only those turns expose the `phone` tool group; other clients never see it.
pub(crate) const SERVE_NATIVE_ENV: &str = "A_SERVE_NATIVE";

/// Whether this process was started for a client that can execute phone
/// actions (the Android shell). Plain web/CLI clients stay false.
pub(crate) fn native_client() -> bool {
    std::env::var_os(SERVE_NATIVE_ENV).is_some()
}

/// Set while [`SERVE_CONFIRM_ENV`] marked this process as remotely
/// confirmable. Requires the live FIFO as well: without it the question could
/// never reach the client, so waiting on an answer would be pointless.
static SERVE_CONFIRM: AtomicBool = AtomicBool::new(false);

/// Whether this process can route a confirmation prompt to the serve client.
pub(crate) fn serve_confirm_channel() -> bool {
    SERVE_CONFIRM.load(Ordering::Relaxed) && serve_live_streaming()
}

/// Set while [`open_serve_live_fifo_from_env`] installed a serve FIFO. Tells
/// the final-echo sites (driver finalize, stream truncation paths) to stay
/// quiet: the same text already streamed through the pipe chunk by chunk, and
/// printing it again would show the answer twice.
static SERVE_LIVE_STREAMING: AtomicBool = AtomicBool::new(false);
/// Opt-in for publishing provisional assistant text as `Delta` frames while
/// serve live streaming is active. The regular serve path keeps provisional
/// prose private until the committed `Replace` frame; single-turn consumers
/// such as commit-message generation opt in to render tokens immediately.
static SERVE_LIVE_DELTA: AtomicBool = AtomicBool::new(false);
/// Set once this serve child has told its client that the user-visible turn is
/// complete. Later side-note/talk arrivals must then wait for the next turn
/// instead of being consumed by a child whose SSE stream already ended.
static SERVE_OUTPUT_COMPLETE: AtomicBool = AtomicBool::new(false);

/// Whether this process streams its turn through a serve-owned live FIFO.
pub(crate) fn serve_live_streaming() -> bool {
    #[cfg(test)]
    {
        if let Some(value) = TEST_SERVE_LIVE_STREAMING.with(|slot| slot.get()) {
            return value;
        }
    }
    SERVE_LIVE_STREAMING.load(Ordering::Relaxed)
}

// Scoped test override for `serve_live_streaming`. The production flag is
// installed once per process from the live FIFO environment, so unit tests
// need a per-thread switch that cannot leak the serve branch into parallel
// tests.
#[cfg(test)]
thread_local! {
    static TEST_SERVE_LIVE_STREAMING: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Scoped test override for [`serve_live_streaming`]; see the thread-local
/// above.
#[cfg(test)]
pub(crate) fn with_serve_live_streaming_for_test<T>(value: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_SERVE_LIVE_STREAMING.with(|slot| slot.set(self.0));
        }
    }
    let previous = TEST_SERVE_LIVE_STREAMING.with(|slot| slot.replace(Some(value)));
    let _restore = Restore(previous);
    run()
}

/// Publish the early `done` marker exactly once per serve child.
///
/// The remaining finalize work (history compaction, title) is silent
/// bookkeeping; the client must not keep its next input blocked behind it.
pub(crate) fn mark_serve_output_complete() {
    if !serve_live_streaming() {
        return;
    }
    if SERVE_OUTPUT_COMPLETE.swap(true, Ordering::SeqCst) {
        return;
    }
    publish_serve_frame(ServeLiveKind::OutputComplete, "");
}

pub(crate) fn serve_output_complete() -> bool {
    SERVE_OUTPUT_COMPLETE.load(Ordering::Relaxed)
}

/// Install the serve-owned live FIFO passed via [`SERVE_LIVE_FIFO_ENV`].
/// No-op when the variable is absent (normal CLI runs). The inode itself is
/// created by the serve side before this process spawns; the writer fd is
/// still opened on demand by [`publish_live_output`], so a missing inode only
/// drops chunks, never fails the turn.
#[cfg(unix)]
pub(crate) fn open_serve_live_fifo_from_env() {
    let Ok(path) = std::env::var(SERVE_LIVE_FIFO_ENV) else {
        return;
    };
    let live_delta = std::env::var_os(SERVE_LIVE_DELTA_ENV).is_some();
    // Internal handoff only: scrub it so exec'd grandchildren (MCP servers,
    // nested tool processes) never mistake it for their own channel.
    // SAFETY: runs once at process entry before any other thread spawns, so
    // no concurrent env access can exist yet.
    unsafe { std::env::remove_var(SERVE_LIVE_FIFO_ENV) };
    unsafe { std::env::remove_var(SERVE_LIVE_DELTA_ENV) };
    if path.is_empty() {
        return;
    }
    let mut guard = LIVE_OUTPUT_FIFO.lock().unwrap_or_else(|p| p.into_inner());
    *guard = Some(LiveOutputFifo {
        fd: None,
        path: PathBuf::from(path),
    });
    SERVE_LIVE_STREAMING.store(true, Ordering::Relaxed);
    SERVE_LIVE_DELTA.store(live_delta, Ordering::Relaxed);
}

/// Non-unix processes have no FIFO: scrub the handoff and keep CLI behavior.
#[cfg(not(unix))]
pub(crate) fn open_serve_live_fifo_from_env() {
    // SAFETY: runs once at process entry before any other thread spawns, so
    // no concurrent env access can exist yet.
    unsafe { std::env::remove_var(SERVE_LIVE_FIFO_ENV) };
    unsafe { std::env::remove_var(SERVE_LIVE_DELTA_ENV) };
}

/// Event kinds carried by the serve-owned live FIFO. The decoder lives in
/// `serve` (`ServeFrameDecoder`); keep the discriminants in sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ServeLiveKind {
    Delta = 1,
    ThinkingStart = 2,
    Thinking = 3,
    ThinkingDone = 4,
    OutputComplete = 5,
    ConfirmRequest = 6,
    ConfirmDone = 7,
    SubagentProgress = 8,
    InputRequest = 9,
    InputDone = 10,
    AssistantBodyPending = 11,
    Tool = 12,
    /// Final accepted body; replaces all provisional `Delta` text.
    Replace = 13,
    /// First chunk of a committed body too large for one atomic frame.
    ReplaceStart = 14,
    /// Continuation chunk of a chunked committed body.
    ReplaceChunk = 15,
    /// Last chunk of a chunked committed body; completes the replacement.
    ReplaceEnd = 16,
    /// Server-computed live rate attached to subsequent thinking text frames.
    ThinkingRate = 17,
    /// A model-backed history compression request has started.
    CompressionStart = 18,
    /// The current model-backed history compression request has ended.
    CompressionDone = 19,
    /// Tagged, length-checked chunks of one authoritative JSON tool/progress event.
    JsonStart = 20,
    JsonChunk = 21,
    JsonEnd = 22,
    /// Producer-owned throughput sample for a completed stream phase.
    TokenRate = 23,
    /// Reasoning text prefixed with its phase and attempted byte offset.
    ThinkingChunk = 24,
    /// Diagnostic text for a model request that ended the turn's round.
    ///
    /// JSON-framed like tool events so a provider error body can span multiple
    /// frames. The serve daemon forwards it as a non-terminal Web UI row; it
    /// never enters canonical history.
    RequestError = 25,
    /// Display-only output from an explicitly handled local slash command.
    /// JSON-framed so multiline UTF-8 output survives FIFO chunking; arbitrary
    /// child stdout never uses this kind and remains invisible to the Web UI.
    CommandOutput = 26,
    /// Canonical user message ID marking the start of a proxy side-note round.
    ProxySideNote = 27,
    /// Backend selected by the child for this direct proxy turn.
    ProxyBackend = 28,
    /// Bounded JSON preview with the proxy input's canonical ID and step index.
    ProxyActivity = 29,
    /// Delivery ID of the pending proxy side note accepted by the backend.
    ProxySideNoteStarted = 30,
    /// Assistant text prefixed by its canonical proxy input ID and a newline.
    ProxyDelta = 31,
    /// The turn's first real user message was committed to canonical history.
    InputCommitted = 32,
}

#[derive(Clone, Copy, Debug, Default, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ServeThinkingStatus {
    #[default]
    Completed,
    Cancelled,
    Truncated,
    FrameLoss,
    Interrupted,
}

/// Display-only reasoning completion metadata. Empty legacy payloads mean
/// completed; byte offsets let the decoder detect even a missing tail frame.
#[derive(Clone, Debug, Default, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(default)]
pub(crate) struct ServeThinkingDone {
    pub(crate) status: ServeThinkingStatus,
    pub(crate) phase: Option<u64>,
    pub(crate) bytes: Option<u64>,
    pub(crate) dropped_frames: u64,
}

/// Numeric throughput sample carried over the serve FIFO. The terminal owns
/// its own formatted footer; clients render these fields directly instead of
/// recovering rates from that footer's display text.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub(crate) struct ServeTokenRate {
    pub(crate) phase: String,
    pub(crate) tokens: u64,
    /// `None` means the producer knows the token count but did not observe a
    /// timing window; clients render a count, never a fake or dash rate.
    pub(crate) elapsed_ms: Option<u64>,
    pub(crate) approximate: bool,
}

pub(crate) fn publish_serve_token_rate(
    kind: ServeLiveKind,
    phase: &str,
    tokens: u64,
    elapsed: Option<std::time::Duration>,
    approximate: bool,
) {
    if tokens == 0 {
        return;
    }
    let elapsed_ms = elapsed.map(|elapsed| elapsed.as_millis().min(u128::from(u64::MAX)) as u64);
    let payload = ServeTokenRate {
        phase: phase.to_string(),
        tokens,
        elapsed_ms,
        approximate,
    };
    if let Ok(payload) = serde_json::to_string(&payload) {
        publish_serve_frame(kind, &payload);
    }
}

/// Max payload bytes per serve frame: header (5) + payload stays under the
/// 4096-byte pipe atomicity bound, so one frame is one `write` syscall and
/// can never interleave with a concurrent same-process publisher.
pub(crate) const MAX_SERVE_FRAME_BYTES: usize = 4000;
/// Defensive cap accepted by the serve decoder; larger lengths are dropped.
pub(crate) const MAX_SERVE_FRAME_LEN: u32 = 16 * 1024 * 1024;

/// Tool previews are display-only; the original call/result remains untouched.
/// Fit the serialized JSON, not just its text, into one atomic FIFO frame.
fn bounded_serve_tool_payload(
    mut payload: serde_json::Value,
    field: &str,
    text: &str,
) -> Option<String> {
    let truncated_field = format!("{field}_truncated");
    let mut end = text.len().min(3000);
    loop {
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        payload[field] = serde_json::Value::String(text[..end].to_string());
        payload[&truncated_field] = serde_json::Value::Bool(end < text.len());
        let encoded = payload.to_string();
        if encoded.len() <= MAX_SERVE_FRAME_BYTES {
            return Some(encoded);
        }
        if end == 0 {
            // Never truncate identity fields or split JSON into invalid fragments.
            return None;
        }
        end /= 2;
    }
}

pub(crate) fn serve_tool_started_payload(call: &crate::ai::types::ToolCall) -> Option<String> {
    bounded_serve_tool_payload(
        serde_json::json!({"id": call.id, "name": call.function.name, "phase": "started"}),
        "arguments",
        &call.function.arguments,
    )
}

pub(crate) fn serve_tool_finished_payload(
    call: &crate::ai::types::ToolCall,
    output: &str,
    ok: bool,
    cached: bool,
    executed: bool,
) -> Option<String> {
    bounded_serve_tool_payload(
        serde_json::json!({
            "id": call.id, "name": call.function.name, "phase": "finished",
            "ok": ok, "cached": cached, "executed": executed,
        }),
        "output",
        output,
    )
}

pub(crate) fn serve_tool_result_payload(
    call: &crate::ai::types::ToolCall,
    result: &crate::ai::types::ToolResult,
    ok: bool,
    cached: bool,
    executed: bool,
) -> Option<String> {
    if let Some(report) = &result.task_report {
        bounded_serve_task_report_payload(
            serde_json::json!({
                "id": call.id, "name": call.function.name, "phase": "finished",
                "ok": ok, "cached": cached, "executed": executed,
                "output": result.content, "output_truncated": false, "task_report": report,
            }),
            report,
            "output",
            &result.content,
        )
    } else {
        serve_tool_finished_payload(call, &result.content, ok, cached, executed)
    }
}

pub(crate) fn serve_subagent_progress_payload(
    text: &str,
    report: &crate::ai::tools::task_tools::TaskReport,
) -> Option<String> {
    bounded_serve_task_report_payload(
        serde_json::json!({"text": text, "task_report": report}),
        report,
        "text",
        text,
    )
}

fn bounded_serve_task_report_payload(
    mut payload: serde_json::Value,
    report: &crate::ai::tools::task_tools::TaskReport,
    field: &str,
    text: &str,
) -> Option<String> {
    use crate::ai::tools::task_tools::TASK_REPORT_PREVIEW_BYTES;

    let encoded = payload.to_string();
    if encoded.len() <= MAX_SERVE_FRAME_LEN as usize {
        return Some(encoded);
    }
    let mut preview = report.clone();
    if preview.truncate_errors(TASK_REPORT_PREVIEW_BYTES) {
        payload["task_report"] =
            serde_json::to_value(&preview).expect("serializing task preview cannot fail");
        let encoded = payload.to_string();
        if encoded.len() <= MAX_SERVE_FRAME_LEN as usize {
            return Some(encoded);
        }
    }
    if text.len() > TASK_REPORT_PREVIEW_BYTES {
        let mut end = TASK_REPORT_PREVIEW_BYTES;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        payload[field] = serde_json::json!(&text[..end]);
        payload[format!("{field}_truncated")] = serde_json::json!(true);
        payload[format!("{field}_total_bytes")] = serde_json::json!(text.len());
        let encoded = payload.to_string();
        if encoded.len() <= MAX_SERVE_FRAME_LEN as usize {
            return Some(encoded);
        }
    }
    if preview.tasks.iter().any(|task| {
        task.output
            .as_ref()
            .is_some_and(|output| output.len() > TASK_REPORT_PREVIEW_BYTES)
    }) {
        preview.truncate_outputs(TASK_REPORT_PREVIEW_BYTES);
        payload["task_report"] =
            serde_json::to_value(&preview).expect("serializing task preview cannot fail");
        let encoded = payload.to_string();
        if encoded.len() <= MAX_SERVE_FRAME_LEN as usize {
            return Some(encoded);
        }
    }
    // Oversized metadata can also exceed the cap. An incomplete task set is always a delta.
    preview.omit_tasks_for_transport();
    payload["task_report"] =
        serde_json::to_value(preview).expect("serializing task preview cannot fail");
    let encoded = payload.to_string();
    // Identity fields remain exact; never publish an event the decoder would discard.
    (encoded.len() <= MAX_SERVE_FRAME_LEN as usize).then_some(encoded)
}

static SERVE_JSON_PUBLISH_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// Preserve whole JSON events instead of truncating metadata or emitting independent fragments.
pub(crate) fn serve_json_frames(kind: ServeLiveKind, text: &str) -> Vec<(ServeLiveKind, String)> {
    if text.len() <= MAX_SERVE_FRAME_BYTES {
        return vec![(kind, text.to_string())];
    }
    let name = match kind {
        ServeLiveKind::Tool => "tool",
        ServeLiveKind::SubagentProgress => "subagent_progress",
        ServeLiveKind::RequestError => "request_error",
        ServeLiveKind::CommandOutput => "command_output",
        _ => panic!(
            "only tool, subagent progress, request error, and command output JSON events support chunking"
        ),
    };
    let mut chunks = Vec::new();
    let mut start = 0;
    // Reserve the first frame's event kind and complete UTF-8 byte length.
    let header = format!("{name} {}\n", text.len());
    let budget = MAX_SERVE_FRAME_BYTES - header.len();
    while start < text.len() {
        let mut end = (start + budget).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        chunks.push(text[start..end].to_string());
        start = end;
    }
    let last = chunks.len() - 1;
    chunks
        .into_iter()
        .enumerate()
        .map(|(index, chunk)| {
            if index == 0 {
                (ServeLiveKind::JsonStart, header.clone() + &chunk)
            } else if index == last {
                (ServeLiveKind::JsonEnd, chunk)
            } else {
                (ServeLiveKind::JsonChunk, chunk)
            }
        })
        .collect()
}

pub(crate) fn publish_serve_json_frame(kind: ServeLiveKind, text: &str) {
    if !serve_live_streaming() {
        return;
    }
    let _guard = SERVE_JSON_PUBLISH_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for (kind, payload) in serve_json_frames(kind, text) {
        if !write_serve_frame_inner(kind, &payload, true) {
            break;
        }
    }
}

/// Publish one framed event to the serve-owned live FIFO. No-op unless
/// [`open_serve_live_fifo_from_env`] installed a serve FIFO (normal CLI and
/// `/bg` runs never take this path). Writes remain nonblocking. Reasoning
/// frames record attempted byte offsets and failed writes, so backpressure
/// cannot make a partial fold look complete. Failed closes are retried and
/// carried by the next phase start or output-complete frame.
///
/// Splitting is only sound for kinds whose client semantics append each frame
/// (`Delta`, thinking text, observer lines). A body that is authoritative as a
/// whole must go through [`publish_committed_serve_output`], which tags the
/// fragments for reassembly.
pub(crate) fn publish_serve_frame(kind: ServeLiveKind, text: &str) {
    if !serve_live_streaming() {
        return;
    }
    with_serve_thinking_state(|state| match kind {
        ServeLiveKind::ThinkingStart => {
            state.start();
            let payload = serde_json::json!({
                "phase": state.phase,
                "previous": if state.done_delivered { None } else { state.last_done.as_ref() },
            });
            if !write_serve_frame(kind, &payload.to_string()) {
                state.dropped_frames = state.dropped_frames.saturating_add(1);
            }
        }
        ServeLiveKind::Thinking if !text.is_empty() => {
            if !state.open {
                state.start();
            }
            // Two u64 decimal values, a space, and a newline fit in 42 bytes.
            // Reserve that much before splitting so every frame stays atomic.
            for chunk in serve_payload_chunks_with_limit(text, MAX_SERVE_FRAME_BYTES - 42) {
                let payload = format!("{} {}\n{}", state.phase, state.bytes, chunk);
                state.bytes = state.bytes.saturating_add(chunk.len() as u64);
                if !write_serve_frame(ServeLiveKind::ThinkingChunk, &payload) {
                    state.dropped_frames = state.dropped_frames.saturating_add(1);
                }
            }
        }
        ServeLiveKind::ThinkingDone => {
            if !state.defer_close {
                let status = serde_json::from_str::<ServeThinkingDone>(text)
                    .unwrap_or_default()
                    .status;
                state.finish(status);
            }
        }
        ServeLiveKind::OutputComplete => {
            if state.open {
                state.finish(ServeThinkingStatus::Interrupted);
            }
            let payload = state
                .last_done
                .as_ref()
                .map(|done| serde_json::to_string(done).expect("serializable thinking outcome"));
            write_serve_frame(kind, payload.as_deref().unwrap_or(text));
        }
        ServeLiveKind::ProxySideNote
        | ServeLiveKind::ProxyActivity
        | ServeLiveKind::ProxySideNoteStarted => {
            write_serve_frame_inner(kind, text, true);
        }
        _ => {
            for payload in serve_payload_chunks(text) {
                write_serve_frame(kind, payload);
            }
            if text.is_empty() {
                write_serve_frame(kind, "");
            }
        }
    });
}

pub(crate) fn publish_serve_proxy_backend(backend: &str) {
    if serve_live_streaming() && write_serve_frame_inner(ServeLiveKind::ProxyBackend, backend, true)
    {
        return;
    }
    // A per-turn prefix lets the daemon recognize this record before its line
    // pump forwards normal stdout, even when the live FIFO cannot be opened.
    if let Some(prefix) = SERVE_PROXY_BACKEND_PREFIX.get() {
        let mut stdout = std::io::stdout().lock();
        let _ = writeln!(stdout, "{prefix}{backend}");
        let _ = stdout.flush();
    }
}

/// Tell the serve daemon that the turn's first real user row is now persisted,
/// so it can decorate the frame with the canonical `user_message` identity
/// before the model produces its first token.
pub(crate) fn publish_serve_input_committed() {
    if serve_live_streaming() {
        write_serve_frame(ServeLiveKind::InputCommitted, "");
    }
}

fn write_serve_frame(kind: ServeLiveKind, text: &str) -> bool {
    write_serve_frame_inner(kind, text, false)
}

fn write_serve_frame_inner(kind: ServeLiveKind, text: &str, wait_for_reader: bool) -> bool {
    #[cfg(test)]
    {
        if TEST_SERVE_FRAMES.with(|slot| slot.borrow().is_some()) {
            TEST_SERVE_FRAMES.with(|slot| {
                if let Some(frames) = slot.borrow_mut().as_mut() {
                    frames.push((kind, text.to_string()));
                }
            });
            return true;
        }
    }
    debug_assert!(text.len() <= MAX_SERVE_FRAME_BYTES);
    let mut frame = Vec::with_capacity(5 + text.len());
    frame.push(kind as u8);
    frame.extend_from_slice(&(text.len() as u32).to_be_bytes());
    frame.extend_from_slice(text.as_bytes());
    publish_live_output_bytes_impl(&frame, wait_for_reader)
}

#[derive(Default)]
struct ServeThinkingPublishState {
    phase: u64,
    open: bool,
    bytes: u64,
    dropped_frames: u64,
    last_done: Option<ServeThinkingDone>,
    done_delivered: bool,
    defer_close: bool,
}

impl ServeThinkingPublishState {
    fn start(&mut self) {
        if self.open {
            self.finish(ServeThinkingStatus::Interrupted);
        }
        self.phase = self.phase.saturating_add(1);
        self.open = true;
        self.bytes = 0;
        self.dropped_frames = 0;
    }

    fn finish(&mut self, status: ServeThinkingStatus) {
        if self.open {
            self.open = false;
            self.done_delivered = false;
            self.last_done = Some(ServeThinkingDone {
                status,
                phase: Some(self.phase),
                bytes: Some(self.bytes),
                dropped_frames: self.dropped_frames,
            });
        }
        if self.done_delivered {
            return;
        }
        let Some(done) = self.last_done.as_mut() else {
            return;
        };
        if done.dropped_frames > 0 && done.status == ServeThinkingStatus::Completed {
            done.status = ServeThinkingStatus::FrameLoss;
        }
        let payload = serde_json::to_string(done).expect("serializable thinking outcome");
        self.done_delivered = write_serve_frame(ServeLiveKind::ThinkingDone, &payload);
        if !self.done_delivered {
            done.dropped_frames = done.dropped_frames.saturating_add(1);
            if done.status == ServeThinkingStatus::Completed {
                done.status = ServeThinkingStatus::FrameLoss;
            }
        }
    }
}

// Serialize phase bookkeeping with its nonblocking writes. Test builds keep
// it per thread because scoped serve publishers run in parallel unit tests.
#[cfg(not(test))]
static SERVE_THINKING_STATE: LazyLock<Mutex<ServeThinkingPublishState>> =
    LazyLock::new(|| Mutex::new(ServeThinkingPublishState::default()));

#[cfg(test)]
thread_local! {
    static SERVE_THINKING_STATE: std::cell::RefCell<ServeThinkingPublishState> =
        std::cell::RefCell::new(ServeThinkingPublishState::default());
}

fn with_serve_thinking_state<T>(run: impl FnOnce(&mut ServeThinkingPublishState) -> T) -> T {
    #[cfg(test)]
    {
        SERVE_THINKING_STATE.with(|slot| run(&mut slot.borrow_mut()))
    }
    #[cfg(not(test))]
    {
        run(&mut SERVE_THINKING_STATE
            .lock()
            .unwrap_or_else(|p| p.into_inner()))
    }
}

pub(crate) fn publish_serve_thinking_done(status: ServeThinkingStatus) {
    if serve_live_streaming() {
        with_serve_thinking_state(|state| {
            state.defer_close = false;
            state.finish(status);
        });
    }
}

/// Finalization can flush synthetic close markers before it knows whether
/// the response was truncated. Delay those closes until the outcome is known.
pub(crate) fn defer_serve_thinking_close() -> ServeThinkingFinalizer {
    let active = serve_live_streaming();
    if active {
        with_serve_thinking_state(|state| state.defer_close = true);
    }
    ServeThinkingFinalizer { active }
}

pub(crate) struct ServeThinkingFinalizer {
    active: bool,
}

impl ServeThinkingFinalizer {
    pub(crate) fn finish(mut self, status: ServeThinkingStatus) {
        if self.active {
            publish_serve_thinking_done(status);
            self.active = false;
        }
    }
}

impl Drop for ServeThinkingFinalizer {
    fn drop(&mut self) {
        if self.active {
            publish_serve_thinking_done(ServeThinkingStatus::Interrupted);
        }
    }
}

// Records frames published under `capture_serve_frames` instead of writing
// them to the live FIFO. The slot is thread-local, so parallel tests never
// observe each other's frames.
#[cfg(test)]
thread_local! {
    static TEST_SERVE_FRAMES: std::cell::RefCell<Option<Vec<(ServeLiveKind, String)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Records frames published during `run` instead of writing them to the live
/// FIFO. Used to pin the dispatch-time close/tool ordering.
#[cfg(test)]
pub(crate) fn capture_serve_frames<T>(
    run: impl FnOnce() -> T,
) -> (T, Vec<(ServeLiveKind, String)>) {
    struct Restore(Option<Vec<(ServeLiveKind, String)>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            TEST_SERVE_FRAMES.with(|slot| *slot.borrow_mut() = previous);
        }
    }
    let previous = TEST_SERVE_FRAMES.with(|slot| slot.borrow_mut().replace(Vec::new()));
    let _restore = Restore(previous);
    let result = run();
    let frames = TEST_SERVE_FRAMES.with(|slot| slot.borrow_mut().take().unwrap_or_default());
    (result, frames)
}

#[cfg(test)]
pub(crate) fn has_captured_serve_frame(kind: ServeLiveKind) -> bool {
    TEST_SERVE_FRAMES.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|frames| frames.iter().any(|(captured, _)| *captured == kind))
    })
}

/// PID recorded by a real-time `/bg` handoff, if that process is still alive.
/// Both the `.pid` file and the `.live` FIFO live in the working directory of
/// the original `a` invocation, so a same-directory re-entry can find them.
pub(super) fn live_session_pid(session_id: &str) -> Option<libc::pid_t> {
    let contents = std::fs::read_to_string(pid_path_for_session(session_id)).ok()?;
    let pid: libc::pid_t = contents.trim().parse().ok()?;
    if pid <= 0 || unsafe { libc::kill(pid, 0) } != 0 {
        return None;
    }
    Some(pid)
}

pub(super) fn is_session_live(session_id: &str) -> bool {
    live_session_pid(session_id).is_some_and(|pid| pid != process::id() as libc::pid_t)
}

pub(crate) fn live_background_active() -> bool {
    LIVE_BACKGROUND_ACTIVE.load(Ordering::Relaxed)
}

#[cfg(unix)]
struct LiveAttachSignalGuard {
    pid: libc::pid_t,
}

#[cfg(unix)]
impl LiveAttachSignalGuard {
    fn new(pid: libc::pid_t) -> Self {
        LIVE_ATTACH_TARGET_PID.store(pid, Ordering::Release);
        Self { pid }
    }
}

#[cfg(unix)]
impl Drop for LiveAttachSignalGuard {
    fn drop(&mut self) {
        let _ = LIVE_ATTACH_TARGET_PID.compare_exchange(
            self.pid,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

/// Forward Ctrl+C pressed in a reattach process to the backgrounded agent
/// process, so its normal signal handler applies the same interrupt semantics
/// it would have used before `/bg`.
#[cfg(unix)]
pub(crate) fn forward_sigint_to_live_attach_target() -> bool {
    let pid = LIVE_ATTACH_TARGET_PID.load(Ordering::Acquire);
    if pid <= 0 {
        return false;
    }
    if unsafe { libc::kill(pid, 0) } != 0 {
        if std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            let _ = LIVE_ATTACH_TARGET_PID.compare_exchange(
                pid,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        return false;
    }
    unsafe { libc::kill(pid, libc::SIGINT) == 0 }
}

#[cfg(not(unix))]
pub(crate) fn forward_sigint_to_live_attach_target() -> bool {
    false
}

/// How [`attach_live_session`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AttachOutcome {
    /// The backgrounded process finished (or was never live); the caller should
    /// proceed with the normal session flow.
    BackgroundCompleted,
    /// The attach process stopped watching while the backgrounded session is
    /// still running; the caller should exit without opening the session.
    UserDetached,
}

/// Attach to a session running in the shell background after a real-time `/bg`
/// handoff and display newly published output until the background process exits.
///
/// Returns [`AttachOutcome::BackgroundCompleted`] immediately when the session
/// is not live, so callers can use this as an unconditional pre-step. This is a
/// blocking function (short `poll(2)` waits); call it on a dedicated thread
/// from async contexts.
#[cfg(unix)]
pub(super) fn attach_live_session(
    session_id: &str,
    shutdown: &AtomicBool,
) -> std::io::Result<AttachOutcome> {
    use std::os::unix::fs::OpenOptionsExt;

    let Some(pid) = live_session_pid(session_id) else {
        return Ok(AttachOutcome::BackgroundCompleted);
    };
    if pid == process::id() as libc::pid_t {
        return Ok(AttachOutcome::BackgroundCompleted);
    }
    let _signal_guard = LiveAttachSignalGuard::new(pid);
    let fifo_path = live_fifo_path_for_session(session_id);
    if !fifo_path.exists() {
        // Live process but no FIFO (e.g. a plain `a -bg` daemon or a failed FIFO setup):
        // do not open the same session concurrently. There is no live stream to show,
        // so leave the existing process running and return to the shell.
        eprintln!(
            "[background] session {session_id} is already running in the background (pid {pid}); live output is unavailable, not opening a second copy."
        );
        return Ok(AttachOutcome::UserDetached);
    }
    let fifo = match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(&fifo_path)
    {
        Ok(fifo) => fifo,
        Err(err) => {
            if live_session_pid(session_id).is_some() {
                eprintln!(
                    "[background] session {session_id} is already running in the background (pid {pid}); cannot open live output pipe: {err}"
                );
                return Ok(AttachOutcome::UserDetached);
            }
            let _ = std::fs::remove_file(pid_path_for_session(session_id));
            return Ok(AttachOutcome::BackgroundCompleted);
        }
    };
    eprintln!(
        "[background] session {session_id} is running in the shell background (pid {pid}); live output follows, Ctrl+C to interrupt."
    );

    let mut reader = std::io::BufReader::new(fifo);
    let mut buf = vec![0u8; 16384];
    loop {
        if shutdown.load(Ordering::Relaxed) {
            eprintln!("[background] detached; session {session_id} is still running (pid {pid}).");
            return Ok(AttachOutcome::UserDetached);
        }
        // Short poll timeout keeps the loop responsive to Ctrl+C and to a
        // background process that exited without a clean FIFO close.
        let mut pfd = libc::pollfd {
            fd: reader.get_ref().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, 200) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            // Timeout with no data: if the background process is gone, stop
            // watching (its FIFO writes already ended).
            if live_session_pid(session_id).is_none() {
                let _ = std::fs::remove_file(pid_path_for_session(session_id));
                break;
            }
            continue;
        }
        match reader.read(&mut buf) {
            Ok(0) => {
                // EOF: no writer currently holds the FIFO. While the background
                // process is still alive this is transient (its writer opens on
                // demand); only treat it as completion once the process is gone.
                if live_session_pid(session_id).is_none() {
                    let _ = std::fs::remove_file(pid_path_for_session(session_id));
                    break;
                }
                // Transient EOF: an O_NONBLOCK read end reports EOF (POLLHUP)
                // immediately and `poll` keeps returning instantly, so without
                // this sleep the loop would spin at 100% CPU until the
                // background process publishes its next chunk or exits.
                std::thread::sleep(Duration::from_millis(100));
            }
            Ok(n) => {
                let stdout = std::io::stdout();
                let mut out = stdout.lock();
                if out.write_all(&buf[..n]).is_err() || out.flush().is_err() {
                    // Terminal gone; stop watching rather than failing the caller.
                    return Ok(AttachOutcome::UserDetached);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(e) => return Err(e),
        }
    }
    eprintln!("[background] session {session_id} finished running in the background.");
    Ok(AttachOutcome::BackgroundCompleted)
}

#[cfg(not(unix))]
pub(super) fn attach_live_session(
    _session_id: &str,
    _shutdown: &AtomicBool,
) -> std::io::Result<AttachOutcome> {
    Ok(AttachOutcome::BackgroundCompleted)
}

/// Close the live-output FIFO (if open) and remove its inode. Called by
/// [`cleanup_live_background_pid_file`] when the backgrounded process exits.
fn close_live_output_fifo() {
    let fifo = LIVE_OUTPUT_FIFO
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    if let Some(fifo) = fifo {
        let _ = std::fs::remove_file(&fifo.path);
    }
}

#[cfg(unix)]
fn spawn_resume_helper() -> std::io::Result<()> {
    let exe = crate::ai::exe_path::runtime_exe()?;
    let dev_null = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/null")?;
    let mut command = std::process::Command::new(exe);
    command
        .arg("--resume-detached-parent")
        .stdin(dev_null.try_clone()?)
        .stdout(dev_null.try_clone()?)
        .stderr(dev_null);
    let child = crate::fork_guard::spawn(&mut command)?;
    reap_live_background_helper(child);
    Ok(())
}

/// Wait on the live-handoff helper from a detached thread so it cannot linger
/// as a zombie for the rest of this process's life.
///
/// [`resume_detached_parent`] sends SIGCONT after a delay and then exits while
/// its parent keeps running. Dropping `Child` without waiting leaves a zombie.
/// A channel transfers ownership only after the reaper thread starts. If thread
/// creation fails, drop the handle without waiting: an inline wait would let
/// SIGCONT arrive before [`detach_live_session`] raises SIGTSTP, leaving the
/// parent stopped with no helper to resume it.
#[cfg(unix)]
fn reap_live_background_helper(child: std::process::Child) {
    let (tx, rx) = std::sync::mpsc::channel::<std::process::Child>();
    let reaper = std::thread::Builder::new()
        .name("live-bg-helper-reaper".to_string())
        .spawn(move || {
            if let Ok(mut child) = rx.recv() {
                let _ = child.wait();
            }
        });
    if reaper.is_ok() {
        let _ = tx.send(child);
    }
}

#[cfg(unix)]
fn redirect_standard_streams_for_live_background() -> std::io::Result<()> {
    use std::os::fd::AsRawFd;

    let dev_null = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/null")?;
    if unsafe { libc::dup2(dev_null.as_raw_fd(), libc::STDIN_FILENO) } == -1 {
        return Err(std::io::Error::last_os_error());
    }

    let mut pipe_fds = [-1; 2];
    if unsafe { libc::pipe(pipe_fds.as_mut_ptr()) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    let read_fd = unsafe { OwnedFd::from_raw_fd(pipe_fds[0]) };
    let write_fd = unsafe { OwnedFd::from_raw_fd(pipe_fds[1]) };
    spawn_live_stdio_relay(read_fd)?;

    if unsafe { libc::dup2(write_fd.as_raw_fd(), libc::STDOUT_FILENO) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    if unsafe { libc::dup2(write_fd.as_raw_fd(), libc::STDERR_FILENO) } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    LIVE_STDIO_RELAY_ACTIVE.store(true, Ordering::Relaxed);
    Ok(())
}

#[cfg(unix)]
fn spawn_live_stdio_relay(read_fd: OwnedFd) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("live-bg-stdio-relay".to_string())
        .spawn(move || {
            let mut input = File::from(read_fd);
            let mut buf = [0_u8; 8192];
            loop {
                match input.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => publish_live_output_bytes(&buf[..n]),
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            LIVE_STDIO_RELAY_ACTIVE.store(false, Ordering::Relaxed);
        })
        .map(|_| ())
}

#[cfg(unix)]
fn ignore_terminal_hangups() {
    // Closing the original terminal can send SIGHUP after the job backgrounds.
    // Stdin is `/dev/null` and stdout/stderr feed the relay; ignore terminal
    // signals so the live turn can continue without the controlling terminal.
    unsafe {
        let _ = libc::signal(libc::SIGHUP, libc::SIG_IGN);
        let _ = libc::signal(libc::SIGTTIN, libc::SIG_IGN);
        let _ = libc::signal(libc::SIGTTOU, libc::SIG_IGN);
    }
}

/// Create an independent session, detaching from the controlling terminal that launched the background task.
///
/// Only called by the freshly exec'd daemon child before creating the runtime.
/// `CommandExt::process_group(0)` is not a substitute: it only calls `setpgid`,
/// makes the child a process-group leader, and thereby makes `setsid` fail.
#[cfg(unix)]
pub(super) fn detach_daemon_session() -> std::io::Result<()> {
    if unsafe { libc::setsid() } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn detach_daemon_session() -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "daemon child session detach 仅支持 unix",
    ))
}

/// Interactively read the background task description before daemonizing.
///
/// After background-mode detach, stdin is redirected to /dev/null and
/// interactive input is no longer possible, so the task description must be
/// read before daemonizing (while the TTY is still held). Reuses PromptEditor
/// to provide the same multi-line editing experience (completion / history /
/// paste) as normal interactive mode. Falls back to reading all of stdin in
/// non-TTY (piped input) environments.
fn read_task_interactively(
    cli: &ParsedCli,
    session_id: &str,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    // Read the history_file config (consistent with config::load_config, but
    // no api_key validation enforced); only used by PromptEditor to build the
    // session assets directory.
    let history_file = crate::commonw::configw::get_all_config()
        .get_opt("history_file")
        .unwrap_or_else(|| "~/.history_file.sqlite".to_string());
    let history_file = PathBuf::from(crate::commonw::utils::expanduser(&history_file).as_ref());

    let mut editor = crate::ai::prompt::PromptEditor::new(session_id, &history_file);
    let model = crate::ai::models::initial_model(cli);
    editor.set_current_model_label(crate::ai::models::model_display_label(&model));
    editor.set_session_topic(Some("后台任务".to_string()));

    match editor.read_multi_line() {
        Ok(input) => Ok(input),
        // Ctrl+C cancels input and is treated as empty input.
        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Send SIGTERM to the background process named by `--stop <session-id>`.
pub(super) fn stop_background(session_id: &str) -> Result<(), Box<dyn std::error::Error>> {
    let pid_path = pid_path_for_session(session_id);

    if !pid_path.exists() {
        return Err(format!(
            "PID 文件 {}.pid 不存在（session 可能已完成/从未启动）",
            session_id
        )
        .into());
    }

    let pid_str = std::fs::read_to_string(&pid_path)?;
    let pid: libc::pid_t = pid_str.trim().parse().map_err(|_| {
        format!(
            "PID 文件 {} 内容异常: {}",
            pid_path.display(),
            pid_str.trim()
        )
    })?;

    // Treat a failed liveness probe as a stale PID marker and clean it up.
    let alive = unsafe { libc::kill(pid, 0) } == 0;
    if !alive {
        let _ = std::fs::remove_file(&pid_path);
        // The session is gone; drop any suspended binding so a terminal key
        // reuse cannot silently resume it.
        let _ =
            crate::ai::history::SuspendedSessionStore::new().remove_for_session(session_id, None);
        return Err(format!(
            "进程 {pid}（session {session_id}）已经不在了（可能已完成），已清理 PID 文件"
        )
        .into());
    }

    eprintln!("[stop] sending SIGTERM to session {session_id} (PID {pid})...");
    let ret = unsafe { libc::kill(pid, libc::SIGTERM) };
    if ret != 0 {
        let err = std::io::Error::last_os_error();
        return Err(format!("kill({pid}, SIGTERM) 失败: {err}").into());
    }

    // Wait 3 seconds to let the process exit gracefully.
    std::thread::sleep(std::time::Duration::from_secs(3));

    if unsafe { libc::kill(pid, 0) } == 0 {
        eprintln!("[stop] process {pid} is still running; a stronger measure may be needed:");
        eprintln!("       kill -9 {pid}");
    } else {
        let _ = std::fs::remove_file(&pid_path);
        // A failed liveness probe also clears the suspended-session binding.
        let _ =
            crate::ai::history::SuspendedSessionStore::new().remove_for_session(session_id, None);
        eprintln!("[stop] session {session_id} (PID {pid}) stopped.");
    }
    Ok(())
}

/// Write our own PID into the `.pid` file so `--stop` can find the process.
fn write_pid_file(pid_path: &Path) -> std::io::Result<()> {
    let pid = process::id() as libc::pid_t;
    std::fs::write(pid_path, pid.to_string())
}

fn pid_path_for_session(session_id: &str) -> PathBuf {
    PathBuf::from(format!("{session_id}.pid"))
}

/// Serialize the parsed `ParsedCli` into the daemon child's argv (excluding argv[0]).
///
/// Rebuild argv from `cli` so tasks read by [`read_task_interactively`] in
/// [`run_background`] reach the child. Raw process arguments do not contain
/// input collected after startup.
pub(crate) fn build_daemon_args(cli: &ParsedCli, session_id: &str) -> Vec<std::ffi::OsString> {
    use std::ffi::OsString;
    let mut args: Vec<OsString> = Vec::new();
    // Internal daemon marker; `ai::entry` strips it and injects session_id
    args.push(OsString::from("--daemon-child"));
    args.push(OsString::from(session_id));

    if let Some(ref v) = cli.model {
        args.push(OsString::from("--model"));
        args.push(OsString::from(v));
    }
    if let Some(ref v) = cli.agent {
        args.push(OsString::from("--agent"));
        args.push(OsString::from(v));
    }
    if cli.clear {
        args.push(OsString::from("--clear"));
    }
    if cli.new_session {
        args.push(OsString::from("--new-session"));
    }
    if cli.resume {
        args.push(OsString::from("--resume"));
    }
    if let Some(ref v) = cli.session {
        if v != session_id {
            args.push(OsString::from("--session"));
            args.push(OsString::from(v));
        }
    }
    if !cli.files.trim().is_empty() {
        args.push(OsString::from("--files"));
        args.push(OsString::from(&cli.files));
    }
    for directory in &cli.add_dirs {
        args.push(OsString::from("--add-dir"));
        args.push(directory.as_os_str().to_os_string());
    }
    if cli.list_tools {
        args.push(OsString::from("--list-tools"));
    }
    if cli.list_mcp_tools {
        args.push(OsString::from("--list-mcp-tools"));
    }
    if cli.list_skills {
        args.push(OsString::from("--list-skills"));
    }
    if cli.list_agents {
        args.push(OsString::from("--list-agents"));
    }
    if cli.no_skills {
        args.push(OsString::from("--no-skills"));
    }
    // `--pure` already rides as `--agent pure` via the forward above; only the
    // `--no-pure` opt-out needs its own flag so the child skips the
    // `ai.prompt.pure_mode` startup default too.
    if cli.no_pure {
        args.push(OsString::from("--no-pure"));
    }
    if !cli.mcp_config.trim().is_empty() {
        args.push(OsString::from("--mcp-config"));
        args.push(OsString::from(&cli.mcp_config));
    }
    if cli.help {
        args.push(OsString::from("--help"));
    }
    if cli.interactive {
        args.push(OsString::from("--interactive"));
    }
    if let Some(ref eff) = cli.reasoning_effort_override {
        args.push(OsString::from("--reasoning-effort"));
        match eff {
            Some(level) => args.push(OsString::from(level.as_str())),
            None => args.push(OsString::from("off")),
        }
    }
    if cli.note_search {
        args.push(OsString::from("--note-search"));
    }
    if cli.note_flag {
        args.push(OsString::from("--note"));
        if let Some(ref v) = cli.note {
            args.push(OsString::from(v));
        }
    }
    if let Some(ref v) = cli.note_delete {
        args.push(OsString::from("--note-delete"));
        args.push(OsString::from(v));
    }
    if let Some(ref v) = cli.note_edit {
        args.push(OsString::from("--note-edit"));
        args.push(OsString::from(v));
    }
    if cli.consolidate_knowledge {
        args.push(OsString::from("--consolidate-knowledge"));
    }
    if let Some(ref v) = cli.distill_session {
        args.push(OsString::from("--distill-session"));
        args.push(OsString::from(v));
        if cli.distill_dry_run {
            args.push(OsString::from("--distill-dry-run"));
        }
        args.push(OsString::from("--distill-limit"));
        args.push(OsString::from(cli.distill_limit.to_string()));
    }
    if cli.generate_completions {
        args.push(OsString::from("--generate-completions"));
    }
    if !cli.args.is_empty() {
        // `cli.args` is the prompt, already past the child's option parser on
        // our side. Re-declare that boundary for the child: without `--`, a
        // prompt that starts with `-`, repeats a registered option, or carries
        // an outer quote pair would be parsed as argv again and silently
        // change what the turn receives.
        args.push(OsString::from("--"));
    }
    for a in &cli.args {
        args.push(OsString::from(a));
    }
    args
}

/// Use posix_spawn to launch a freshly exec'd `a --daemon-child <session>` as the daemon:
///
/// - stdin -> /dev/null, stdout/stderr -> log file;
/// - the daemon child calls `setsid` before parsing the CLI, creating an
///   independent session and detaching from the controlling terminal;
/// - goes through `fork_guard::spawn` (on macOS std `Command` uses
///   posix_spawn, no user-space fork) and skips pthread_atfork / CF / objc
///   fork-safety checks, eliminating at the root the class of `-bg` crashes
///   caused by "inheriting corrupted CF/os_log state after fork".
///
/// Returns in the parent process; the parent then `exit(0)`s so the shell returns immediately.
#[cfg(unix)]
fn spawn_daemon_child(cli: &ParsedCli, session_id: &str, log_path: &Path) -> std::io::Result<()> {
    use std::ffi::OsString;

    let exe = crate::ai::exe_path::runtime_exe()?;
    let args: Vec<OsString> = build_daemon_args(cli, session_id);

    let dev_null = std::fs::OpenOptions::new().read(true).open("/dev/null")?;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)?;

    let mut cmd = std::process::Command::new(exe);
    cmd.args(&args)
        .stdin(dev_null)
        .stdout(log.try_clone()?)
        .stderr(log);
    crate::fork_guard::spawn(&mut cmd)?;
    Ok(())
}

#[cfg(not(unix))]
fn spawn_daemon_child(
    _cli: &ParsedCli,
    _session_id: &str,
    _log_path: &Path,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "background mode (-bg) is unix-only (posix_spawn daemonize)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::cli::parse_cli_args;

    fn lifecycle_call(arguments: &str) -> crate::ai::types::ToolCall {
        crate::ai::types::ToolCall {
            id: "provider-call-7".to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "read_file".to_string(),
                arguments: arguments.to_string(),
            },
        }
    }

    #[test]
    fn task_report_failed_tool_payload_preserves_fitting_diagnostics_verbatim() {
        use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
        let error = "  exact failure\n\u{0000}\"\\literal bytes\n";
        let mut report = TaskReport::for_task(TaskReportTask {
            task_id: Some("failed".into()),
            status: "failed".into(),
            error: Some(error.into()),
            output: Some("  exact partial output\n".repeat(300)),
            ..TaskReportTask::default()
        });
        report.record_execution_error(error);
        let result = crate::ai::types::ToolResult {
            tool_call_id: "call".into(),
            content: error.into(),
            task_report: Some(report.clone()),
        };
        let payload =
            serve_tool_result_payload(&lifecycle_call("{}"), &result, false, false, true).unwrap();
        let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
        let restored: TaskReport = serde_json::from_value(value["task_report"].clone()).unwrap();
        assert_eq!(restored, report);
        assert_eq!(value["output"], error);
        assert_eq!(value["output_truncated"], false);
        assert_eq!(value["ok"], false);
        assert!(value["task_report"].get("error_truncated").is_none());
    }

    #[test]
    fn task_report_failed_tool_payload_bounds_report_and_task_errors_after_json_escaping() {
        use crate::ai::tools::task_tools::{TASK_REPORT_PREVIEW_BYTES, TaskReport, TaskReportTask};
        let error = format!(
            "collector diagnostic\n{}\nfinal error context 界🙂",
            "\u{0000}".repeat(MAX_SERVE_FRAME_LEN as usize / 6 + 1)
        );
        let mut report = TaskReport::for_task(TaskReportTask {
            task_id: Some("failed".into()),
            description: "multiline\n  task description".into(),
            agent: "build".into(),
            model: "Model with spaces".into(),
            status: "failed".into(),
            error: Some(error.clone()),
            output: Some("  exact partial output\n".repeat(300)),
            ..TaskReportTask::default()
        });
        report.record_execution_error(&error);
        let result = crate::ai::types::ToolResult {
            tool_call_id: "call".into(),
            content: error.clone(),
            task_report: Some(report.clone()),
        };
        let payload =
            serve_tool_result_payload(&lifecycle_call("{}"), &result, false, false, true).unwrap();
        assert!(payload.len() <= MAX_SERVE_FRAME_LEN as usize);
        assert!(payload.len() < 64 * 1024);
        let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
        let preview: TaskReport = serde_json::from_value(value["task_report"].clone()).unwrap();
        assert_eq!(preview.tasks.len(), 1);
        let task = &preview.tasks[0];
        assert_eq!(task.task_id, report.tasks[0].task_id);
        assert_eq!(task.description, report.tasks[0].description);
        assert_eq!(task.output, report.tasks[0].output);
        assert!(!task.output_truncated);
        assert!(task.output_total_bytes.is_none());
        for (error, truncated, total, shown) in [
            (
                preview.error.as_ref().unwrap(),
                preview.error_truncated,
                preview.error_total_bytes,
                preview.error_shown_bytes,
            ),
            (
                task.error.as_ref().unwrap(),
                task.error_truncated,
                task.error_total_bytes,
                task.error_shown_bytes,
            ),
        ] {
            assert!(error.len() <= TASK_REPORT_PREVIEW_BYTES);
            assert!(error.starts_with("collector diagnostic\n"));
            assert!(error.ends_with("\nfinal error context 界🙂"));
            assert!(truncated);
            assert_eq!(total, Some(result.content.len()));
            assert!(shown.unwrap() < error.len());
        }
        assert_eq!(value["output_truncated"], true);
        assert_eq!(value["output_total_bytes"], result.content.len());
        assert_eq!(result.task_report.as_ref(), Some(&report));
        assert_eq!(report.error.as_deref(), Some(error.as_str()));
        assert!(!report.error_truncated);
        assert!(!report.tasks[0].error_truncated);
    }

    #[test]
    fn task_report_live_payload_omits_oversized_metadata_without_authoritative_snapshot() {
        use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
        let oversized = "\u{0000}".repeat(MAX_SERVE_FRAME_LEN as usize / 6 + 1);
        let mut report = TaskReport::for_task(TaskReportTask {
            task_id: Some("active".into()),
            description: oversized.clone(),
            active: true,
            status: "running".into(),
            ..TaskReportTask::default()
        });
        report.snapshot = true;
        report.error = Some("collector diagnostic".into());
        let result = crate::ai::types::ToolResult {
            tool_call_id: "call".into(),
            content: "exact text".into(),
            task_report: Some(report.clone()),
        };
        for payload in [
            serve_tool_result_payload(&lifecycle_call("{}"), &result, false, false, true).unwrap(),
            serve_subagent_progress_payload("exact text", &report).unwrap(),
        ] {
            assert!(payload.len() <= MAX_SERVE_FRAME_LEN as usize);
            let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
            let preview: TaskReport = serde_json::from_value(value["task_report"].clone()).unwrap();
            assert!(!preview.snapshot);
            assert!(preview.tasks.is_empty());
            assert_eq!(preview.tasks_omitted, Some(1));
            assert_eq!(preview.error, report.error);
        }
        assert!(report.snapshot);
        assert_eq!(report.tasks.len(), 1);
        let mut call = lifecycle_call("{}");
        call.id = oversized;
        assert!(serve_tool_result_payload(&call, &result, false, false, true).is_none());
    }

    #[test]
    fn task_report_oversized_tool_payload_preserves_metadata_and_marks_body_previews() {
        use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
        let body = "x".repeat(MAX_SERVE_FRAME_LEN as usize + 1);
        let mut report = TaskReport::for_task(TaskReportTask {
            task_id: Some("first".into()),
            description: "first\nsecond description line".into(),
            agent: "build".into(),
            model: "Model with spaces".into(),
            status: "completed".into(),
            output: Some(body.clone()),
            ..TaskReportTask::default()
        });
        report.tasks.push(TaskReportTask {
            task_id: Some("second".into()),
            description: "Second result".into(),
            agent: "review".into(),
            model: "Second model".into(),
            status: "failed".into(),
            error: Some("actual error".into()),
            output: Some("  exact partial output  \n".into()),
            ..TaskReportTask::default()
        });
        let result = crate::ai::types::ToolResult {
            tool_call_id: "call".into(),
            content: body.clone(),
            task_report: Some(report.clone()),
        };
        let payload =
            serve_tool_result_payload(&lifecycle_call("{}"), &result, true, false, true).unwrap();
        assert!(payload.len() < MAX_SERVE_FRAME_LEN as usize);
        let value: serde_json::Value = serde_json::from_str(&payload).unwrap();
        let preview: TaskReport = serde_json::from_value(value["task_report"].clone()).unwrap();
        assert_eq!(preview.tasks.len(), 2);
        assert!(preview.tasks[0].output_truncated);
        assert_eq!(preview.tasks[0].description, report.tasks[0].description);
        assert_eq!(preview.tasks[1], report.tasks[1]);
        assert_eq!(preview.tasks[0].output.as_ref().unwrap().len(), 2000);
        assert_eq!(value["output_truncated"], true);
        assert_eq!(result.task_report.unwrap(), report);
        assert_eq!(result.content, body);
    }

    #[test]
    fn serve_tool_lifecycle_payload_preserves_identity_and_result_flags() {
        let call = lifecycle_call(r#"{"file_path":"src/main.rs"}"#);
        let started: serde_json::Value =
            serde_json::from_str(&serve_tool_started_payload(&call).unwrap()).unwrap();
        assert_eq!(started["id"], call.id);
        assert_eq!(started["name"], "read_file");
        assert_eq!(started["phase"], "started");
        assert_eq!(started["arguments"], call.function.arguments);
        assert_eq!(started["arguments_truncated"], false);
        for (ok, cached, executed) in [(false, false, true), (true, true, false)] {
            let finished: serde_json::Value = serde_json::from_str(
                &serve_tool_finished_payload(&call, "result\n带来", ok, cached, executed).unwrap(),
            )
            .unwrap();
            assert_eq!(finished["id"], call.id);
            assert_eq!(finished["phase"], "finished");
            assert_eq!(finished["output"], "result\n带来");
            assert_eq!(finished["output_truncated"], false);
            assert_eq!(finished["ok"], ok);
            assert_eq!(finished["cached"], cached);
            assert_eq!(finished["executed"], executed);
        }
    }

    #[test]
    fn serve_tool_lifecycle_preview_fits_atomic_frame_after_json_escaping() {
        for text in ["界🙂".repeat(3000), "\u{0000}\"\\\n".repeat(3000)] {
            let call = lifecycle_call(&text);
            for (payload, field) in [
                (serve_tool_started_payload(&call).unwrap(), "arguments"),
                (
                    serve_tool_finished_payload(&call, &text, true, false, true).unwrap(),
                    "output",
                ),
            ] {
                assert!(payload.len() <= MAX_SERVE_FRAME_BYTES);
                let parsed: serde_json::Value = serde_json::from_str(&payload).unwrap();
                let preview = parsed[field].as_str().unwrap();
                assert!(!preview.is_empty());
                assert!(text.starts_with(preview));
                assert_eq!(parsed[format!("{field}_truncated")], true);
                assert_eq!(parsed["id"], call.id);
            }
            assert_eq!(
                call.function.arguments, text,
                "canonical arguments remain intact"
            );
        }
        let mut call = lifecycle_call("");
        call.id = "x".repeat(MAX_SERVE_FRAME_BYTES);
        assert!(serve_tool_started_payload(&call).is_none());
        assert!(serve_tool_finished_payload(&call, "", true, false, true).is_none());
    }

    #[test]
    fn add_dir_daemon_args_forward_each_normalized_root() {
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
        let cli = crate::ai::cli::try_parse_cli_args(
            [
                "a",
                "--add-dir",
                ".",
                "--add-dir",
                "..",
                "--",
                "--add-dir is prompt text",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();
        let args = build_daemon_args(&cli, "add-dir-test");
        let forwarded = crate::ai::cli::try_parse_cli_args(
            std::iter::once("a".to_string()).chain(
                args.into_iter()
                    .skip(2)
                    .map(|arg| arg.to_string_lossy().into_owned()),
            ),
        )
        .unwrap();
        assert_eq!(forwarded.add_dirs, cli.add_dirs);
        assert_eq!(forwarded.add_dirs[0], cwd);
        assert_eq!(forwarded.args, ["--add-dir is prompt text"]);
    }

    #[test]
    fn daemon_args_contains_interactively_entered_task() {
        // `run_background` stores the interactively read task in `cli.args`;
        // re-executing from ParsedCli must preserve that input, which raw process
        // arguments do not contain.
        let mut cli = parse_cli_args(["a".to_string(), "-bg".to_string()].into_iter());
        assert!(cli.args.is_empty());
        assert!(cli.background);
        // Simulate interactive input
        let interactive_task = "请帮我重构 auth 模块并补充单测".to_string();
        cli.args = vec![interactive_task.clone()];
        // run_background generates a session_id first and writes it into cli.session
        let session_id = "test-session-123".to_string();
        cli.session = Some(session_id.clone());

        let args = build_daemon_args(&cli, &session_id);
        assert_eq!(args[0].to_string_lossy(), "--daemon-child");
        assert_eq!(args[1].to_string_lossy(), session_id);
        let args_str: Vec<String> = args
            .iter()
            .map(|s| s.to_string_lossy().to_string())
            .collect();
        assert!(
            args_str.contains(&interactive_task),
            "daemon args should contain the interactively entered task, actual args={args_str:?}"
        );
        // Must not contain a duplicate --background (the child is already the daemon)
        assert!(
            !args_str.iter().any(|s| s == "--background" || s == "-bg"),
            "daemon args must not contain --background/-bg, actual args={args_str:?}"
        );
    }

    #[test]
    fn daemon_args_forward_pure_mode_override() {
        let base = ["a".to_string(), "-bg".to_string(), "hi".to_string()];
        let forwarded = |flag: &str| {
            let cli = parse_cli_args(
                base.iter()
                    .cloned()
                    .chain([flag.to_string()])
                    .collect::<Vec<_>>()
                    .into_iter(),
            );
            build_daemon_args(&cli, "session-pure")
                .iter()
                .map(|arg| arg.to_string_lossy().to_string())
                .collect::<Vec<_>>()
        };

        // `--pure` rides as `--agent pure` so the child selects the pure agent.
        let args = forwarded("--pure");
        let agent_pos = args
            .iter()
            .position(|arg| arg == "--agent")
            .expect("--agent must reach the daemon child");
        assert_eq!(
            args.get(agent_pos + 1).map(String::as_str),
            Some("pure"),
            "--pure must forward as --agent pure, actual args={args:?}"
        );

        // `--no-pure` keeps its own flag so the child skips the startup default.
        let args = forwarded("--no-pure");
        assert!(
            args.iter().any(|arg| arg == "--no-pure"),
            "--no-pure must reach the daemon child, actual args={args:?}"
        );
    }

    #[test]
    fn daemon_args_preserves_cli_flags_and_positional() {
        let cli = parse_cli_args(
            [
                "a".to_string(),
                "--model".to_string(),
                "gpt-test".to_string(),
                "--files".to_string(),
                "a.txt,b.txt".to_string(),
                "-bg".to_string(),
                "fix the bug".to_string(),
            ]
            .into_iter(),
        );
        let session_id = "sess-xyz".to_string();
        let mut cli = cli;
        cli.session = Some(session_id.clone());
        let args = build_daemon_args(&cli, &session_id);
        let args_str: Vec<String> = args
            .iter()
            .map(|s| s.to_string_lossy().to_string())
            .collect();
        assert!(args_str.contains(&"--model".to_string()));
        assert!(args_str.contains(&"gpt-test".to_string()));
        assert!(args_str.contains(&"--files".to_string()));
        assert!(args_str.contains(&"a.txt,b.txt".to_string()));
        assert!(args_str.contains(&"fix the bug".to_string()));
    }

    #[test]
    fn daemon_args_roundtrip_via_parse() {
        let mut cli = parse_cli_args(
            [
                "a".to_string(),
                "--model".to_string(),
                "my-model".to_string(),
                "--reasoning-effort".to_string(),
                "high".to_string(),
                "-bg".to_string(),
                "do something important".to_string(),
            ]
            .into_iter(),
        );
        let session_id = "roundtrip-sess".to_string();
        cli.session = Some(session_id.clone());
        let daemon_args = build_daemon_args(&cli, &session_id);
        // Drop the leading --daemon-child <session> pair; the remainder simulates the child's argv after ai::entry strips them
        let child_argv: Vec<String> = std::iter::once("a".to_string())
            .chain(
                daemon_args
                    .iter()
                    .skip(2)
                    .map(|s| s.to_string_lossy().to_string()),
            )
            .collect();
        let reparsed = parse_cli_args(child_argv.into_iter());
        assert_eq!(reparsed.args, vec!["do something important".to_string()]);
        assert_eq!(reparsed.model.as_deref(), Some("my-model"));
        assert_eq!(
            reparsed.reasoning_effort_override,
            Some(Some(crate::ai::provider::ReasoningEffort::High))
        );
    }

    #[test]
    fn daemon_args_keep_dash_prompt_verbatim() {
        // The parent already parsed this prompt; the rebuilt argv must not let
        // the child read it as options again.
        let prompt = "-x --model other \"quoted\"";
        let cli = parse_cli_args(["a", "-bg", "--", prompt].into_iter().map(str::to_owned));
        let session_id = "dash-prompt-sess".to_string();
        let daemon_args = build_daemon_args(&cli, &session_id);
        let child_argv: Vec<String> = std::iter::once("a".to_string())
            .chain(
                daemon_args
                    .iter()
                    .skip(2)
                    .map(|s| s.to_string_lossy().to_string()),
            )
            .collect();
        let reparsed = parse_cli_args(child_argv.into_iter());
        assert_eq!(reparsed.args, vec![prompt.to_string()]);
        assert_eq!(reparsed.model, None);
    }

    #[cfg(unix)]
    #[test]
    fn live_background_helper_is_reaped_promptly() {
        // Regression: the live-handoff helper used to be dropped without
        // waiting, leaving a zombie child for the rest of the process
        // lifetime. The reaper thread must reap it as soon as it exits.
        let child = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg("exit 0")
            .spawn()
            .expect("spawn helper process");
        let pid = child.id() as i32;
        reap_live_background_helper(child);

        // `waitpid(pid, WNOHANG)` returns 0 while the child is running, its PID
        // when this test reaps it, or -1/ECHILD after the reaper thread has reaped it.
        // If this test wins the race, the reaper's `wait` fails with ECHILD,
        // which it ignores.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let rc = unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) };
            if rc == -1 {
                let errno = std::io::Error::last_os_error().raw_os_error();
                if errno == Some(libc::EINTR) {
                    continue; // spurious wakeup; retry the poll
                }
                assert_eq!(
                    errno,
                    Some(libc::ECHILD),
                    "helper pid {pid} should be reaped by now"
                );
                break;
            }
            if rc == pid {
                break; // this test's waitpid reaped it; also fine
            }
            assert!(
                std::time::Instant::now() < deadline,
                "helper pid {pid} was never reaped (still running or zombie)"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    #[cfg(unix)]
    #[test]
    fn attach_live_session_refuses_live_pid_without_fifo() -> std::io::Result<()> {
        // A live pid without a live-output FIFO must not be treated as completed:
        // opening the session while that process is still alive would race two
        // processes against the same SQLite history.
        let _lock = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("a-bg-no-fifo-{}", process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let prev = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();

        let result = (|| -> std::io::Result<()> {
            let session = "no-fifo-session";
            let mut child = std::process::Command::new("/bin/sh")
                .arg("-c")
                .arg("sleep 5")
                .spawn()?;
            std::fs::write(pid_path_for_session(session), child.id().to_string())?;
            let shutdown = AtomicBool::new(false);
            let outcome = attach_live_session(session, &shutdown);
            let _ = child.kill();
            let _ = child.wait();
            let outcome = outcome?;
            assert_eq!(outcome, AttachOutcome::UserDetached);
            assert!(
                pid_path_for_session(session).exists(),
                "live pid marker must stay so a later attach still refuses concurrent open"
            );
            Ok(())
        })();

        std::env::set_current_dir(&prev).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    #[cfg(unix)]
    #[test]
    fn attach_live_session_ignores_own_pid_file() -> std::io::Result<()> {
        // A fresh `a -bg` daemon writes its own pid file before entering
        // run_with_cli. Startup reattach must not mistake that marker for
        // another live process and exit before executing the daemon's task.
        let _lock = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("a-bg-self-pid-{}", process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let prev = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();

        let result = (|| -> std::io::Result<()> {
            let session = "self-pid-session";
            write_pid_file(&pid_path_for_session(session))?;
            let shutdown = AtomicBool::new(false);
            let outcome = attach_live_session(session, &shutdown)?;
            assert_eq!(outcome, AttachOutcome::BackgroundCompleted);
            Ok(())
        })();

        std::env::set_current_dir(&prev).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    #[cfg(unix)]
    #[test]
    fn live_attach_sigint_forwarding_signals_target_process() -> std::io::Result<()> {
        let mut child = std::process::Command::new("/bin/sleep").arg("30").spawn()?;
        let pid = child.id() as libc::pid_t;
        {
            let _guard = LiveAttachSignalGuard::new(pid);
            assert!(
                forward_sigint_to_live_attach_target(),
                "forwarding should signal the registered live attach target"
            );

            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            loop {
                if child.try_wait()?.is_some() {
                    break;
                }
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("target process did not exit after forwarded SIGINT");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        assert!(!forward_sigint_to_live_attach_target());
        Ok(())
    }

    /// Round-trip chunks through a live-output FIFO, then verify that attach
    /// completes immediately once the PID marker has been removed.
    #[test]
    #[cfg(unix)]
    fn live_output_fifo_roundtrip() -> std::io::Result<()> {
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::atomic::AtomicBool;

        // Both the `.pid` file and the FIFO are working-directory based, so the
        // test runs in a throwaway directory guarded by the global env lock.
        let _lock = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("a-bg-fifo-{}", process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let prev = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();

        let result = (|| -> std::io::Result<()> {
            let session = "fifo-roundtrip-session";
            write_pid_file(&pid_path_for_session(session))?;
            open_live_output_fifo(session)?;

            // A detached reader attaches; on macOS an O_RDONLY|O_NONBLOCK FIFO
            // open succeeds even without a writer.
            let mut reader = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(live_fifo_path_for_session(session))?;
            // The writer opens on demand while a reader holds the pipe.
            publish_live_output("hello background");
            publish_live_output(" world");
            let mut got = Vec::new();
            let mut buf = [0u8; 64];
            let deadline = std::time::Instant::now() + Duration::from_millis(2000);
            while got.len() < "hello background world".len() && std::time::Instant::now() < deadline
            {
                let mut pfd = libc::pollfd {
                    fd: reader.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                if unsafe { libc::poll(&mut pfd, 1, 50) } > 0 {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    got.extend_from_slice(&buf[..n]);
                }
            }
            assert_eq!(got, b"hello background world");

            // "Background process" exits: close the writer and drop the pid.
            close_live_output_fifo();
            let _ = std::fs::remove_file(pid_path_for_session(session));

            // A re-entry attach must now complete immediately (not live).
            let shutdown = AtomicBool::new(false);
            let outcome = attach_live_session(session, &shutdown)?;
            assert_eq!(outcome, AttachOutcome::BackgroundCompleted);
            Ok(())
        })();

        std::env::set_current_dir(&prev).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    #[test]
    fn serve_reasoning_chunk_offsets_preserve_utf8_and_atomic_limit() {
        let text = "é🙂\n".repeat(2000);
        let (_, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                publish_serve_frame(ServeLiveKind::ThinkingStart, "");
                publish_serve_frame(ServeLiveKind::Thinking, &text);
                publish_serve_frame(ServeLiveKind::ThinkingDone, "");
            })
        });
        let mut received = String::new();
        for (kind, payload) in &frames {
            assert!(payload.len() <= MAX_SERVE_FRAME_BYTES);
            if *kind == ServeLiveKind::ThinkingChunk {
                let (header, chunk) = payload.split_once('\n').unwrap();
                let (_, offset) = header.split_once(' ').unwrap();
                assert_eq!(offset.parse::<usize>().unwrap(), received.len());
                received.push_str(chunk);
            }
        }
        assert_eq!(received, text);
        let (_, payload) = frames.last().unwrap();
        let done: ServeThinkingDone = serde_json::from_str(payload).unwrap();
        assert_eq!(done.status, ServeThinkingStatus::Completed);
        assert_eq!(done.bytes, Some(text.len() as u64));
    }

    #[test]
    fn serve_reasoning_new_phase_closes_unfinished_reasoning() {
        let (_, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                publish_serve_frame(ServeLiveKind::ThinkingStart, "");
                publish_serve_frame(ServeLiveKind::Thinking, "partial");
                publish_serve_frame(ServeLiveKind::ThinkingStart, "");
                publish_serve_frame(ServeLiveKind::Thinking, "next phase");
                publish_serve_frame(ServeLiveKind::ThinkingDone, "");
            })
        });
        let closes: Vec<ServeThinkingDone> = frames
            .iter()
            .filter_map(|(kind, payload)| {
                (*kind == ServeLiveKind::ThinkingDone)
                    .then(|| serde_json::from_str(payload).unwrap())
            })
            .collect();
        assert_eq!(closes.len(), 2);
        assert_eq!(closes[0].status, ServeThinkingStatus::Interrupted);
        assert_eq!(closes[1].status, ServeThinkingStatus::Completed);
    }

    #[test]
    fn serve_reasoning_deferred_close_marks_unexpected_exit() {
        let (_, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                publish_serve_frame(ServeLiveKind::ThinkingStart, "");
                publish_serve_frame(ServeLiveKind::Thinking, "partial");
                let finalizer = defer_serve_thinking_close();
                publish_serve_frame(ServeLiveKind::ThinkingDone, "");
                drop(finalizer);
            })
        });
        let closes: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::ThinkingDone)
            .collect();
        assert_eq!(closes.len(), 1);
        let done: ServeThinkingDone = serde_json::from_str(&closes[0].1).unwrap();
        assert_eq!(done.status, ServeThinkingStatus::Interrupted);
    }

    #[test]
    #[cfg(unix)]
    fn serve_reasoning_backpressure_records_loss_and_retries_close() -> std::io::Result<()> {
        use std::os::unix::fs::OpenOptionsExt;

        let _lock = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let session = std::env::temp_dir().join(format!(
            "a-serve-reasoning-{}-{}",
            process::id(),
            uuid::Uuid::new_v4()
        ));
        open_live_output_fifo(session.to_str().unwrap())?;
        struct Cleanup;
        impl Drop for Cleanup {
            fn drop(&mut self) {
                close_live_output_fifo();
                with_serve_thinking_state(|state| *state = ServeThinkingPublishState::default());
            }
        }
        let _cleanup = Cleanup;
        with_serve_thinking_state(|state| *state = ServeThinkingPublishState::default());
        let mut reader = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(live_fifo_path_for_session(session.to_str().unwrap()))?;
        let drain = |reader: &mut File| -> std::io::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => bytes.extend_from_slice(&buf[..n]),
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(error) => return Err(error),
                }
            }
            Ok(bytes)
        };
        with_serve_live_streaming_for_test(true, || -> std::io::Result<()> {
            publish_serve_frame(ServeLiveKind::ThinkingStart, "");
            publish_serve_frame(ServeLiveKind::Thinking, "prefix");
            let prefix = drain(&mut reader)?;
            assert!(!prefix.is_empty());

            // Fill the actual nonblocking pipe with no concurrent reader.
            let fill = [b'x'; 4096];
            let mut full = false;
            for _ in 0..1024 {
                if !publish_live_output_bytes_impl(&fill, false) {
                    full = true;
                    break;
                }
            }
            assert!(full, "the bounded pipe must exert backpressure");
            let started = std::time::Instant::now();
            publish_serve_frame(ServeLiveKind::Thinking, "missing tail");
            publish_serve_frame(ServeLiveKind::ThinkingDone, "");
            assert!(
                started.elapsed() < Duration::from_secs(1),
                "publishing must not wait for the reader"
            );
            drain(&mut reader)?;

            // A failed close remains retryable, with the loss recorded in it.
            publish_serve_frame(ServeLiveKind::ThinkingDone, "");
            let close = drain(&mut reader)?;
            assert_eq!(close[0], ServeLiveKind::ThinkingDone as u8);
            let len = u32::from_be_bytes(close[1..5].try_into().unwrap()) as usize;
            assert_eq!(close.len(), 5 + len);
            let done: ServeThinkingDone = serde_json::from_slice(&close[5..]).unwrap();
            assert_eq!(done.status, ServeThinkingStatus::FrameLoss);
            assert_eq!(done.bytes, Some("prefixmissing tail".len() as u64));
            assert!(done.dropped_frames >= 2);
            publish_serve_frame(ServeLiveKind::ThinkingDone, "");
            assert!(
                drain(&mut reader)?.is_empty(),
                "a delivered close must be deduplicated"
            );
            Ok(())
        })
    }

    #[test]
    #[cfg(unix)]
    fn live_stdio_relay_forwards_terminal_bytes_to_fifo() -> std::io::Result<()> {
        use std::os::unix::fs::OpenOptionsExt;

        let _lock = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("a-bg-stdio-relay-{}", process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let prev = std::env::current_dir().unwrap();
        std::env::set_current_dir(&dir).unwrap();

        let result = (|| -> std::io::Result<()> {
            let session = "stdio-relay-session";
            open_live_output_fifo(session)?;
            let mut reader = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(live_fifo_path_for_session(session))?;

            let mut pipe_fds = [-1; 2];
            if unsafe { libc::pipe(pipe_fds.as_mut_ptr()) } == -1 {
                return Err(std::io::Error::last_os_error());
            }
            let read_fd = unsafe { OwnedFd::from_raw_fd(pipe_fds[0]) };
            let write_fd = unsafe { OwnedFd::from_raw_fd(pipe_fds[1]) };
            spawn_live_stdio_relay(read_fd)?;

            let mut writer = File::from(write_fd);
            writer.write_all(b"running execute_command\n")?;
            writer.flush()?;
            drop(writer);

            let mut got = Vec::new();
            let mut buf = [0u8; 64];
            let deadline = std::time::Instant::now() + Duration::from_millis(2000);
            while got.len() < "running execute_command\n".len()
                && std::time::Instant::now() < deadline
            {
                let mut pfd = libc::pollfd {
                    fd: reader.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                if unsafe { libc::poll(&mut pfd, 1, 50) } > 0 {
                    let n = reader.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    got.extend_from_slice(&buf[..n]);
                }
            }
            assert_eq!(got, b"running execute_command\n");
            close_live_output_fifo();
            Ok(())
        })();

        std::env::set_current_dir(&prev).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }
}
