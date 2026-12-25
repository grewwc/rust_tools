//! TraeCLI subagent backend: headless execution via `traecli exec --json`.
//!
//! Session defaults prefer TraeCLI when its binary is available; explicit
//! `/use` selections or a `backend` argument on a `task_spawn` item
//! override that preference. All task control block
//! semantics (task registry, result channel, futex, evidence ledger,
//! cancellation) stay owned by the existing `task_spawn` / `task_wait` layer.
//! This runner retries transient backend failures, resuming a captured session
//! when available.
//!
//! The runner expects JSONL events from `exec --json` on stdout.
//!
//! Isolation contract:
//! - Runs persist sessions (deliberately not `--ephemeral`) with `-C <cwd>` as
//!   working root, so follow-up tasks can resume them via
//!   `backend_continue_from`. Sessions live in TraeCLI's own store
//!   (`~/.trae/cli/` sqlite), never in the workspace.
//! - `--permission-mode` is deliberately omitted: `exec` rejects `default`
//!   (it cannot ask the user for approvals), and `auto`/`bypass_permissions`
//!   would weaken safety. The headless default resolves approvals itself.
//!   Approval policy is not selectable from `task_spawn`.
//! - Agent-team tasks default to host filesystem access. Outside agent-team,
//!   workspace tasks (`inherit` contains `cwd`) use `workspace-write` and
//!   scratch tasks use `read-only`. An explicit `backend_sandbox` selects a
//!   restriction for a fresh session. Team continuations require a compatible
//!   team launch record. Ordinary continuations explicitly select a restricted
//!   sandbox and reject recorded host-access threads.
//! - `exec` never prompts the user. Blocked actions surface as tool errors
//!   the agent sees and self-reports in its final message, which flows back
//!   as the subagent result. CLI-level failures print `Error: ...` to stderr
//!   with a non-zero exit, surfaced via the stderr-head fallback below.
//! - TraeCLI approval settings apply to its own tool catalog. The global
//!   `approval_policy` and name-based `--disallowed-tool` cannot reproduce
//!   native `ai.tools.permissions` exact/prefix rules with per-tool asks.
//!   Created proxy/team threads forward native additional write roots through
//!   `--add-dir` when writes are enabled. It adds directories to workspace-write;
//!   host access covers every path the host user can access.
//! - Main-agent side-notes are retained in the parent task queue after
//!   completion/cancellation and prepended when a continuation is dispatched.
//!   The runner sends each prompt once through stdin.

use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::LazyLock;
#[cfg(test)]
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
#[cfg(test)]
use std::time::{Duration, Instant};

use serde_json::Value;

use super::backend::{BackendId, BackendSandbox, ExternalSubagentSpec, TRAECLI_HOST_SANDBOX};
#[cfg(test)]
use super::backend::{BackendUsageAccounting, ContinueContext, SubagentBackend};
#[cfg(test)]
use super::backend_session::looks_like_session_id;
#[cfg(test)]
use super::backend_session::{
    self, SessionSlot as TraeCliSessionSlot, SessionState as TraeCliSessionState,
};
pub(super) use super::exec::ExecOutcome as TraeCliOutcome;
#[cfg(test)]
use super::exec::args::{
    append_original_image_paths, full_prompt, prompt_payload, render_session_mcp_override,
};
use super::exec::args::{
    configured_binary, initial_sandbox as effective_sandbox, normalize_cwd, ordinary_sandbox,
    push_add_dir_args, session_mcp_config_override,
};
use super::exec::diagnostics::{
    ERROR_CODE_FIELDS, LEGACY_AUTH_MARKERS, auth_text, is_auth_error_value,
};
#[cfg(test)]
use super::exec::events::{
    ActiveItems as TraeCliActiveItems, record_event as record_traecli_event,
};
use super::exec::events::{
    completed_agent_message, message_text as traecli_message_text, stdout_hint, thread_started_id,
    truncate_head,
};
#[cfg(test)]
use super::exec::process::EXEC_STDOUT_DRAIN_GRACE;
#[cfg(test)]
use super::exec::{
    self, EXEC_IDLE_TIMEOUT as TRAECLI_IDLE_TIMEOUT, EvidenceSlot as TraeCliEvidenceSlot,
    ExecTimeouts, publish_session as publish_traecli_session,
    retry_backoff as traecli_retry_backoff,
};
use super::exec::{AttemptFailure, ExecExit, ExecLaunch, ExecProfile, ExecStop};
#[cfg(test)]
use super::registry::lock_unpoisoned;

pub(crate) use proxy::{ProxyOutputMode, ProxyTranscript, run_proxy_turn};
mod proxy;

pub(crate) fn traecli_binary() -> String {
    configured_binary("TRAECLI_BIN", "traecli")
}

/// Cheap preflight used when a task is admitted: an absent binary is a
/// definite startup failure, so `task_spawn` can report it in its immediate
/// per-task status instead of waiting for the runner's startup watchdog.
pub(crate) fn traecli_binary_available() -> bool {
    binary_available(&traecli_binary())
}

fn binary_available(binary: &str) -> bool {
    let path = Path::new(&binary);
    if path.components().count() > 1 {
        return path.is_file();
    }
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(&binary).is_file()))
        .unwrap_or(false)
}

/// Built-in default TraeCLI model, used when neither the call, the
/// environment, nor the config names one. TraeCLI identifiers are
/// case-sensitive: keep the exact spelling printed by `traecli models`.
pub(crate) const TRAECLI_BUILTIN_DEFAULT_MODEL: &str = "GPT-5.6-Sol";

/// Resolve the TraeCLI model: explicit per-call value first, then
/// `TRAECLI_MODEL`, then `ai.traecli.default_model`, otherwise the built-in
/// default. Never fed from the parent model name: the two model registries
/// use different naming.
#[cfg(test)]
pub(crate) fn traecli_model(spec: &ExternalSubagentSpec) -> String {
    traecli_model_for(spec.model.as_deref())
}

/// Resolve the effective TraeCLI model from a per-call or session pick without
/// requiring a full spec. Task preparation prefers the per-call pick over the
/// session pick before passing it here; environment/config defaults follow.
pub(crate) fn traecli_model_for(explicit: Option<&str>) -> String {
    let env = std::env::var("TRAECLI_MODEL").ok();
    let config = crate::commonw::configw::get_all_config()
        .get_opt(crate::ai::config_schema::AiConfig::TRAECLI_DEFAULT_MODEL);
    resolve_traecli_model(explicit, env.as_deref(), config.as_deref())
}

/// Pure precedence chain behind [`traecli_model`], kept separate so tests do
/// not depend on process environment or user config.
pub(crate) fn resolve_traecli_model(
    explicit: Option<&str>,
    env: Option<&str>,
    config: Option<&str>,
) -> String {
    for candidate in [explicit, env, config] {
        if let Some(name) = candidate.map(str::trim).filter(|s| !s.is_empty()) {
            return name.to_string();
        }
    }
    TRAECLI_BUILTIN_DEFAULT_MODEL.to_string()
}

fn attempt_sandbox(spec: &ExternalSubagentSpec) -> Result<&'static str, String> {
    let Some(thread_id) = spec.resume_session.as_deref() else {
        return Ok(effective_sandbox(spec));
    };
    let recorded = spec.parent_history.as_deref().map(|history| {
        crate::ai::history::read_traecli_task_sandbox(history, thread_id, spec.agent_team_mode)
    });
    let recorded = recorded
        .transpose()
        .map_err(|error| format!("Could not read the TraeCLI thread sandbox record: {error}"))?
        .flatten();
    if let Some(policy) = recorded.as_deref().and_then(BackendSandbox::parse) {
        return Ok(policy.as_str());
    }
    match recorded.as_deref() {
        Some(TRAECLI_HOST_SANDBOX) if spec.agent_team_mode => Ok(TRAECLI_HOST_SANDBOX),
        Some(TRAECLI_HOST_SANDBOX) => Err(
            "This TraeCLI thread was started with host filesystem access in agent-team mode. \
             Continue it in agent-team mode or start a new task without 'backend_continue_from'."
                .to_string(),
        ),
        None if !spec.agent_team_mode => Ok(ordinary_sandbox(spec)),
        _ => Err(format!(
            "The TraeCLI thread has no compatible sandbox record in this {} session. \
             Start a new task without 'backend_continue_from'.",
            if spec.agent_team_mode {
                "agent-team"
            } else {
                "task"
            }
        )),
    }
}

pub(super) static PROFILE: ExecProfile = ExecProfile {
    backend: BackendId::TRAECLI,
    binary: traecli_binary,
    usage_source: "subagent:traecli",
    own_process_group: false,
    prepare_launch: |spec| {
        Ok(ExecLaunch::new(
            normalize_cwd(&spec.cwd),
            attempt_sandbox(spec)?,
        ))
    },
    build_args: |spec, launch, roots| {
        build_subagent_exec_args(
            spec,
            spec.model
                .clone()
                .unwrap_or_else(|| traecli_model_for(None)),
            launch.sandbox,
            roots,
        )
    },
    record_launch: |history, thread, launch, team| {
        crate::ai::history::write_traecli_task_sandbox(history, thread, launch.sandbox, team)
    },
    thread_id: |event| thread_started_id(event).filter(|id| !id.trim().is_empty()),
    verdict: traecli_verdict,
};

/// Build the headless TraeCLI command for a subagent run.
///
/// Fresh runs are `exec --json` with `--skip-git-repo-check`, an explicit
/// `-C` working root, and `-s <effective_sandbox>`: the caller's explicit
/// `backend_sandbox` when set, otherwise the mode default. Runs persist so follow-up tasks can
/// resume them via `backend_continue_from`. Resume runs are `exec resume
/// --json --skip-git-repo-check --all <session>`: TraeCLI retains the working
/// root and skills. Ordinary resumes pin a restricted sandbox via config,
/// including legacy and raw IDs with no local launch record.
#[cfg(test)]
pub(crate) fn build_traecli_args(spec: &ExternalSubagentSpec) -> Vec<String> {
    build_subagent_exec_args(
        spec,
        traecli_model(spec),
        attempt_sandbox(spec).unwrap(),
        &[],
    )
}

fn build_subagent_exec_args(
    spec: &ExternalSubagentSpec,
    model: String,
    sandbox: &str,
    writable_roots: &[PathBuf],
) -> Vec<String> {
    let resume_session = spec
        .resume_session
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut args = build_exec_args(
        &spec.cwd,
        resume_session,
        model,
        spec.reasoning_effort.as_deref(),
        sandbox,
        writable_roots,
    );
    if resume_session.is_none() {
        push_image_args(&mut args, spec);
    }
    if let Some(override_value) = session_mcp_config_override(spec) {
        args.push("-c".to_string());
        args.push(override_value);
    }
    if resume_session.is_some() && !spec.agent_team_mode {
        args.extend(["-c".to_string(), format!("sandbox_mode={sandbox}")]);
    }
    args
}

fn build_exec_args(
    cwd: &Path,
    resume_session: Option<&str>,
    model: String,
    reasoning_effort: Option<&str>,
    sandbox: &str,
    writable_roots: &[PathBuf],
) -> Vec<String> {
    let mut args = if let Some(session) = resume_session {
        vec![
            "exec".to_string(),
            "resume".to_string(),
            "--json".to_string(),
            "--skip-git-repo-check".to_string(),
            "--all".to_string(),
            session.to_string(),
        ]
    } else {
        vec![
            "exec".to_string(),
            "--json".to_string(),
            "--skip-git-repo-check".to_string(),
            "-C".to_string(),
            normalize_cwd(cwd).to_string_lossy().into_owned(),
            "-s".to_string(),
            sandbox.to_string(),
        ]
    };
    if resume_session.is_none() && sandbox != BackendSandbox::ReadOnly.as_str() {
        push_add_dir_args(&mut args, cwd, writable_roots);
    }
    args.extend(["-m".to_string(), model]);
    if let Some(effort) = reasoning_effort.and_then(normalize_traecli_reasoning_effort) {
        args.push("-c".to_string());
        args.push(format!("model_reasoning_effort={effort}"));
    }
    args
}

pub(super) fn proxy_command(launch: &super::backend::ProxyLaunch<'_>) -> std::process::Command {
    let mut command = std::process::Command::new(traecli_binary());
    command.args(build_exec_args(
        launch.cwd,
        launch.session_id,
        launch.identity.model.clone(),
        launch.identity.reasoning_effort.as_deref(),
        TRAECLI_HOST_SANDBOX,
        launch.writable_roots,
    ));
    launch.push_prompt_args(&mut command);
    command
}

/// Normalize effort for both TraeCLI argv and display. TraeCLI has no "off"
/// tier, so `none`/`minimal` clamp to `low`; other supported tiers pass through.
/// Unknown values are omitted so the backend default wins.
pub(crate) fn normalize_traecli_reasoning_effort(effort: &str) -> Option<&str> {
    match effort.trim() {
        "none" | "minimal" => Some("low"),
        effort @ ("low" | "medium" | "high" | "xhigh" | "max") => Some(effort),
        _ => None,
    }
}

/// Attach the parent turn's original images to the child's first request.
/// TraeCLI's `exec` accepts one `-i/--image <FILE>` per image; resume runs
/// already carry them in the persisted session, so only the path hint is
/// re-sent there.
fn push_image_args(args: &mut Vec<String>, spec: &ExternalSubagentSpec) {
    for path in &spec.image_files {
        args.push("-i".to_string());
        args.push(path.clone());
    }
}

#[cfg(test)]
pub(crate) fn parse_stream_json_output(output: &str) -> Option<TraeCliOutcome> {
    parse_traecli_output(output).outcome
}

#[derive(Default)]
struct ParsedTraeCliOutput<'a> {
    outcome: Option<TraeCliOutcome>,
    terminal_error: Option<&'a str>,
    auth_error: Option<&'a str>,
}

/// Fold assistant messages, usage, and session discovery into the outcome.
/// Track terminal diagnostics independently so a partial answer or generic
/// wrapper message cannot hide an authentication failure.
fn parse_traecli_output(output: &str) -> ParsedTraeCliOutput<'_> {
    let mut parsed = ParsedTraeCliOutput::default();
    let mut outcome = TraeCliOutcome::default();
    let mut turns: u64 = 0;
    let mut input_tokens: u64 = 0;
    let mut output_tokens: u64 = 0;
    let mut saw_usage = false;
    let mut messages: Vec<String> = Vec::new();
    let mut error_text: Option<String> = None;

    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        let value: Value = match serde_json::from_str(trimmed) {
            Ok(value) => value,
            Err(_) => continue,
        };
        let event_type = value.get("type").and_then(Value::as_str).unwrap_or("");
        match event_type {
            "thread.started" => {
                if outcome.session_id.is_none() {
                    outcome.session_id = thread_started_id(&value).map(str::to_string);
                }
            }
            "item.completed" => {
                if let Some(text) = completed_agent_message(&value) {
                    let text = traecli_message_text(text, |_, _| {});
                    if !text.trim().is_empty() {
                        messages.push(text);
                    }
                }
            }
            "turn.completed" => {
                turns += 1;
                if let Some(usage) = value.get("usage") {
                    if let Some(n) = usage.get("input_tokens").and_then(Value::as_u64) {
                        input_tokens += n;
                        saw_usage = true;
                    }
                    if let Some(n) = usage.get("output_tokens").and_then(Value::as_u64) {
                        output_tokens += n;
                        saw_usage = true;
                    }
                }
            }
            "error" | "turn.failed" => {
                let nested = value.get("error");
                if parsed.auth_error.is_none()
                    && (is_auth_error_value(&value) || nested.is_some_and(is_auth_error_value))
                {
                    parsed.auth_error = Some(trimmed);
                }
                if parsed.terminal_error.is_none()
                    && (event_type == "turn.failed"
                        || nested.is_some_and(|error| {
                            error.is_object() || value.get("message").is_some()
                        })
                        || ERROR_CODE_FIELDS
                            .iter()
                            .any(|field| value.get(field).is_some()))
                {
                    parsed.terminal_error = Some(trimmed);
                }
                // Keep the existing result and retry inputs for non-auth failures.
                if event_type == "error" && error_text.is_none() {
                    error_text = value
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or_else(|| {
                            value
                                .get("error")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        })
                        .or_else(|| Some(trimmed.to_string()));
                }
            }
            _ => {}
        }
    }

    if turns == 0 && messages.is_empty() && error_text.is_none() {
        return parsed;
    }
    if turns > 0 {
        outcome.num_turns = Some(turns);
    }
    if saw_usage {
        outcome.input_tokens = Some(input_tokens);
        outcome.output_tokens = Some(output_tokens);
    }
    outcome.messages = messages;
    match outcome.messages.last() {
        Some(text) => outcome.result = text.clone(),
        None => {
            outcome.result = error_text.unwrap_or_default();
            outcome.is_error = true;
        }
    }
    parsed.outcome = Some(outcome);
    parsed
}

/// Failures that cannot be fixed by replaying the same request.
///
/// The classifier stays conservative. Spawn errors mean the executable,
/// permissions, or working directory is wrong on the first attempt, and the
/// auth/config/argument markers below are CLI-level diagnostics that would
/// repeat identically. Startup timeouts, provider disconnects, rate limits,
/// and unclassified non-zero exits remain retryable.
fn is_permanent_traecli_error(error: &str) -> bool {
    if error.starts_with("failed to spawn traecli:") {
        return true;
    }
    let lower = error.to_ascii_lowercase();
    const CONFIG_MARKERS: &[&str] = &[
        "invalid configuration",
        "configuration error",
        "config error",
        "unexpected argument",
        "invalid argument",
        "invalid value",
    ];
    LEGACY_AUTH_MARKERS
        .iter()
        .chain(CONFIG_MARKERS)
        .any(|marker| lower.contains(marker))
}

fn traecli_auth_context(binary: &str, cwd: &Path) -> String {
    let cwd = std::path::absolute(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let program = Path::new(binary);
    let binary_path = if program.components().count() > 1 || program.is_absolute() {
        Some(cwd.join(program))
    } else {
        std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|dir| cwd.join(dir).join(program))
                .find(|path| {
                    #[cfg(unix)]
                    if check_effective_access(path, libc::X_OK).is_err() {
                        return false;
                    }
                    path.is_file()
                })
        })
    };
    let binary = binary_path.map_or_else(
        || format!("{binary:?} (PATH lookup unresolved)"),
        |path| format!("{path:?}"),
    );

    // The child inherits the environment. Relative roots resolve from its cwd.
    let (origin, root) = ["TRAECLI_HOME", "TRAE_HOME"]
        .into_iter()
        .find_map(|var| {
            std::env::var_os(var)
                .filter(|value| !value.is_empty())
                .map(|value| (var, Some(cwd.join(value))))
        })
        .unwrap_or_else(|| {
            (
                "default ~/.trae/cli",
                dirs::home_dir().map(|home| cwd.join(home).join(".trae/cli")),
            )
        });
    let root = root.map_or_else(
        || format!("{origin} (home directory unavailable, exists=unknown, readable=unknown)"),
        |path| format!("{path:?} ({origin}, {})", credential_root_metadata(&path)),
    );
    #[cfg(unix)]
    // SAFETY: geteuid takes no arguments and has no memory safety preconditions.
    let uid = unsafe { libc::geteuid() }.to_string();
    #[cfg(not(unix))]
    let uid = "unavailable";
    format!(
        "TraeCLI runtime\n  binary={binary}\n  effective UID={uid}\n  cwd={cwd:?}\n  credential root={root}"
    )
}

fn credential_root_metadata(path: &Path) -> String {
    use std::io::ErrorKind;

    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => {
            #[cfg(unix)]
            let readable = match check_effective_access(path, libc::R_OK) {
                Ok(()) => "yes",
                Err(error) if error.kind() == ErrorKind::PermissionDenied => "no",
                Err(_) => "unknown",
            };
            #[cfg(not(unix))]
            let readable = "unknown";
            format!("exists=yes, readable={readable}")
        }
        Ok(_) => "exists=yes, readable=no (expected a directory)".to_string(),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            "exists=no, readable=no".to_string()
        }
        Err(error) if error.kind() == ErrorKind::PermissionDenied => {
            "exists=unknown, readable=no (permission denied)".to_string()
        }
        Err(error) => format!("exists=unknown, readable=unknown ({error})"),
    }
}

#[cfg(unix)]
fn check_effective_access(path: &Path, mode: libc::c_int) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;

    let path = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: path is a live NUL-terminated string. The call only checks permissions.
    let result = unsafe { libc::faccessat(libc::AT_FDCWD, path.as_ptr(), mode, libc::AT_EACCESS) };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// The two retries wait 1s then 2s; retry numbers are one-based.
fn traecli_exit_error(
    outcome: Option<&TraeCliOutcome>,
    status: ExitStatus,
    stdout: &str,
    stderr: &str,
) -> Option<String> {
    if let Some(outcome) = outcome {
        if outcome.result.trim().is_empty() {
            return Some("traecli produced an empty result".to_string());
        }
        if outcome.is_error {
            return Some(format!(
                "traecli subagent failed: {}",
                outcome.result.trim()
            ));
        }
        if !status.success() {
            let stderr_tail = truncate_head(stderr.trim(), 2000);
            let detail = if stderr_tail.is_empty() {
                outcome.result.trim()
            } else {
                &stderr_tail
            };
            return Some(format!("traecli exited with status {status}: {detail}"));
        }
        return None;
    }

    // No result-bearing events: surface whatever the CLI printed. Errors normally
    // land on stderr (`Error: ...`, non-zero exit), but keep the first
    // stdout line without an object prefix as a hint if the event shape changes.
    let stderr_tail = truncate_head(stderr.trim(), 2000);
    let hint = stdout_hint(stdout);
    let error = if status.success() {
        match hint {
            Some(hint) => format!("traecli produced no result event: {hint}"),
            None => "traecli produced no result event".to_string(),
        }
    } else if stderr_tail.is_empty() {
        match hint {
            Some(hint) => format!("traecli exited with status {status}: {hint}"),
            None => format!("traecli exited with status {status} and no result event"),
        }
    } else {
        format!("traecli exited with status {status}: {stderr_tail}")
    };
    Some(error)
}

fn traecli_verdict(mut exit: ExecExit<'_>) -> Result<TraeCliOutcome, AttemptFailure> {
    let parsed = parse_traecli_output(exit.stdout);
    let exit_error = exit.error("traecli", |status| {
        traecli_exit_error(parsed.outcome.as_ref(), status, exit.stdout, exit.stderr)
    });
    let auth_error = parsed.auth_error.or_else(|| {
        exit_error.as_ref()?;
        auth_text(exit.stdout, exit.stderr)
    });
    if matches!(exit.stop, ExecStop::Exited) || auth_error.is_some() {
        exit.remember_evidence(parsed.outcome.as_ref());
    }
    if let Some(failure) =
        exit.record_failure("TraeCLI", exit_error.as_deref(), parsed.terminal_error)
    {
        return Err(failure);
    }
    if matches!(exit.stop, ExecStop::Cancelled) {
        return Err(AttemptFailure::permanent("traecli subagent cancelled"));
    }
    if let Some(detail) = auth_error {
        let status = exit.status.map_or_else(
            || "exit status unavailable".to_string(),
            |status| status.to_string(),
        );
        let context = traecli_auth_context(exit.binary, &exit.launch.cwd);
        return Err(AttemptFailure::permanent(format!(
            "traecli authentication blocked ({status}): {detail}\n\n{context}\n\n\
             Check TraeCLI sign-in and account access for this user and credential root before rerunning."
        )));
    }
    let Some(mut message) = exit_error else {
        return Ok(parsed
            .outcome
            .expect("a successful run has a parsed result"));
    };
    if let Some(hint) = read_only_sandbox_hint(exit.spec, true, &[&message, exit.stderr]) {
        message.push_str(hint);
    }
    let retryable = !(message.starts_with("traecli produced no result event")
        || message == "traecli produced an empty result"
        || matches!(exit.stop, ExecStop::IdleTimeout)
        || is_permanent_traecli_error(&message));
    if let Some(event) = parsed.terminal_error {
        if !message.contains(event) {
            message.push_str("\nTraeCLI terminal event: ");
            message.push_str(event);
        }
        if let Some(status) = exit.status
            && !message.starts_with("traecli exited with status")
        {
            message.push_str(&format!("\nTraeCLI process {status}"));
        }
    }
    Err(AttemptFailure { message, retryable })
}

#[cfg(test)]
const TRAECLI_IDLE_TIMEOUT_ERROR: &str = "traecli emitted no events for ";

#[cfg(test)]
async fn run_traecli_subagent_with(
    spec: &ExternalSubagentSpec,
    cancel: Arc<AtomicBool>,
    binary: &str,
    startup: Duration,
) -> Result<TraeCliOutcome, String> {
    run_traecli_subagent_with_timeouts(spec, cancel, binary, startup, TRAECLI_IDLE_TIMEOUT).await
}

#[cfg(test)]
async fn run_traecli_subagent_with_timeouts(
    spec: &ExternalSubagentSpec,
    cancel: Arc<AtomicBool>,
    binary: &str,
    startup: Duration,
    idle: Duration,
) -> Result<TraeCliOutcome, String> {
    run_traecli_subagent_with_session(spec, cancel, binary, startup, idle, None, None, None).await
}

#[cfg(test)]
async fn run_traecli_subagent_with_session(
    spec: &ExternalSubagentSpec,
    cancel: Arc<AtomicBool>,
    binary: &str,
    startup: Duration,
    idle: Duration,
    session_slot: Option<TraeCliSessionSlot>,
    evidence: Option<TraeCliEvidenceSlot>,
    usage: Option<crate::ai::request::LlmUsageAccount>,
) -> Result<TraeCliOutcome, String> {
    let mut spec = spec.clone();
    spec.model = Some(traecli_model(&spec));
    exec::run_with_session(
        &PROFILE,
        &spec,
        cancel,
        binary,
        ExecTimeouts { startup, idle },
        session_slot,
        evidence,
        usage,
    )
    .await
}

#[cfg(test)]
pub(super) fn run_traecli_blocking_with(
    spec: &ExternalSubagentSpec,
    cancel: Arc<AtomicBool>,
    binary: &str,
    startup: Duration,
    sessions: Vec<TraeCliSessionSlot>,
) -> Result<TraeCliOutcome, String> {
    run_traecli_blocking_with_evidence(spec, cancel, binary, startup, sessions, None)
}

#[cfg(test)]
fn run_traecli_blocking_with_evidence(
    spec: &ExternalSubagentSpec,
    cancel: Arc<AtomicBool>,
    binary: &str,
    startup: Duration,
    sessions: Vec<TraeCliSessionSlot>,
    evidence: Option<TraeCliEvidenceSlot>,
) -> Result<TraeCliOutcome, String> {
    run_traecli_blocking_with_timeouts(
        spec,
        cancel,
        binary,
        startup,
        TRAECLI_IDLE_TIMEOUT,
        sessions,
        evidence,
    )
}

#[cfg(test)]
fn run_traecli_blocking_with_timeouts(
    spec: &ExternalSubagentSpec,
    cancel: Arc<AtomicBool>,
    binary: &str,
    startup: Duration,
    idle: Duration,
    sessions: Vec<TraeCliSessionSlot>,
    evidence: Option<TraeCliEvidenceSlot>,
) -> Result<TraeCliOutcome, String> {
    run_traecli_blocking_attempt(
        spec,
        traecli_model(spec),
        attempt_sandbox(spec)?,
        cancel,
        binary,
        startup,
        idle,
        sessions,
        evidence,
        None,
    )
    .map_err(|failure| failure.message)
}

#[cfg(test)]
fn run_traecli_blocking_attempt(
    spec: &ExternalSubagentSpec,
    model: String,
    sandbox: &'static str,
    cancel: Arc<AtomicBool>,
    binary: &str,
    startup: Duration,
    idle: Duration,
    sessions: Vec<TraeCliSessionSlot>,
    evidence: Option<TraeCliEvidenceSlot>,
    usage: Option<Box<dyn super::backend::BackendUsageAccounting>>,
) -> Result<TraeCliOutcome, AttemptFailure> {
    let mut spec = spec.clone();
    spec.model = Some(model);
    let launch = ExecLaunch::new(normalize_cwd(&spec.cwd), sandbox);
    exec::run_attempt(
        &PROFILE,
        &spec,
        launch,
        cancel,
        binary,
        ExecTimeouts { startup, idle },
        sessions,
        evidence,
        usage,
    )
}

const TRAECLI_READ_ONLY_SANDBOX_HINT: &str = "\n\nSandbox hint: This task ran read-only (no network; no writes outside temp). \
     Respawn with inherit: \"cwd,skills\" for workspace-write in the current workspace; \
     backend_sandbox changes only the sandbox mode, not the working root.";

const TRAECLI_POSSIBLE_READ_ONLY_SANDBOX_HINT: &str = "\n\nSandbox hint: If this failure is due to the read-only sandbox \
     (no network; no writes outside temp), respawn with inherit: \"cwd,skills\" for workspace-write in \
     the current workspace; backend_sandbox changes only the sandbox mode, not the working root.";

const TRAECLI_TEAM_READ_ONLY_SANDBOX_HINT: &str = "\n\nSandbox hint: This task ran read-only. For a fresh \
     agent-team task, set backend_sandbox to \"workspace-write\" or omit it for host filesystem access.";
const TRAECLI_TEAM_POSSIBLE_READ_ONLY_SANDBOX_HINT: &str = "\n\nSandbox hint: If this failure is due to the \
     read-only sandbox, start a fresh agent-team task with backend_sandbox set to \"workspace-write\" \
     or omit it for host filesystem access.";

/// Select advice according to the strength of the failure evidence.
/// Permission denials must identify an operation, rather than a word in a path.
/// Generic connectivity failures cannot establish that the sandbox caused them.
/// Only a fresh run provably launched `read-only` qualifies: an explicit
/// `workspace-write` suppresses the advice even without `inherit: cwd`, and a
/// resume inherits its recorded sandbox, so the spec cannot prove its mode.
fn read_only_sandbox_hint(
    spec: &ExternalSubagentSpec,
    failed: bool,
    evidence: &[&str],
) -> Option<&'static str> {
    if !failed
        || effective_sandbox(spec) != BackendSandbox::ReadOnly.as_str()
        || spec
            .resume_session
            .as_deref()
            .map(str::trim)
            .is_some_and(|session| !session.is_empty())
    {
        return None;
    }

    static DENIED_OPERATION: LazyLock<regex::Regex> = LazyLock::new(|| {
        let operation = "(?:socket|connect|bind|send|sendto|write|writing|create|creating|mkdir|touch|save|saving|append|open|openat|rename|renameat|unlink|unlinkat)";
        regex::Regex::new(&format!(
            r#"(?x)
            (?:^|:\s*)\s*
            (?:
                (?:(?:error|failed|unable|cannot|could\s+not)(?:\s+to)?\s+)?
                {operation}
                (?:
                    \s*\([^\r\n)]*\)\s*=\s*-1\s+
                    | \s*\([^\r\n)]*\)\s+(?:creation\s+)?failed\s*:\s*
                    | \s*:\s*
                    | \s+(?:creation\s+)?failed\s*:\s*
                    | \s+(?:"[^"\r\n]+"|'[^'\r\n]+'|[^\s:]+)\s*:\s*
                )
                (?:eperm\b|eacces\b|operation\s+not\s+permitted\b|permission\s+denied\b)
                |
                (?:eperm|eacces)\s*:\s*(?:operation\s+not\s+permitted|permission\s+denied)\s*,\s*
                {operation}\s+(?:"[^"\r\n]+"|'[^'\r\n]+'|[^\s:]+)
            )"#
        ))
        .expect("valid sandbox operation diagnostic regex")
    });

    let (read_only_hint, possible_read_only_hint) = if spec.agent_team_mode {
        (
            TRAECLI_TEAM_READ_ONLY_SANDBOX_HINT,
            TRAECLI_TEAM_POSSIBLE_READ_ONLY_SANDBOX_HINT,
        )
    } else {
        (
            TRAECLI_READ_ONLY_SANDBOX_HINT,
            TRAECLI_POSSIBLE_READ_ONLY_SANDBOX_HINT,
        )
    };
    let mut connectivity_failure = false;
    for text in evidence {
        let text = text.to_ascii_lowercase();
        for line in text.lines() {
            if line.contains("read-only file system")
                || line.contains("read-only filesystem")
                || DENIED_OPERATION.is_match(line)
            {
                return Some(read_only_hint);
            }
            connectivity_failure |= [
                "network is unreachable",
                "could not resolve host",
                "could not resolve proxy",
                "temporary failure in name resolution",
                "name or service not known",
                "dns lookup failed",
                "dns resolution failed",
                "connection refused",
                "failed to connect",
            ]
            .iter()
            .any(|signal| line.contains(*signal));
        }
    }
    connectivity_failure.then_some(possible_read_only_hint)
}

/// Compatibility test view of the shared, backend-scoped session index.
#[cfg(test)]
static TRAECLI_SESSIONS: LazyLock<backend_session::SessionIndex> =
    LazyLock::new(|| backend_session::session_index(BackendId::TRAECLI));

/// Keep streamed session discovery alive even if the async runner is aborted.
#[cfg(test)]
pub(super) fn track_traecli_session(task_id: &str) -> TraeCliSessionSlot {
    backend_session::track_session(BackendId::TRAECLI, task_id)
}

/// Promote a known session when publishing any terminal result. If the run
/// returned an error or its async wrapper was aborted, use the streamed slot.
/// Unknown sessions are discarded immediately; teardown never scans the store.
#[cfg(test)]
pub(crate) fn record_traecli_session(task_id: &str, session_id: Option<String>) -> Option<String> {
    backend_session::record_session(BackendId::TRAECLI, task_id, session_id)
}

/// Remove a discarded task's session without making it resumable.
#[cfg(test)]
pub(super) fn forget_traecli_session(task_id: &str) {
    backend_session::forget_session(BackendId::TRAECLI, task_id);
}

pub(super) const CONTINUE_TARGET_ERROR: &str = "backend_continue_from references '{value}', which is neither a terminal traecli \
     task_id nor a traecli session id; pass the task_id of a terminal backend 'traecli' run";

/// Resolve a `backend_continue_from` value: a recorded parent task id first,
/// else a raw TraeCLI session id passed through when it has the expected UUID
/// shape. Anything else fails closed with a chainable hint.
#[cfg(test)]
pub(crate) fn resolve_continue_target(value: &str) -> Result<String, String> {
    backend_session::resolve_continue_target(
        BackendId::TRAECLI,
        value,
        looks_like_session_id,
        CONTINUE_TARGET_ERROR,
    )
}

/// Resolve a continuation before reading its deferred notes. Both synchronous
/// and scheduled tasks use the parent's history, so child artifact cleanup
/// cannot discard notes when the original task finishes or is cancelled.
/// Raw session UUIDs also read queues of recorded terminal tasks for that
/// session, scoped by the supplied parent's history. The augmented prompt is
/// reused unchanged by backend retries; queue files are cleared only after a
/// successful process spawn, so failed resolution or launch leaves notes intact.
#[cfg(test)]
pub(crate) fn prepare_traecli_continuation(
    continue_from: Option<&str>,
    parent_history: &Path,
    prompt: &str,
) -> Result<(Option<String>, String, Vec<PathBuf>), String> {
    backend_session::prepare_continuation(
        BackendId::TRAECLI,
        &ContinueContext {
            continue_from,
            parent_history,
            prompt,
        },
        looks_like_session_id,
        CONTINUE_TARGET_ERROR,
    )
    .map(|continuation| continuation.into_parts())
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::super::backend::external_backend_test_support::terminal_test_script;
    use super::*;
    use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext, TURN_IDENTITY};
    use crate::ai::mcp::McpClient;
    use crate::ai::middleware::test_util::test_app;
    use crate::ai::tools::task_tools::{
        AsyncTaskEntry, InheritOptions, backend_session_footer, discard_tasks_for_session,
        drain_task_result, execute_task_evidence_read, insert_task_entry_for_test,
        remove_task_entry,
    };

    #[cfg(unix)]
    static PROCESS_TEST_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

    fn session_test_entry(
        os: &mut dyn aios_kernel::kernel::Kernel,
        owner_pid: u64,
        session_id: &str,
        backend: Option<SubagentBackend>,
    ) -> AsyncTaskEntry {
        let pid = os
            .spawn(
                Some(owner_pid),
                "child".to_string(),
                "goal".to_string(),
                20,
                8,
                None,
                None,
            )
            .unwrap();
        let channel = os.channel_create_tagged_with_holders(
            Some(owner_pid),
            1,
            "task-result".to_string(),
            aios_kernel::primitives::ChannelOwnerTag::TaskResult,
            vec![
                "task_result.producer".to_string(),
                "task_result.consumer".to_string(),
            ],
        );
        let completion_futex = os.futex_create(0, "task-complete".to_string());
        AsyncTaskEntry {
            evidence_history_file: None,
            session_id: session_id.to_string(),
            owner_pid,
            pid,
            result_channel_id: channel.raw(),
            completion_futex_addr: completion_futex,
            description: "session promotion".to_string(),
            agent_name: "explore".to_string(),
            backend,
            model: "backend-test-model".to_string(),
            selection_explanation: "explicit override".to_string(),
            inherit: InheritOptions::default(),
            abort_handle: None,
            cancel_stream: Arc::new(AtomicBool::new(false)),
            started_at: Instant::now(),
            dispatched_at: Some(Instant::now()),
            last_progress_notification_at: None,
            last_progress_persisted_at: None,
        }
    }

    fn check_synthesized_terminal_collection(
        captured_session: Option<&str>,
        backend: Option<SubagentBackend>,
    ) {
        let _env_guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
        if backend == Some(SubagentBackend::TraeCli) {
            let slot = track_traecli_session(&task_id);
            if let Some(session) = captured_session {
                publish_traecli_session(std::slice::from_ref(&slot), session);
            }
            assert!(resolve_continue_target(&task_id).is_err());
        }

        let root = std::env::temp_dir().join(format!(
            "traecli-session-promotion-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let mut app = test_app();
        app.session_id = format!("test-session-{}", uuid::Uuid::new_v4().simple());
        app.config.history_file = root.join("history.sqlite");
        let shared_os = app.os.clone();
        let entry = {
            let mut os = shared_os.lock().unwrap();
            let owner_pid =
                os.begin_foreground("parent".to_string(), "goal".to_string(), 10, 8, None);
            let entry = session_test_entry(os.as_mut(), owner_pid, &app.session_id, backend);
            os.set_current_pid(Some(owner_pid));
            os.kill_process(
                entry.pid,
                "subagent terminated outside publisher".to_string(),
            )
            .unwrap();
            entry
        };
        insert_task_entry_for_test(task_id.clone(), entry.clone());
        let context = DriverContext::new(
            app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        TURN_IDENTITY.sync_scope((entry.session_id.clone(), 0usize), || {
            DRIVER_CTX.sync_scope(context, || {
                let collected = {
                    let mut os = shared_os.lock().unwrap();
                    drain_task_result(os.as_mut(), &task_id, &entry, "test collection")
                        .unwrap()
                        .expect("collectable synthesized failure")
                };
                let error = format!(
                    "Subagent process pid={} terminated without publishing any output.",
                    entry.pid
                );
                assert_eq!(collected.result.status, "failed");
                assert_eq!(collected.result.error.as_deref(), Some(error.as_str()));
                assert_eq!(
                    collected.result.backend_session.as_deref(),
                    captured_session
                );
                remove_task_entry(&task_id).expect("collected task entry");

                let delivered = execute_task_evidence_read(&serde_json::json!({
                    "task_id": task_id,
                    "source": "delivered",
                }))
                .unwrap();
                let evidence: Value = serde_json::from_str(&delivered).unwrap();
                assert_eq!(evidence["task_id"], task_id);
                assert_eq!(evidence["source"], "delivered");
                assert_eq!(evidence["status"], "failed");
                let payload = evidence["payload"].as_str().unwrap();
                assert_eq!(payload, collected.rendered);
                assert!(payload.contains(&error), "{payload}");
                if let Some(session) = captured_session {
                    assert!(
                        payload.contains(&backend_session_footer(session)),
                        "{payload}"
                    );
                    assert_eq!(resolve_continue_target(&task_id).unwrap(), session);
                } else {
                    assert!(!payload.contains("Backend session:"), "{payload}");
                    assert!(!lock_unpoisoned(&TRAECLI_SESSIONS).contains_key(&task_id));
                    assert!(resolve_continue_target(&task_id).is_err());
                }
            })
        });

        let os = shared_os.lock().unwrap();
        assert!(
            os.channel_meta(aios_kernel::primitives::ChannelId(entry.result_channel_id))
                .is_none()
        );
        assert!(os.futex_event_id(entry.completion_futex_addr).is_none());
        assert!(os.get_process(entry.pid).is_none());
        assert!(os.get_process(entry.owner_pid).is_some());
        drop(os);
        forget_traecli_session(&task_id);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn traecli_session_promotion_synthesized_failure_with_session() {
        check_synthesized_terminal_collection(
            Some("dddddddd-1111-2222-3333-444444444444"),
            Some(SubagentBackend::TraeCli),
        );
    }

    #[test]
    fn traecli_session_promotion_synthesized_failure_without_session() {
        for backend in [
            Some(SubagentBackend::TraeCli),
            None,
            Some(SubagentBackend::Kernel),
        ] {
            check_synthesized_terminal_collection(None, backend);
        }
    }

    #[test]
    fn traecli_session_promotion_discard_removes_pending_and_terminal_entries() {
        let _env_guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let session = "eeeeeeee-1111-2222-3333-444444444444";
        let mut app = test_app();
        app.session_id = format!("discard-session-{}", uuid::Uuid::new_v4().simple());
        let retained_session = format!("retained-session-{}", uuid::Uuid::new_v4().simple());
        let shared_os = app.os.clone();
        let owner_pid = shared_os.lock().unwrap().begin_foreground(
            "parent".to_string(),
            "goal".to_string(),
            10,
            8,
            None,
        );
        let mut discarded = Vec::new();
        for (known_session, terminal) in [(false, false), (true, false), (true, true)] {
            let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
            let slot = track_traecli_session(&task_id);
            if known_session {
                publish_traecli_session(std::slice::from_ref(&slot), session);
            }
            if terminal {
                assert_eq!(
                    record_traecli_session(&task_id, None).as_deref(),
                    Some(session)
                );
            }
            let entry = session_test_entry(
                shared_os.lock().unwrap().as_mut(),
                owner_pid,
                &app.session_id,
                Some(SubagentBackend::TraeCli),
            );
            insert_task_entry_for_test(task_id.clone(), entry.clone());
            discarded.push((task_id, entry));
        }
        let retained_task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
        let _ = track_traecli_session(&retained_task_id);
        let retained_entry = session_test_entry(
            shared_os.lock().unwrap().as_mut(),
            owner_pid,
            &retained_session,
            Some(SubagentBackend::TraeCli),
        );
        insert_task_entry_for_test(retained_task_id.clone(), retained_entry.clone());

        let session_id = app.session_id.clone();
        let context = DriverContext::new(
            app,
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        DRIVER_CTX.sync_scope(context, || {
            discard_tasks_for_session(&session_id);
            for (task_id, entry) in &discarded {
                assert!(entry.cancel_stream.load(Ordering::Acquire));
                assert!(remove_task_entry(task_id).is_none());
                assert!(!lock_unpoisoned(&TRAECLI_SESSIONS).contains_key(task_id));
                assert!(resolve_continue_target(task_id).is_err());
                let os = shared_os.lock().unwrap();
                assert!(os.get_process(entry.pid).is_none());
                assert!(
                    os.channel_meta(aios_kernel::primitives::ChannelId(entry.result_channel_id))
                        .is_none()
                );
                assert!(os.futex_event_id(entry.completion_futex_addr).is_none());
            }
            assert!(matches!(
                lock_unpoisoned(&TRAECLI_SESSIONS).get(&retained_task_id),
                Some(TraeCliSessionState::Pending(_))
            ));
            assert!(!retained_entry.cancel_stream.load(Ordering::Acquire));
            assert!(
                shared_os
                    .lock()
                    .unwrap()
                    .get_process(retained_entry.pid)
                    .is_some()
            );
            discard_tasks_for_session(&retained_session);
            assert!(!lock_unpoisoned(&TRAECLI_SESSIONS).contains_key(&retained_task_id));
            assert!(remove_task_entry(&retained_task_id).is_none());
        });
    }

    fn test_spec() -> ExternalSubagentSpec {
        ExternalSubagentSpec {
            prompt: "do work".to_string(),
            cwd: PathBuf::from("/tmp"),
            workspace_allowed: true,
            agent_team_mode: false,
            parent_history: None,
            backend_sandbox: None,
            model: None,
            skills: None,
            agent_prompt: None,
            resume_session: None,
            side_note_files: Vec::new(),
            reasoning_effort: None,
            image_files: Vec::new(),
            session_history_file: None,
            phase_slot: None,
        }
    }

    #[test]
    fn read_only_sandbox_hint_follows_the_effective_sandbox() {
        let evidence = ["write output.txt: Permission denied"];
        // An explicit workspace-write suppresses the hint even without `inherit: cwd`.
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        spec.backend_sandbox = Some(BackendSandbox::WorkspaceWrite);
        assert_eq!(read_only_sandbox_hint(&spec, true, &evidence), None);
        // An explicit read-only triggers it even when `inherit` contains `cwd`.
        spec.workspace_allowed = true;
        spec.backend_sandbox = Some(BackendSandbox::ReadOnly);
        assert_eq!(
            read_only_sandbox_hint(&spec, true, &evidence),
            Some(TRAECLI_READ_ONLY_SANDBOX_HINT)
        );
        assert_eq!(
            read_only_sandbox_hint(&spec, true, &["Network is unreachable"]),
            Some(TRAECLI_POSSIBLE_READ_ONLY_SANDBOX_HINT)
        );
        // The advice recommends `inherit`, which points the task at the current
        // workspace and grants workspace-write. `backend_sandbox` is named only
        // with its limit: it changes the sandbox mode, never the working root,
        // so it is not presented as an equivalent way to reach the workspace.
        assert_eq!(
            TRAECLI_READ_ONLY_SANDBOX_HINT,
            "\n\nSandbox hint: This task ran read-only (no network; no writes outside temp). \
             Respawn with inherit: \"cwd,skills\" for workspace-write in the current workspace; \
             backend_sandbox changes only the sandbox mode, not the working root."
        );
        assert_eq!(
            TRAECLI_POSSIBLE_READ_ONLY_SANDBOX_HINT,
            "\n\nSandbox hint: If this failure is due to the read-only sandbox \
             (no network; no writes outside temp), respawn with inherit: \"cwd,skills\" for \
             workspace-write in the current workspace; backend_sandbox changes only the sandbox \
             mode, not the working root."
        );
        for hint in [
            TRAECLI_READ_ONLY_SANDBOX_HINT,
            TRAECLI_POSSIBLE_READ_ONLY_SANDBOX_HINT,
        ] {
            assert!(hint.contains("inherit: \"cwd,skills\""), "{hint}");
            assert!(hint.contains("current workspace"), "{hint}");
            assert!(
                hint.contains(
                    "backend_sandbox changes only the sandbox mode, not the working root"
                ),
                "{hint}"
            );
            let inherit = hint
                .find("inherit: \"cwd,skills\"")
                .expect("inherit advice comes first");
            let sandbox = hint.find("backend_sandbox").expect("sandbox caveat");
            assert!(inherit < sandbox, "{hint}");
            assert!(!hint.contains("or inherit:"), "{hint}");
            assert!(!hint.contains("or backend_sandbox"), "{hint}");
            assert!(
                !hint.contains("backend_sandbox: \"workspace-write\""),
                "{hint}"
            );
            assert!(!hint.contains("danger-full-access"), "{hint}");
        }
    }

    #[test]
    fn read_only_sandbox_hint_requires_failed_run_and_specific_evidence() {
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        for evidence in [
            "socket: Operation not permitted (os error 1)",
            "connect: EACCES",
            "Network is unreachable",
            "curl: (6) Could not resolve host: api.example.test",
            "DNS lookup failed",
            "error creating /workspace/output.txt: Permission denied",
            "write /workspace/output.txt: EACCES",
            "mkdir /workspace/cache: EPERM",
            "Read-only file system (os error 30)",
        ] {
            assert!(read_only_sandbox_hint(&spec, true, &[evidence]).is_some());
            assert!(read_only_sandbox_hint(&spec, false, &[evidence]).is_none());
            assert!(read_only_sandbox_hint(&test_spec(), true, &[evidence]).is_none());
        }
        for evidence in [
            "",
            "traecli exited with status 1 and no result event",
            "compiler failed: unknown type",
            "permission denied reading /private/config",
            "read /private/config: EACCES",
            "socket command has invalid arguments",
            "invalid network configuration",
            "network\npermission denied",
        ] {
            assert!(read_only_sandbox_hint(&spec, true, &[evidence]).is_none());
        }
        assert!(
            read_only_sandbox_hint(
                &spec,
                true,
                &["generic failure", "write output.txt: Permission denied"]
            )
            .is_some()
        );
        assert!(read_only_sandbox_hint(&spec, true, &["network", "permission denied"]).is_none());
        spec.resume_session = Some("recorded-session".to_string());
        assert!(
            read_only_sandbox_hint(&spec, true, &["write output.txt: Permission denied"]).is_none()
        );
        for evidence in [
            "Read-only file system (os error 30)",
            "socket: Operation not permitted (os error 1)",
            "error sending request: connection refused",
        ] {
            assert!(read_only_sandbox_hint(&spec, true, &[evidence]).is_none());
        }
    }

    #[test]
    fn read_only_sandbox_hint_ignores_permission_denied_paths() {
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        for evidence in [
            "permission denied reading /private/network.conf",
            "permission denied reading /private/socket.conf",
            "read /private/write: EACCES",
            "read /private/connect: EPERM",
            "cannot read socket: permission denied",
            "Error: EACCES: permission denied, read '/private/network.conf'",
        ] {
            assert_eq!(read_only_sandbox_hint(&spec, true, &[evidence]), None);
        }
    }

    #[test]
    fn read_only_sandbox_hint_makes_connectivity_advice_conditional() {
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        for evidence in [
            "error sending request: connection refused",
            "failed to connect to backend endpoint",
            "Network is unreachable",
            "curl: (6) Could not resolve host: api.example.test",
            "Could not resolve proxy: proxy.example.test",
            "Temporary failure in name resolution",
            "Name or service not known",
            "DNS lookup failed",
            "DNS resolution failed",
        ] {
            let hint = read_only_sandbox_hint(&spec, true, &[evidence]).unwrap();
            assert_eq!(hint, TRAECLI_POSSIBLE_READ_ONLY_SANDBOX_HINT);
            assert!(hint.contains("If this failure is due to the read-only sandbox"));
            assert!(!hint.contains("Respawn with inherit:"));
        }
    }

    #[test]
    fn read_only_sandbox_hint_keeps_imperative_operation_advice() {
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        for evidence in [
            "Read-only file system (os error 30)",
            "Read-only filesystem",
            "socket: Operation not permitted (os error 1)",
            "socket creation failed: EPERM",
            "socket(AF_INET, SOCK_STREAM, 0) = -1 EPERM (Operation not permitted)",
            "failed to create socket: EPERM",
            "traecli subagent failed: socket: Operation not permitted (os error 1)",
            "connect: EACCES",
            "error creating /workspace/output.txt: Permission denied",
            "write /workspace/output.txt: EACCES",
            "mkdir /workspace/cache: EPERM",
            "open '/workspace/output.txt': EACCES",
            "Error: EACCES: permission denied, open '/workspace/output.txt'",
            "rename /workspace/output.txt: EACCES",
            "unlink /workspace/output.txt: EPERM",
        ] {
            assert_eq!(
                read_only_sandbox_hint(&spec, true, &[evidence]),
                Some(TRAECLI_READ_ONLY_SANDBOX_HINT),
                "{evidence}"
            );
            for evidence in [
                ["error sending request: connection refused", evidence],
                [evidence, "error sending request: connection refused"],
            ] {
                assert_eq!(
                    read_only_sandbox_hint(&spec, true, &evidence),
                    Some(TRAECLI_READ_ONLY_SANDBOX_HINT)
                );
            }
        }
    }

    #[test]
    fn read_only_sandbox_hint_matches_parenthesized_failed_operations() {
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        for evidence in [
            "socket() failed: EPERM",
            "socket() creation failed: EPERM",
            "sendto(fd, buf, len, 0) failed: EACCES",
            "socket(...) = -1 EPERM",
            "openat(AT_FDCWD, \"/x\", O_WRONLY) = -1 EACCES",
        ] {
            assert_eq!(
                read_only_sandbox_hint(&spec, true, &[evidence]),
                Some(TRAECLI_READ_ONLY_SANDBOX_HINT),
                "{evidence}"
            );
        }
        assert_eq!(
            read_only_sandbox_hint(&spec, true, &["socket() failed: ECONNRESET"]),
            None
        );
    }

    #[test]
    fn traecli_retry_backoff_waits_one_then_two_seconds() {
        assert_eq!(traecli_retry_backoff(1), Duration::from_secs(1));
        assert_eq!(traecli_retry_backoff(2), Duration::from_secs(2));
    }

    #[test]
    fn traecli_permanent_errors_are_classified_narrowly() {
        for error in [
            "traecli did not emit a startup event within 45s",
            "traecli exited with status 1 and no result event",
            "traecli subagent failed: connection reset by peer",
            "traecli subagent failed: rate limit exceeded",
        ] {
            assert!(!is_permanent_traecli_error(error), "{error}");
        }
        for error in [
            "failed to spawn traecli: No such file or directory (os error 2)",
            "traecli subagent failed: unauthorized",
            "traecli subagent failed: authentication failed: token expired",
            "traecli exited with status 2: error: unexpected argument '--json'",
        ] {
            assert!(is_permanent_traecli_error(error), "{error}");
        }
    }

    #[cfg(unix)]
    fn retry_test_script(body: &str) -> PathBuf {
        terminal_test_script(&format!(
            r#"attempt=1
if [ -f "${{0%.sh}}.count" ]; then
    read -r previous < "${{0%.sh}}.count"
    attempt=$((previous + 1))
fi
printf '%s\n' "$attempt" > "${{0%.sh}}.count"
printf 'attempt\n' >> "${{0%.sh}}.args"
printf '%s\n' "$@" >> "${{0%.sh}}.args"
/bin/cat > "${{0%.sh}}.prompt$attempt"
{body}"#
        ))
    }

    #[cfg(unix)]
    fn remove_retry_test_script(script: &Path) {
        std::fs::remove_file(script).unwrap();
        for suffix in ["args", "count", "prompt1", "prompt2", "prompt3"] {
            let _ = std::fs::remove_file(script.with_extension(suffix));
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_team_requires_a_record_and_resumes_the_launched_sandbox() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        const THREAD: &str = "9432e1cb-02ec-42cf-8798-009388fbe1ff";
        let script = retry_test_script(&format!(
            r#"test "${{AI_AGENT_COMMAND-}}" = 1 || exit 2
printf '%s' "${{HOME-}}" > "${{0%.sh}}.home"
printf '%s\n' '{{"type":"thread.started","thread_id":"{THREAD}"}}'
if [ "$attempt" = 1 ]; then
    printf '%s\n' '{{"type":"error","message":"test transient failure"}}'
    exit 1
fi
printf '%s\n' '{{"type":"item.completed","item":{{"type":"agent_message","text":"ok"}}}}'"#
        ));
        let root = script.with_extension("session");
        std::fs::create_dir(&root).unwrap();
        let history = root.join("parent.sqlite");
        let mut spec = test_spec();
        spec.agent_team_mode = true;
        spec.parent_history = Some(history.clone());
        spec.resume_session = Some(THREAD.into());
        let binary = script.to_str().unwrap();

        for incompatible in [None, Some("retired-policy")] {
            if let Some(policy) = incompatible {
                crate::ai::history::write_traecli_task_sandbox(&history, THREAD, policy, true)
                    .unwrap();
            }
            let error = run_traecli_subagent_with(
                &spec,
                Arc::new(AtomicBool::new(false)),
                binary,
                Duration::from_secs(2),
            )
            .await
            .unwrap_err();
            assert!(error.contains("no compatible sandbox record"), "{error}");
            assert!(!script.with_extension("count").exists());
        }

        spec.resume_session = None;
        spec.backend_sandbox = Some(BackendSandbox::ReadOnly);
        run_traecli_subagent_with(
            &spec,
            Arc::new(AtomicBool::new(false)),
            binary,
            Duration::from_secs(2),
        )
        .await
        .unwrap();

        assert_eq!(
            crate::ai::history::read_traecli_task_sandbox(&history, THREAD, true)
                .unwrap()
                .as_deref(),
            Some("read-only")
        );
        let args = std::fs::read_to_string(script.with_extension("args")).unwrap();
        assert!(args.contains("\n-s\nread-only\n"), "{args}");
        assert!(args.contains("\nattempt\nexec\nresume\n"), "{args}");
        assert_eq!(args.matches("\n-s\n").count(), 1, "{args}");
        assert!(args.contains(&format!("\n--all\n{THREAD}\n")), "{args}");
        let parent_home = std::env::var_os("HOME").unwrap_or_default();
        assert!(
            std::fs::read(script.with_extension("home")).unwrap() == parent_home.as_encoded_bytes()
        );
        std::fs::remove_file(script.with_extension("home")).unwrap();
        std::fs::remove_dir_all(root).unwrap();
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_ordinary_resume_rejects_team_host_access_and_preserves_restricted_threads() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        const ID: &str = "9432E1CB-02EC-42CF-8798-009388FBE1FF";
        let script = retry_test_script(&format!(
            r#"printf '%s\n' '{{"type":"thread.started","thread_id":"{ID}"}}'
printf '%s\n' '{{"type":"item.completed","item":{{"type":"agent_message","text":"ok"}}}}'"#
        ));
        let root = script.with_extension("session");
        std::fs::create_dir(&root).unwrap();
        let history = root.join("parent.sqlite");
        let mut spec = test_spec();
        spec.parent_history = Some(history.clone());
        spec.resume_session = Some(ID.to_ascii_lowercase());
        let binary = script.to_str().unwrap();
        let run = |spec: ExternalSubagentSpec| async move {
            run_traecli_subagent_with(
                &spec,
                Arc::new(AtomicBool::new(false)),
                binary,
                Duration::from_secs(2),
            )
            .await
        };

        crate::ai::history::write_traecli_task_sandbox(&history, ID, TRAECLI_HOST_SANDBOX, true)
            .unwrap();
        let error = run(spec.clone()).await.unwrap_err();
        assert!(
            error.contains("started with host filesystem access"),
            "{error}"
        );
        assert!(
            !script.with_extension("count").exists(),
            "must reject before spawning"
        );

        let other_history = root.join("other.sqlite");
        spec.parent_history = Some(other_history.clone());
        spec.resume_session = None;
        spec.backend_sandbox = Some(BackendSandbox::ReadOnly);
        run(spec.clone()).await.unwrap();
        spec.resume_session = Some(ID.to_ascii_lowercase());
        spec.backend_sandbox = None;
        run(spec).await.unwrap();
        assert_eq!(
            crate::ai::history::read_traecli_task_sandbox(&other_history, ID, false)
                .unwrap()
                .as_deref(),
            Some("read-only")
        );
        let args = std::fs::read_to_string(script.with_extension("args")).unwrap();
        assert!(args.contains("\nattempt\nexec\nresume\n"), "{args}");
        assert!(args.contains("\n-c\nsandbox_mode=read-only\n"), "{args}");
        assert!(!args.contains("danger-full-access"), "{args}");
        std::fs::remove_dir_all(root).unwrap();
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_sandbox_record_write_failure_keeps_evidence_without_a_resume_hint() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = retry_test_script(
            r#"printf '%s\n' '{"type":"thread.started","thread_id":"9432e1cb-02ec-42cf-8798-009388fbe1ff"}'
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"partial evidence"}}'"#,
        );
        let mut spec = test_spec();
        spec.agent_team_mode = true;
        // The writer cannot create a database under an ordinary file.
        spec.parent_history = Some(script.join("parent.sqlite"));
        let session_slot = Arc::new(Mutex::new(None));
        let evidence_slot = Arc::new(Mutex::new(None));
        let error = run_traecli_subagent_with_session(
            &spec,
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            TRAECLI_IDLE_TIMEOUT,
            Some(session_slot.clone()),
            Some(evidence_slot.clone()),
            None,
        )
        .await
        .unwrap_err();
        assert!(
            error.contains("Could not save the TraeCLI thread sandbox record"),
            "{error}"
        );
        assert!(backend_session::captured_session(&session_slot).is_none());
        assert_eq!(
            lock_unpoisoned(&evidence_slot).as_ref().unwrap().result,
            "partial evidence"
        );
        assert_eq!(
            std::fs::read_to_string(script.with_extension("count")).unwrap(),
            "1\n"
        );
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_sandbox_record_contention_preserves_stdout_and_settles_before_retry() {
        use aios_kernel::flock::{FlockGuard, FlockMode, session_state_lock_path};

        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        const THREAD: &str = "9432e1cb-02ec-42cf-8798-009388fbe1ff";
        for terminal_error in [false, true] {
            let tail = if terminal_error {
                r#"printf '%s\n' '{"type":"turn.failed","error":{"message":"fixture transport failure"}}'
exit 1"#
            } else {
                r#"printf '%s\n' '{"type":"turn.completed"}'"#
            };
            let script = retry_test_script(&format!(
                r#"printf '%s\n' '{{"type":"thread.started","thread_id":"{THREAD}"}}'
printf '%s\n' '{{"type":"item.completed","item":{{"type":"agent_message","text":"complete evidence"}}}}'
{tail}"#
            ));
            let root = script.with_extension("session");
            std::fs::create_dir(&root).unwrap();
            let history = root.join("parent.sqlite");
            let lock = FlockGuard::acquire(
                &session_state_lock_path(&history),
                FlockMode::Exclusive,
            )
            .unwrap();
            let mut spec = test_spec();
            spec.agent_team_mode = true;
            spec.parent_history = Some(history.clone());
            let session_slot = Arc::new(Mutex::new(None));
            let evidence_slot = Arc::new(Mutex::new(None));
            let run = run_traecli_subagent_with_session(
                &spec,
                Arc::new(AtomicBool::new(false)),
                script.to_str().unwrap(),
                Duration::from_secs(2),
                TRAECLI_IDLE_TIMEOUT,
                Some(session_slot.clone()),
                Some(evidence_slot.clone()),
                None,
            );
            let result = if terminal_error {
                // Keep the lock past the writer's deadline, including settlement.
                let result = tokio::time::timeout(Duration::from_secs(8), run).await.unwrap();
                drop(lock);
                result
            } else {
                let release = async {
                    tokio::time::sleep(EXEC_STDOUT_DRAIN_GRACE + Duration::from_millis(50)).await;
                    tokio::time::timeout(Duration::from_secs(2), async {
                        while lock_unpoisoned(&evidence_slot).is_none() {
                            tokio::time::sleep(Duration::from_millis(10)).await;
                        }
                    })
                    .await
                    .expect("the result is read while the sandbox writer is still blocked");
                    assert!(backend_session::captured_session(&session_slot).is_none());
                    drop(lock);
                };
                tokio::join!(run, release).0
            };
            let saved =
                crate::ai::history::read_traecli_task_sandbox(&history, THREAD, true).unwrap();
            if terminal_error {
                let error = result.unwrap_err();
                assert!(error.contains("Could not save the TraeCLI thread sandbox record"), "{error}");
                assert!(error.contains("timed out acquiring history state lock"), "{error}");
                assert!(error.contains("fixture transport failure"), "{error}");
                assert!(saved.is_none());
                assert!(backend_session::captured_session(&session_slot).is_none());
                spec.agent_team_mode = false;
                spec.resume_session = Some(THREAD.to_owned());
                assert_eq!(attempt_sandbox(&spec).unwrap(), ordinary_sandbox(&spec));
            } else {
                assert_eq!(result.unwrap().result, "complete evidence");
                assert_eq!(saved.as_deref(), Some(TRAECLI_HOST_SANDBOX));
                assert_eq!(
                    backend_session::captured_session(&session_slot).as_deref(),
                    Some(THREAD)
                );
            }
            assert_eq!(
                lock_unpoisoned(&evidence_slot).as_ref().unwrap().result,
                "complete evidence"
            );
            assert_eq!(
                std::fs::read_to_string(script.with_extension("count")).unwrap(),
                "1\n"
            );
            std::fs::remove_dir_all(root).unwrap();
            remove_retry_test_script(&script);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_retry_resumes_latest_session_and_stops_after_three_attempts() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = retry_test_script(
            r#"/bin/echo "{\"type\":\"thread.started\",\"thread_id\":\"session-$attempt\"}"
/bin/echo '{"type":"error","message":"boom"}'
exit 1"#,
        );
        let mut spec = test_spec();
        spec.skills = Some("original skill overlay".to_string());
        let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
        let error = crate::ai::driver::runtime_ctx::SUBAGENT_TASK_ID
            .scope(
                task_id.clone(),
                run_traecli_subagent_with(
                    &spec,
                    Arc::new(AtomicBool::new(false)),
                    script.to_str().unwrap(),
                    Duration::from_secs(2),
                ),
            )
            .await
            .unwrap_err();
        assert_eq!(
            error,
            "traecli subagent failed after 3 attempts: traecli subagent failed: boom"
        );
        assert_eq!(
            std::fs::read_to_string(script.with_extension("count")).unwrap(),
            "3\n"
        );
        let args = std::fs::read_to_string(script.with_extension("args")).unwrap();
        let attempts = args
            .split("attempt\n")
            .skip(1)
            .map(|args| args.lines().map(str::to_string).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(attempts.len(), 3, "{args}");
        assert_eq!(attempts[0], build_traecli_args(&spec));
        for attempt in 1..3 {
            let mut resume_spec = spec.clone();
            resume_spec.resume_session = Some(format!("session-{attempt}"));
            assert_eq!(attempts[attempt], build_traecli_args(&resume_spec));
            assert_eq!(
                std::fs::read_to_string(script.with_extension(format!("prompt{}", attempt + 1)))
                    .unwrap(),
                spec.prompt
            );
        }
        assert_eq!(
            std::fs::read_to_string(script.with_extension("prompt1")).unwrap(),
            full_prompt(&spec)
        );
        assert!(resolve_continue_target(&task_id).is_err());
        assert_eq!(
            record_traecli_session(&task_id, None).as_deref(),
            Some("session-3")
        );
        assert_eq!(resolve_continue_target(&task_id).unwrap(), "session-3");
        forget_traecli_session(&task_id);
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_auth_block_keeps_partial_output_and_stops_before_resume() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let terminal = r#"{"type":"turn.failed","message":"turn failed","error":{"code":"unauthorized","message":"sign-in token expired"}}"#;
        for code in [0, 19] {
            let script = retry_test_script(&format!(
                r#"/bin/cat <<'JSONL'
{{"type":"thread.started","thread_id":"captured-session"}}
{{"type":"item.completed","item":{{"id":"msg","type":"agent_message","text":"partial assistant output"}}}}
{{"type":"error","message":"request failed"}}
{terminal}
JSONL
exit {code}"#,
            ));
            let spec = test_spec();
            let session_slot = Arc::new(Mutex::new(None));
            let evidence_slot = Arc::new(Mutex::new(None));
            let error = run_traecli_subagent_with_session(
                &spec,
                Arc::new(AtomicBool::new(false)),
                script.to_str().unwrap(),
                Duration::from_secs(2),
                TRAECLI_IDLE_TIMEOUT,
                Some(session_slot.clone()),
                Some(evidence_slot.clone()),
                None,
            )
            .await
            .unwrap_err();

            assert!(
                error.starts_with(&format!(
                    "traecli authentication blocked (exit status: {code})"
                )),
                "{error}"
            );
            assert!(error.contains(terminal), "{error}");
            assert!(error.contains(&format!("binary={script:?}")), "{error}");
            assert!(error.contains(&format!("cwd={:?}", spec.cwd)), "{error}");
            for field in ["effective UID=", "credential root=", "exists=", "readable="] {
                assert!(error.contains(field), "{error}");
            }
            assert!(error.contains("Check TraeCLI sign-in"), "{error}");
            assert_eq!(
                lock_unpoisoned(&session_slot).as_deref(),
                Some("captured-session")
            );
            let evidence = lock_unpoisoned(&evidence_slot);
            assert_eq!(
                evidence.as_ref().unwrap().parent_payload(),
                "partial assistant output"
            );
            assert_eq!(
                std::fs::read_to_string(script.with_extension("count")).unwrap(),
                "1\n"
            );
            assert!(!script.with_extension("prompt2").exists());
            remove_retry_test_script(&script);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_retry_keeps_non_auth_turn_failure_retryable() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let terminal = r#"{"type":"turn.failed","message":"turn failed","error":{"code":"rate_limit_exceeded","message":"model overloaded","status":429,"request_id":403}}"#;
        let script = retry_test_script(&format!(
            r#"/bin/echo '{{"type":"thread.started","thread_id":"captured-session"}}'
/bin/echo '{terminal}'
exit 1"#,
        ));
        let error = run_traecli_subagent_with(
            &test_spec(),
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();

        assert!(
            error.starts_with("traecli subagent failed after 3 attempts:"),
            "{error}"
        );
        assert!(error.contains("exit status: 1"), "{error}");
        assert!(error.contains(terminal), "{error}");
        assert_eq!(
            std::fs::read_to_string(script.with_extension("count")).unwrap(),
            "3\n"
        );
        let args = std::fs::read_to_string(script.with_extension("args")).unwrap();
        assert_eq!(
            args.lines().filter(|arg| *arg == "resume").count(),
            2,
            "{args}"
        );
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_missing_final_output_does_not_replay_tools() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        for (terminal_event, expected_error) in [
            (
                r#"{"type":"item.completed","item":{"id":"tool","type":"tool_call"}}"#,
                "traecli produced no result event",
            ),
            (
                r#"{"type":"turn.completed"}"#,
                "traecli produced an empty result",
            ),
        ] {
            let script = retry_test_script(&format!(
                "/bin/echo '{{\"type\":\"thread.started\",\"thread_id\":\"mutated-session\"}}'\n/bin/echo '{terminal_event}'"
            ));
            let error = run_traecli_subagent_with(
                &test_spec(),
                Arc::new(AtomicBool::new(false)),
                script.to_str().unwrap(),
                Duration::from_secs(2),
            )
            .await
            .unwrap_err();
            assert_eq!(error, expected_error);
            assert_eq!(
                std::fs::read_to_string(script.with_extension("count")).unwrap(),
                "1\n",
                "a completed tool may have already mutated state"
            );
            remove_retry_test_script(&script);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_retry_starts_fresh_without_session_and_returns_success() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = retry_test_script(
            r#"if [ "$attempt" = 1 ]; then
    /bin/echo '{"type":"error","message":"boom"}'
    exit 1
fi
/bin/echo '{"type":"thread.started","thread_id":"successful-session"}'
/bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}'"#,
        );
        let mut spec = test_spec();
        spec.skills = Some("original skill overlay".to_string());
        let outcome = run_traecli_subagent_with(
            &spec,
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert_eq!(outcome.result, "ok");
        assert_eq!(outcome.session_id.as_deref(), Some("successful-session"));
        assert_eq!(
            std::fs::read_to_string(script.with_extension("count")).unwrap(),
            "2\n"
        );
        let args = std::fs::read_to_string(script.with_extension("args")).unwrap();
        for args in args.split("attempt\n").skip(1) {
            assert_eq!(args.lines().collect::<Vec<_>>(), build_traecli_args(&spec));
        }
        for suffix in ["prompt1", "prompt2"] {
            assert_eq!(
                std::fs::read_to_string(script.with_extension(suffix)).unwrap(),
                full_prompt(&spec)
            );
        }
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_retry_keeps_explicit_resume_without_captured_session() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = retry_test_script(
            r#"/bin/echo '{"type":"error","message":"boom"}'
exit 1"#,
        );
        let mut spec = test_spec();
        spec.resume_session = Some("original-session".to_string());
        spec.skills = Some("original skill overlay".to_string());
        let error = run_traecli_subagent_with(
            &spec,
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert_eq!(
            error,
            "traecli subagent failed after 3 attempts: traecli subagent failed: boom"
        );
        let args = std::fs::read_to_string(script.with_extension("args")).unwrap();
        let attempts = args.split("attempt\n").skip(1).collect::<Vec<_>>();
        assert_eq!(attempts.len(), 3, "{args}");
        for args in attempts {
            assert_eq!(args.lines().collect::<Vec<_>>(), build_traecli_args(&spec));
        }
        for suffix in ["prompt1", "prompt2", "prompt3"] {
            assert_eq!(
                std::fs::read_to_string(script.with_extension(suffix)).unwrap(),
                spec.prompt
            );
        }
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_retry_startup_failure_reuses_task_session() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        for original_resume in [None, Some("original-session".to_string())] {
            let script = retry_test_script(
                r#"if [ "$attempt" = 1 ]; then
    /bin/echo '{"type":"thread.started","thread_id":"captured-session"}'
fi
/bin/echo '{"type":"error","message":"boom"}'
exit 1"#,
            );
            let mut spec = test_spec();
            spec.resume_session = original_resume;
            spec.skills = Some("original skill overlay".to_string());
            let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
            let error = crate::ai::driver::runtime_ctx::SUBAGENT_TASK_ID
                .scope(
                    task_id.clone(),
                    run_traecli_subagent_with(
                        &spec,
                        Arc::new(AtomicBool::new(false)),
                        script.to_str().unwrap(),
                        Duration::from_secs(2),
                    ),
                )
                .await
                .unwrap_err();
            assert_eq!(
                error,
                "traecli subagent failed after 3 attempts: traecli subagent failed: boom"
            );
            let args = std::fs::read_to_string(script.with_extension("args")).unwrap();
            let attempts = args
                .split("attempt\n")
                .skip(1)
                .map(|args| args.lines().collect::<Vec<_>>())
                .collect::<Vec<_>>();
            assert_eq!(attempts.len(), 3, "{args}");
            assert_eq!(attempts[0], build_traecli_args(&spec));
            let mut resume_spec = spec.clone();
            resume_spec.resume_session = Some("captured-session".to_string());
            // The second attempt fails before emitting a session, so the third
            // must reuse the task-level session captured by the first attempt
            // instead of falling back to the caller's original session.
            assert_eq!(attempts[1], build_traecli_args(&resume_spec));
            assert_eq!(attempts[2], build_traecli_args(&resume_spec));
            for (attempt, attempt_spec) in [(1, &spec), (2, &resume_spec), (3, &resume_spec)] {
                assert_eq!(
                    std::fs::read_to_string(script.with_extension(format!("prompt{attempt}")))
                        .unwrap(),
                    prompt_payload(attempt_spec)
                );
            }
            assert_eq!(
                record_traecli_session(&task_id, None).as_deref(),
                Some("captured-session")
            );
            forget_traecli_session(&task_id);
            remove_retry_test_script(&script);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_retry_cancellation_interrupts_backoff() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = retry_test_script(
            r#"/bin/echo '{"type":"error","message":"boom"}'
exit 1"#,
        );
        let mut spec = test_spec();
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        spec.phase_slot = Some(slot.clone());
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_wait = async {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let progress = crate::ai::driver::runtime_ctx::subagent_progress_snapshot(&slot)
                    .unwrap_or_default();
                if progress.contains("retrying traecli (attempt 2/3, fresh start)") {
                    assert!(progress.contains("waiting 1s"), "{progress}");
                    cancel.store(true, Ordering::Release);
                    return Instant::now();
                }
                assert!(
                    Instant::now() < deadline,
                    "retry progress missing: {progress}"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let (result, cancelled_at) = tokio::join!(
            run_traecli_subagent_with(
                &spec,
                cancel.clone(),
                script.to_str().unwrap(),
                Duration::from_secs(2),
            ),
            cancel_wait
        );
        assert_eq!(result.unwrap_err(), "traecli subagent cancelled");
        assert!(cancelled_at.elapsed() < Duration::from_secs(1));
        assert_eq!(
            std::fs::read_to_string(script.with_extension("count")).unwrap(),
            "1\n"
        );
        remove_retry_test_script(&script);
    }

    #[tokio::test]
    async fn traecli_retry_rejects_empty_prompt_and_pre_cancel_without_spawning() {
        let mut spec = test_spec();
        spec.prompt.clear();
        assert_eq!(
            run_traecli_subagent_with(
                &spec,
                Arc::new(AtomicBool::new(false)),
                "/nonexistent-traecli-test-binary",
                Duration::from_secs(2),
            )
            .await
            .unwrap_err(),
            "traecli subagent prompt is empty"
        );
        assert_eq!(
            run_traecli_subagent_with(
                &test_spec(),
                Arc::new(AtomicBool::new(true)),
                "/nonexistent-traecli-test-binary",
                Duration::from_secs(2),
            )
            .await
            .unwrap_err(),
            "traecli subagent cancelled"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_permanent_error_is_attempted_once() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = retry_test_script(
            r#"/bin/echo '{"type":"error","message":"authentication failed: invalid api key"}'
exit 1"#,
        );
        let error = run_traecli_subagent_with(
            &test_spec(),
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert!(
            error.starts_with("traecli authentication blocked (exit status: 1)")
                && error.contains("authentication failed: invalid api key"),
            "{error}"
        );
        assert_eq!(
            std::fs::read_to_string(script.with_extension("count")).unwrap(),
            "1\n"
        );
        assert!(!script.with_extension("prompt2").exists());
        remove_retry_test_script(&script);

        let error = run_traecli_subagent_with(
            &test_spec(),
            Arc::new(AtomicBool::new(false)),
            "/nonexistent-traecli-test-binary",
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
        assert!(error.starts_with("failed to spawn traecli:"), "{error}");
        assert!(!error.contains("after 3 attempts"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn traecli_runner_respects_exit_status_and_preserves_evidence() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        for (exit_code, stderr) in [(0, ""), (1, "Error: backend stream disconnected"), (2, "")] {
            let script = terminal_test_script(&format!(
                r#"/bin/cat > /dev/null
/bin/echo '{{"type":"thread.started","thread_id":"t1"}}'
/bin/echo '{{"type":"item.completed","item":{{"type":"agent_message","text":"last agent message"}}}}'
/bin/echo '{{"type":"turn.completed","usage":{{"input_tokens":100,"output_tokens":20}}}}'
/bin/echo '{{"type":"error","message":"stream disconnected"}}'
/bin/echo '{stderr}' >&2
exit {exit_code}"#,
            ));
            let evidence_slot = Arc::new(Mutex::new(None));
            let result = run_traecli_blocking_with_evidence(
                &test_spec(),
                Arc::new(AtomicBool::new(false)),
                script.to_str().unwrap(),
                Duration::from_secs(2),
                Vec::new(),
                Some(evidence_slot.clone()),
            );
            std::fs::remove_file(script).unwrap();

            let evidence = lock_unpoisoned(&evidence_slot)
                .clone()
                .expect("parsed outcome must be retained even on failure");
            assert_eq!(evidence.result, "last agent message");
            assert!(!evidence.is_error);
            assert_eq!(evidence.session_id.as_deref(), Some("t1"));
            assert_eq!(evidence.num_turns, Some(1));
            assert_eq!(evidence.input_tokens, Some(100));
            assert_eq!(evidence.output_tokens, Some(20));

            if exit_code == 0 {
                let outcome = result.expect("exit zero must keep its parsed outcome");
                assert_eq!(outcome.result, evidence.result);
                assert!(!outcome.is_error);
            } else {
                let error =
                    result.expect_err("nonzero CLI exits must fail even after an agent message");
                assert!(error.starts_with("traecli exited with status"), "{error}");
                let detail = if stderr.is_empty() {
                    evidence.result.as_str()
                } else {
                    stderr
                };
                assert!(error.contains(detail), "{error}");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn traecli_terminal_errors_keep_streamed_session() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let session = "aaaaaaaa-1111-2222-3333-444444444444";
        for (body, expected_error) in [
            (
                "/bin/echo '{\"type\":\"error\",\"message\":\"boom\"}'",
                "traecli subagent failed: boom",
            ),
            (
                "/bin/echo '{\"type\":\"turn.completed\"}'",
                "traecli produced an empty result",
            ),
            ("exit 1", "traecli exited with status"),
        ] {
            let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
            let slot = track_traecli_session(&task_id);
            let script = terminal_test_script(&format!(
                "/bin/echo '{{\"type\":\"thread.started\",\"thread_id\":\"{session}\"}}'\n{body}"
            ));
            let err = run_traecli_blocking_with(
                &test_spec(),
                Arc::new(AtomicBool::new(false)),
                script.to_str().unwrap(),
                Duration::from_secs(2),
                vec![slot],
            )
            .unwrap_err();

            assert!(err.contains(expected_error), "{err}");
            assert!(resolve_continue_target(&task_id).is_err());
            assert_eq!(
                record_traecli_session(&task_id, None).as_deref(),
                Some(session)
            );
            assert_eq!(resolve_continue_target(&task_id).unwrap(), session);
            std::fs::remove_file(script).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn traecli_terminal_cancel_keeps_streamed_session() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let session = "bbbbbbbb-1111-2222-3333-444444444444";
        let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
        let slot = track_traecli_session(&task_id);
        let script = terminal_test_script(&format!(
            "/bin/echo '{{\"type\":\"thread.started\",\"thread_id\":\"{session}\"}}'\nexec sleep 30"
        ));
        let binary = script.to_str().unwrap().to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let worker_slot = slot.clone();
        let worker = std::thread::spawn(move || {
            run_traecli_blocking_with(
                &test_spec(),
                worker_cancel,
                &binary,
                Duration::from_secs(2),
                vec![worker_slot],
            )
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        while lock_unpoisoned(&slot).is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(resolve_continue_target(&task_id).is_err());
        cancel.store(true, Ordering::Release);
        // Terminal publication can happen before the blocking worker returns,
        // because aborting its async wrapper does not stop spawn_blocking.
        let recorded = record_traecli_session(&task_id, None);
        let err = worker.join().unwrap().unwrap_err();
        std::fs::remove_file(script).unwrap();

        assert_eq!(err, "traecli subagent cancelled");
        assert_eq!(recorded.as_deref(), Some(session));
        assert_eq!(resolve_continue_target(&task_id).unwrap(), session);
    }

    #[test]
    fn streamed_checkpoint_reaches_parent_snapshot_once_per_revision() {
        use crate::ai::driver::runtime_ctx::{
            subagent_progress_state_snapshot, take_subagent_parent_progress_snapshot,
        };
        let mut spec = test_spec();
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        spec.phase_slot = Some(slot.clone());
        assert!(prompt_payload(&spec).contains("<context_checkpoint>"));
        let mut stdout = String::new();
        let mut active_items = TraeCliActiveItems::default();
        let body = format!(
            "Confirmed the external publication path.\n{}",
            "detail\n".repeat(200)
        );
        let checkpoint_text = format!(
            "<context_checkpoint>\nsummary: External finding\n{body}\n</context_checkpoint>"
        );
        let event = serde_json::json!({
            "type": "item.completed",
            "item": {"type": "agent_message", "text": checkpoint_text}
        })
        .to_string();
        // No in-process child messaging runtime or task-local phase is installed.
        record_traecli_event(&spec, &event, &mut stdout, &mut active_items);
        let snapshot = subagent_progress_state_snapshot(&slot).unwrap();
        assert_eq!(snapshot.checkpoint_revision, 1);
        assert_eq!(
            snapshot.checkpoint_summary.as_deref(),
            Some("External finding")
        );
        assert!(!snapshot.checkpoint_due);
        let excerpt = snapshot.checkpoint_excerpt.as_deref().unwrap();
        assert!(excerpt.starts_with("Confirmed the external publication path."));
        assert!(excerpt.chars().count() <= 800);
        assert!(excerpt.lines().count() <= 8);
        assert!(excerpt.ends_with("… [truncated]"));
        let parent = take_subagent_parent_progress_snapshot(&slot, true).unwrap();
        assert_eq!(parent.checkpoint_excerpt.as_deref(), Some(excerpt));
        let rendered = parent.display();
        assert_eq!(
            rendered
                .matches("Confirmed the external publication path.")
                .count(),
            1
        );
        let rendered_excerpt = rendered.split_once("unverified):\n").unwrap().1;
        assert_eq!(
            rendered_excerpt
                .lines()
                .map(|line| line.strip_prefix("    ").unwrap())
                .collect::<Vec<_>>()
                .join("\n"),
            excerpt
        );
        assert!(
            parent
                .timeline
                .iter()
                .all(|event| !event.summary.contains(excerpt))
        );
        assert!(
            take_subagent_parent_progress_snapshot(&slot, true)
                .unwrap()
                .checkpoint_excerpt
                .is_none()
        );

        for (kind, item_type, text) in [
            ("item.started", "agent_message", checkpoint_text.as_str()),
            ("item.completed", "reasoning", checkpoint_text.as_str()),
            ("item.completed", "agent_message", "ordinary commentary"),
            (
                "item.completed",
                "agent_message",
                "<context_checkpoint>\nsummary: incomplete",
            ),
        ] {
            record_traecli_event(
                &spec,
                &serde_json::json!({
                    "type": kind, "item": {"type": item_type, "text": text}
                })
                .to_string(),
                &mut stdout,
                &mut active_items,
            );
        }
        assert_eq!(
            subagent_progress_state_snapshot(&slot)
                .unwrap()
                .checkpoint_revision,
            1
        );
        for body in ["superseded checkpoint", "latest checkpoint"] {
            record_traecli_event(&spec, &serde_json::json!({
                "type": "item.completed", "item": {"type": "agent_message", "text": format!(
                    "<context_checkpoint>\nsummary: Updated finding\n{body}\n</context_checkpoint>"
                )}
            }).to_string(), &mut stdout, &mut active_items);
        }
        let latest = take_subagent_parent_progress_snapshot(&slot, true).unwrap();
        assert_eq!(latest.checkpoint_revision, 3);
        assert_eq!(
            latest.checkpoint_excerpt.as_deref(),
            Some("latest checkpoint")
        );
        record_traecli_event(&spec, &event, &mut stdout, &mut active_items);
        assert!(
            take_subagent_parent_progress_snapshot(&slot, false)
                .unwrap()
                .checkpoint_excerpt
                .is_none()
        );
    }

    #[test]
    fn streamed_agent_messages_are_retained_for_terminal_evidence() {
        let mut spec = test_spec();
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        spec.phase_slot = Some(slot.clone());
        let mut stdout = String::new();
        let mut active_items = TraeCliActiveItems::default();
        for text in [
            "first completed finding".to_string(),
            "<context_checkpoint>\nsummary: Saved finding\ncheckpoint body\n</context_checkpoint>"
                .to_string(),
            "second completed finding".to_string(),
        ] {
            record_traecli_event(
                &spec,
                &serde_json::json!({
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": text}
                })
                .to_string(),
                &mut stdout,
                &mut active_items,
            );
        }

        let payload = crate::ai::driver::runtime_ctx::subagent_partial_evidence_payload(&slot)
            .expect("completed messages must survive for terminal publication");
        let (messages, checkpoint) = payload.split_once("Saved checkpoint excerpt").unwrap();
        assert!(messages.contains("[Subagent message 1/2]\nfirst completed finding"));
        assert!(messages.contains("[Subagent message 2/2]\nsecond completed finding"));
        assert!(!messages.contains("checkpoint body"));
        assert!(checkpoint.contains("checkpoint body"));
        assert_eq!(
            crate::ai::driver::runtime_ctx::subagent_progress_state_snapshot(&slot)
                .unwrap()
                .checkpoint_revision,
            1
        );
    }

    #[test]
    fn parse_exec_json_keeps_final_answer_separate_from_checkpoints() {
        let output = r#"{"type":"item.completed","item":{"type":"agent_message","text":"final answer"}}
{"type":"item.completed","item":{"type":"agent_message","text":"<context_checkpoint>\nsummary: Finding\ncheckpoint body\n</context_checkpoint>"}}"#;
        let outcome = parse_stream_json_output(output).unwrap();
        assert_eq!(outcome.result, "final answer");
        // A checkpoint-only message carries no assistant text, so it must not
        // turn a single report into a labeled multi-message payload.
        assert_eq!(outcome.messages, ["final answer"]);
        assert_eq!(outcome.parent_payload(), "final answer");
        assert_eq!(
            traecli_message_text(
                "<context_checkpoint>\nsummary: Missing body\n</context_checkpoint>",
                |_, _| panic!("incomplete checkpoint")
            ),
            "<context_checkpoint>\nsummary: Missing body\n</context_checkpoint>"
        );
    }

    #[test]
    fn streamed_events_update_the_live_phase() {
        let mut spec = test_spec();
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        spec.phase_slot = Some(slot.clone());
        let mut stdout = String::new();
        let mut active_items = TraeCliActiveItems::default();

        record_traecli_event(
            &spec,
            r#"{"type":"turn.started"}"#,
            &mut stdout,
            &mut active_items,
        );
        assert!(
            crate::ai::driver::runtime_ctx::subagent_progress_snapshot(&slot)
                .unwrap_or_default()
                .contains("thinking")
        );

        record_traecli_event(
            &spec,
            r#"{"type":"item.started","item":{"type":"tool_call"}}"#,
            &mut stdout,
            &mut active_items,
        );
        assert!(
            crate::ai::driver::runtime_ctx::subagent_progress_snapshot(&slot)
                .unwrap_or_default()
                .contains("running tool")
        );
        record_traecli_event(
            &spec,
            r#"{"type":"item.started","item":{"type":"command_execution","command":"rg -n foo src"}}"#,
            &mut stdout,
            &mut active_items,
        );
        let progress =
            crate::ai::driver::runtime_ctx::subagent_progress_snapshot(&slot).unwrap_or_default();
        assert!(progress.contains("command: rg -n foo src"), "{progress}");
        assert!(progress.contains("running command"), "{progress}");
        assert!(progress.contains("updates "), "{progress}");
        assert!(stdout.contains("turn.started"));
        assert!(stdout.contains("item.started"));
    }

    #[test]
    fn streamed_command_completion_clears_the_running_phase() {
        let mut spec = test_spec();
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        spec.phase_slot = Some(slot.clone());
        let mut stdout = String::new();
        let mut active_items = TraeCliActiveItems::default();

        record_traecli_event(
            &spec,
            r#"{"type":"item.started","item":{"type":"command_execution","command":"rg -n foo src"}}"#,
            &mut stdout,
            &mut active_items,
        );
        assert_eq!(
            crate::ai::driver::runtime_ctx::subagent_progress_state_snapshot(&slot)
                .unwrap()
                .phase,
            "running command"
        );
        for exit_code in [0, 1] {
            let event = serde_json::json!({
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": "rg -n foo src",
                    "exit_code": exit_code,
                },
            });
            record_traecli_event(&spec, &event.to_string(), &mut stdout, &mut active_items);
            let snapshot =
                crate::ai::driver::runtime_ctx::subagent_progress_state_snapshot(&slot).unwrap();
            assert_eq!(snapshot.phase, "awaiting backend event");
            let progress = snapshot.display();
            assert!(
                progress.starts_with(&format!("completed: rg -n foo src · exit {exit_code}")),
                "{progress}"
            );
            assert!(!progress.contains("running command"), "{progress}");
        }
        record_traecli_event(
            &spec,
            r#"{"type":"turn.completed"}"#,
            &mut stdout,
            &mut active_items,
        );
        assert_eq!(
            crate::ai::driver::runtime_ctx::subagent_progress_state_snapshot(&slot)
                .unwrap()
                .phase,
            "finishing"
        );
    }

    #[test]
    fn streamed_mixed_item_ids_clear_completed_phases() {
        for start_identified in [false, true] {
            for id_location in ["item", "event"] {
                for terminal_kind in ["item.completed", "item.failed"] {
                    let mut spec = test_spec();
                    let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
                    spec.phase_slot = Some(slot.clone());
                    let mut stdout = String::new();
                    let mut active_items = TraeCliActiveItems::default();
                    for (kind, identified, expected) in [
                        ("item.started", start_identified, "running command"),
                        (terminal_kind, !start_identified, "awaiting backend event"),
                    ] {
                        let mut event = serde_json::json!({
                            "type": kind,
                            "item": {"type": "command_execution", "command": "sleep 1"}
                        });
                        if identified {
                            match id_location {
                                "item" => event["item"]["id"] = Value::from("command"),
                                _ => event["item_id"] = Value::from("command"),
                            }
                        }
                        record_traecli_event(
                            &spec,
                            &event.to_string(),
                            &mut stdout,
                            &mut active_items,
                        );
                        assert_eq!(
                            crate::ai::driver::runtime_ctx::subagent_progress_state_snapshot(&slot)
                                .unwrap()
                                .phase,
                            expected,
                            "start_identified={start_identified}, {id_location}, {kind}"
                        );
                    }
                    assert!(active_items.phase().is_none());
                }
            }
        }
    }

    #[test]
    fn streamed_overlapping_commands_keep_the_running_phase_until_all_finish() {
        for id_location in ["item", "event", "none"] {
            for terminal_kind in ["item.completed", "item.failed"] {
                let mut spec = test_spec();
                let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
                spec.phase_slot = Some(slot.clone());
                let mut stdout = String::new();
                let mut active_items = TraeCliActiveItems::default();

                for (kind, id, command, expected_phase) in [
                    ("item.started", "A", "sleep 1", "running command"),
                    ("item.started", "B", "sleep 2", "running command"),
                    (terminal_kind, "A", "sleep 1", "running command"),
                    (terminal_kind, "B", "sleep 2", "awaiting backend event"),
                ] {
                    let mut event = serde_json::json!({
                        "type": kind,
                        "item": {
                            "type": "command_execution",
                            "command": command,
                        },
                    });
                    match id_location {
                        "item" => event["item"]["id"] = Value::String(id.to_string()),
                        "event" => event["item_id"] = Value::String(id.to_string()),
                        _ => {}
                    }
                    let event = event.to_string();
                    record_traecli_event(&spec, &event, &mut stdout, &mut active_items);
                    assert_eq!(
                        crate::ai::driver::runtime_ctx::subagent_progress_state_snapshot(&slot)
                            .unwrap()
                            .phase,
                        expected_phase,
                        "{id_location}: {event}"
                    );
                    if id_location != "none" && id == "A" {
                        // Repeated events with an id must not double-count a
                        // start or clear another command on duplicate completion.
                        record_traecli_event(&spec, &event, &mut stdout, &mut active_items);
                        assert_eq!(
                            crate::ai::driver::runtime_ctx::subagent_progress_state_snapshot(&slot)
                                .unwrap()
                                .phase,
                            expected_phase,
                            "duplicate {id_location}: {event}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn streamed_generic_events_keep_activity_distinct_from_phase() {
        let mut spec = test_spec();
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        spec.phase_slot = Some(slot.clone());
        let mut stdout = String::new();
        let mut active_items = TraeCliActiveItems::default();

        for (event, expected) in [
            (r#"{"type":"turn.started"}"#, "turn started"),
            (r#"{"type":"item.started"}"#, "item started"),
            (
                r#"{"type":"item.started","item":{"type":"future_item"}}"#,
                "item: future_item",
            ),
            (r#"{"type":"future.event"}"#, "event: future.event"),
            (r#"{"type":"error"}"#, "error event"),
        ] {
            record_traecli_event(&spec, event, &mut stdout, &mut active_items);
            let progress = crate::ai::driver::runtime_ctx::subagent_progress_snapshot(&slot)
                .unwrap_or_default();
            assert!(
                progress.starts_with(expected),
                "event {event} produced progress {progress:?}"
            );
            let last_activity = progress
                .find(" · last activity ")
                .unwrap_or_else(|| panic!("event {event} produced {progress:?}"));
            let elapsed = progress
                .find(" · elapsed ")
                .unwrap_or_else(|| panic!("event {event} produced {progress:?}"));
            assert!(
                last_activity < elapsed,
                "event {event} produced legacy ordering {progress:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn startup_watchdog_fails_a_silent_backend_quickly() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "traecli-startup-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("silent.sh");
        std::fs::write(&script, "#!/bin/sh\nexec sleep 30\n").unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();

        let started = Instant::now();
        let err = run_traecli_blocking_with(
            &test_spec(),
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_millis(150),
            Vec::new(),
        )
        .unwrap_err();
        assert!(err.contains("did not emit a startup event"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "startup watchdog took {:?}",
            started.elapsed()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn startup_watchdog_stops_after_the_first_event() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "traecli-started-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("started.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
/bin/echo '{"type":"thread.started","thread_id":"t1"}'
sleep 2.5
/bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}'
"#,
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();

        let started = Instant::now();
        let outcome = run_traecli_blocking_with(
            &test_spec(),
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(outcome.result, "ok");
        assert!(
            started.elapsed() >= Duration::from_millis(2_300),
            "the watchdog killed a backend that had already started"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn idle_watchdog_fails_a_silent_stream_after_startup() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        use std::os::unix::fs::PermissionsExt;

        let dir =
            std::env::temp_dir().join(format!("traecli-idle-{}-{}", std::process::id(), line!()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("stalled.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
/bin/echo '{"type":"thread.started","thread_id":"t1"}'
/bin/echo '{"type":"item.completed","item":{"id":"r1","type":"reasoning"}}'
exec sleep 30
"#,
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();

        let started = Instant::now();
        let err = run_traecli_blocking_with_timeouts(
            &test_spec(),
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            Duration::from_millis(200),
            Vec::new(),
            None,
        )
        .unwrap_err();
        assert!(err.starts_with(TRAECLI_IDLE_TIMEOUT_ERROR), "{err}");
        assert!(err.contains("while awaiting a backend response"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "idle watchdog took {:?}",
            started.elapsed()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn idle_watchdog_drains_queued_agent_message_before_timeout() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "traecli-idle-evidence-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("queued-on-timeout.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
parent=$$
/bin/echo '{"type":"thread.started","thread_id":"t1"}'
/bin/echo '{"type":"item.completed","item":{"id":"r1","type":"reasoning"}}'
(
    # Emit only after the watchdog has killed and reaped the direct child. The
    # reader therefore queues this message during the timeout drain, not the
    # top-of-loop drain.
    while kill -0 "$parent" 2>/dev/null; do
        sleep 0.01
    done
    /bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"queued watchdog finding"}}'
) &
exec sleep 30
"#,
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();

        let mut spec = test_spec();
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        spec.phase_slot = Some(slot.clone());
        let err = run_traecli_blocking_with_timeouts(
            &spec,
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            Duration::from_millis(100),
            Vec::new(),
            None,
        )
        .unwrap_err();
        assert!(err.starts_with(TRAECLI_IDLE_TIMEOUT_ERROR), "{err}");
        let payload = crate::ai::driver::runtime_ctx::subagent_partial_evidence_payload(&slot)
            .expect("queued agent message must survive the idle timeout");
        assert!(payload.contains("queued watchdog finding"), "{payload}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn idle_watchdog_does_not_kill_an_active_command() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        use std::os::unix::fs::PermissionsExt;

        let dir =
            std::env::temp_dir().join(format!("traecli-active-{}-{}", std::process::id(), line!()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("active.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
/bin/echo '{"type":"thread.started","thread_id":"t1"}'
/bin/echo '{"type":"item.started","item":{"id":"c1","type":"command_execution","command":"sleep 1"}}'
sleep 1
/bin/echo '{"type":"item.completed","item":{"id":"c1","type":"command_execution","command":"sleep 1","exit_code":0}}'
/bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}'
"#,
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();

        let started = Instant::now();
        let outcome = run_traecli_blocking_with_timeouts(
            &test_spec(),
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            Duration::from_millis(200),
            Vec::new(),
            None,
        )
        .unwrap();
        assert_eq!(outcome.result, "ok");
        assert!(
            started.elapsed() >= Duration::from_millis(900),
            "the idle watchdog killed an active command"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn traecli_idle_timeout_is_not_replayed() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = retry_test_script(
            r#"/bin/echo '{"type":"thread.started","thread_id":"stalled-session"}'
/bin/echo '{"type":"item.completed","item":{"id":"r1","type":"reasoning"}}'
exec sleep 30"#,
        );
        let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
        let started = Instant::now();
        let error = crate::ai::driver::runtime_ctx::SUBAGENT_TASK_ID
            .scope(
                task_id.clone(),
                run_traecli_subagent_with_timeouts(
                    &test_spec(),
                    Arc::new(AtomicBool::new(false)),
                    script.to_str().unwrap(),
                    Duration::from_secs(2),
                    Duration::from_millis(200),
                ),
            )
            .await
            .unwrap_err();
        assert!(error.starts_with(TRAECLI_IDLE_TIMEOUT_ERROR), "{error}");
        assert!(!error.contains("after 3 attempts"), "{error}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "idle timeout retried instead of failing fast: {:?}",
            started.elapsed()
        );
        assert_eq!(
            std::fs::read_to_string(script.with_extension("count")).unwrap(),
            "1\n"
        );
        assert_eq!(
            record_traecli_session(&task_id, None).as_deref(),
            Some("stalled-session")
        );
        assert_eq!(
            resolve_continue_target(&task_id).unwrap(),
            "stalled-session"
        );
        forget_traecli_session(&task_id);
        remove_retry_test_script(&script);
    }

    #[cfg(unix)]
    #[test]
    fn inherited_stdio_does_not_hang_after_child_exit() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        use std::os::unix::fs::PermissionsExt;

        struct UsageObserver(mpsc::Sender<Option<u64>>);

        impl BackendUsageAccounting for UsageObserver {
            fn record_event(&mut self, line: &str) {
                if let Ok(event) = serde_json::from_str::<Value>(line)
                    && event["type"] == "turn.completed"
                {
                    let _ = self.0.send(event["usage"]["input_tokens"].as_u64());
                }
            }
        }

        impl Drop for UsageObserver {
            fn drop(&mut self) {
                let _ = self.0.send(None);
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "traecli-inherited-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("inherited.sh");
        std::fs::write(
            &script,
            r#"#!/bin/sh
/bin/echo '{"type":"thread.started","thread_id":"t1"}'
(sleep 2) &
/bin/echo '{"type":"turn.started","turn_id":"turn-1"}'
/bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}'
/bin/echo '{"type":"turn.completed","turn_id":"turn-1","usage":{"input_tokens":25}}'
"#,
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();

        let started = Instant::now();
        let (usage, reports) = mpsc::channel();
        let spec = test_spec();
        let outcome = run_traecli_blocking_attempt(
            &spec,
            traecli_model(&spec),
            effective_sandbox(&spec),
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(1),
            TRAECLI_IDLE_TIMEOUT,
            Vec::new(),
            None,
            Some(Box::new(UsageObserver(usage))),
        )
        .map_err(|failure| failure.message)
        .unwrap();
        assert_eq!(outcome.result, "ok");
        assert_eq!(
            reports.recv_timeout(Duration::from_millis(500)).unwrap(),
            Some(25)
        );
        assert_eq!(
            reports.recv_timeout(Duration::from_millis(500)).unwrap(),
            None
        );
        assert!(
            started.elapsed() < Duration::from_millis(1_500),
            "runner waited for a descendant holding inherited stdio"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_args_use_exec_json_and_workspace_sandbox() {
        let args = build_traecli_args(&test_spec());
        assert_eq!(&args[0..3], &["exec", "--json", "--skip-git-repo-check"]);
        assert!(!args.iter().any(|a| a == "--ephemeral"));
        assert!(args.contains(&"-C".to_string()));
        assert!(args.contains(&"/tmp".to_string()));
        assert!(args.contains(&"workspace-write".to_string()));
        assert!(!args.iter().any(|a| a == "-y" || a == "--yolo"));
        assert!(!args.iter().any(|a| a == "--permission-mode"));
        assert!(!args.iter().any(|a| a == "-p" || a == "--output-format"));
        assert!(!args.iter().any(|a| a == "do work"));
    }

    #[test]
    fn build_args_stay_read_only_without_workspace() {
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        let args = build_traecli_args(&spec);
        assert!(args.contains(&"read-only".to_string()));
        assert!(!args.contains(&"workspace-write".to_string()));
    }

    #[test]
    fn build_args_explicit_sandbox_overrides_workspace_derivation() {
        let sandbox_value = |args: &[String]| {
            let position = args.iter().position(|arg| arg == "-s").expect("-s flag");
            args[position + 1].clone()
        };
        // Explicit read-only wins over `inherit: cwd`.
        let mut spec = test_spec();
        spec.backend_sandbox = Some(BackendSandbox::ReadOnly);
        let args = build_traecli_args(&spec);
        assert_eq!(sandbox_value(&args), "read-only");
        assert!(!args.contains(&"workspace-write".to_string()));
        // Explicit workspace-write wins without `inherit: cwd` and is passed
        // as `-s workspace-write`, without `--yolo` or a permission mode.
        spec.workspace_allowed = false;
        spec.backend_sandbox = Some(BackendSandbox::WorkspaceWrite);
        let args = build_traecli_args(&spec);
        assert_eq!(sandbox_value(&args), "workspace-write");
        assert!(!args.contains(&"read-only".to_string()));
        assert!(!args.iter().any(|arg| arg == "-y" || arg == "--yolo"));
        assert!(!args.iter().any(|arg| arg == "--permission-mode"));
        assert_eq!(&args[0..3], &["exec", "--json", "--skip-git-repo-check"]);
    }

    #[test]
    fn build_args_agent_team_defaults_to_host_sandbox_and_honors_restrictions() {
        let mut spec = test_spec();
        spec.agent_team_mode = true;
        for (restriction, expected) in [
            (None, "danger-full-access"),
            (Some(BackendSandbox::ReadOnly), "read-only"),
            (Some(BackendSandbox::WorkspaceWrite), "workspace-write"),
        ] {
            spec.backend_sandbox = restriction;
            for workspace_allowed in [true, false] {
                spec.workspace_allowed = workspace_allowed;
                let args = build_traecli_args(&spec);
                assert!(
                    args.windows(2).any(|args| args == ["-s", expected]),
                    "{args:?}"
                );
                assert!(
                    args.windows(2).any(|args| args == ["-C", "/tmp"]),
                    "{args:?}"
                );
                assert!(!args.iter().any(|arg| matches!(
                    arg.as_str(),
                    "-y" | "--yolo"
                        | "--dangerously-bypass-approvals-and-sandbox"
                        | "--permission-mode"
                )));
            }
        }
    }

    #[test]
    fn build_args_forward_native_roots_for_a_workspace_write_launch() {
        let mut spec = test_spec();
        spec.agent_team_mode = true;
        spec.cwd = normalize_cwd(&std::env::temp_dir().join("working"));
        let outside = spec.cwd.with_file_name("additional root");
        let roots = [
            spec.cwd.join("implicit"),
            outside.clone(),
            PathBuf::from("relative"),
        ];
        let args = |sandbox| build_subagent_exec_args(&spec, "model".into(), sandbox, &roots);
        let writable = args(BackendSandbox::WorkspaceWrite.as_str());
        let grants: Vec<_> = writable
            .windows(2)
            .filter(|pair| pair[0] == "--add-dir")
            .collect();
        assert_eq!(grants.len(), 1);
        assert_eq!(grants[0][1], outside.to_str().unwrap());
        assert!(
            !args(BackendSandbox::ReadOnly.as_str())
                .iter()
                .any(|arg| arg == "--add-dir")
        );
    }

    #[test]
    fn build_args_resume_pins_a_safe_sandbox_without_a_launch_record() {
        let mut spec = test_spec();
        spec.workspace_allowed = false;
        spec.resume_session = Some("01a1a036-538a-7003-8c48-7c0d1bef8fdd".to_string());
        let args = build_traecli_args(&spec);
        assert_eq!(&args[0..2], &["exec", "resume"]);
        assert!(!args.iter().any(|arg| arg == "-C" || arg == "-s"));
        assert!(
            args.windows(2)
                .any(|args| args == ["-c", "sandbox_mode=read-only"])
        );
        spec.workspace_allowed = true;
        assert!(
            build_traecli_args(&spec)
                .windows(2)
                .any(|args| args == ["-c", "sandbox_mode=workspace-write"])
        );
    }

    #[test]
    fn build_args_pass_explicit_model() {
        let mut spec = test_spec();
        spec.model = Some("Seed-Code".to_string());
        let args = build_traecli_args(&spec);
        let pos = args.iter().position(|a| a == "-m").expect("-m flag");
        assert_eq!(args[pos + 1], "Seed-Code");
    }

    #[test]
    fn build_args_always_pass_explicit_model() {
        let args = build_traecli_args(&test_spec());
        let pos = args.iter().position(|a| a == "-m").expect("-m flag");
        assert!(!args[pos + 1].trim().is_empty());
    }

    #[test]
    fn build_args_pass_reasoning_effort() {
        let mut spec = test_spec();
        for effort in ["low", "medium", "high", "xhigh", "max"] {
            spec.reasoning_effort = Some(effort.to_string());
            let args = build_traecli_args(&spec);
            let pos = args.iter().position(|a| a == "-c").expect("-c flag");
            assert_eq!(normalize_traecli_reasoning_effort(effort), Some(effort));
            assert_eq!(args[pos + 1], format!("model_reasoning_effort={effort}"));
        }
    }

    #[test]
    fn build_args_attach_session_mcp_override_from_history_file() {
        let mut spec = test_spec();
        spec.session_history_file = Some(PathBuf::from("/home/user/.history_file.sqlite"));
        for resume in [None, Some("recorded-session")] {
            spec.resume_session = resume.map(str::to_string);
            let args = build_traecli_args(&spec);
            let position = args.iter().position(|arg| arg == "-c").expect("-c flag");
            let override_value = &args[position + 1];
            assert!(
                override_value.starts_with("mcp_servers.a_session={ command = "),
                "{override_value}"
            );
            assert!(
                override_value.contains("--session-mcp-server"),
                "{override_value}"
            );
            assert!(
                override_value.contains("\"/home/user/.history_file.sqlite\""),
                "{override_value}"
            );
            assert_eq!(args[0], "exec");
            assert_eq!(args.contains(&"resume".to_string()), resume.is_some());
        }
    }

    #[test]
    fn build_args_omit_session_mcp_override_without_history_file() {
        let args = build_traecli_args(&test_spec());
        assert!(!args.iter().any(|arg| arg.starts_with("mcp_servers.")));
    }

    #[test]
    fn session_mcp_override_absolutizes_relative_history_file_against_parent_cwd() {
        let mut spec = test_spec();
        spec.cwd = std::env::temp_dir().join("traecli-independent-task-cwd");
        spec.session_history_file = Some(PathBuf::from("data/history.sqlite"));
        let args = build_traecli_args(&spec);
        let position = args.iter().position(|arg| arg == "-c").expect("-c flag");
        let override_value = &args[position + 1];
        let expected = std::env::current_dir()
            .expect("parent cwd")
            .join("data/history.sqlite");
        assert!(
            override_value.contains(&format!("\"{}\"", expected.display())),
            "{override_value}"
        );
        assert!(
            !override_value.contains(&format!(
                "\"{}\"",
                spec.cwd.join("data/history.sqlite").display()
            )),
            "{override_value}"
        );
    }

    #[test]
    fn session_mcp_override_escapes_toml_strings() {
        let server = crate::ai::session_mcp::SessionMcpServerSpec {
            command: PathBuf::from("/tmp/a\"b\\c"),
            args: vec![
                "--session-mcp-server".to_string(),
                "/tmp/history\nfile".to_string(),
            ],
        };
        let value = render_session_mcp_override(&server);
        assert!(value.contains("command = \"/tmp/a\\\"b\\\\c\""), "{value}");
        assert!(value.contains("\"/tmp/history\\nfile\""), "{value}");
        assert!(value.starts_with("mcp_servers.a_session={ "), "{value}");
    }

    #[test]
    fn build_args_clamp_none_effort_to_low() {
        let mut spec = test_spec();
        for effort in ["none", "minimal", " minimal "] {
            spec.reasoning_effort = Some(effort.to_string());
            let args = build_traecli_args(&spec);
            assert_eq!(normalize_traecli_reasoning_effort(effort), Some("low"));
            assert!(args.iter().any(|a| a == "model_reasoning_effort=low"));
        }
        for effort in ["unknown", "off", "", " "] {
            spec.reasoning_effort = Some(effort.to_string());
            let args = build_traecli_args(&spec);
            assert_eq!(normalize_traecli_reasoning_effort(effort), None);
            assert!(
                !args
                    .iter()
                    .any(|arg| arg.starts_with("model_reasoning_effort="))
            );
        }
    }

    #[test]
    fn build_args_attach_original_images() {
        let mut spec = test_spec();
        spec.image_files = vec![
            "/tmp/original-a.png".to_string(),
            "/tmp/original-b.png".to_string(),
        ];
        let args = build_traecli_args(&spec);
        let positions = args
            .iter()
            .enumerate()
            .filter(|(_, arg)| arg.as_str() == "-i")
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        assert_eq!(positions.len(), 2);
        assert_eq!(args[positions[0] + 1], "/tmp/original-a.png");
        assert_eq!(args[positions[1] + 1], "/tmp/original-b.png");
    }

    #[test]
    fn resume_prompt_keeps_original_image_paths() {
        let mut spec = test_spec();
        spec.resume_session = Some("session-id".to_string());
        spec.prompt = "follow up".to_string();
        spec.image_files = vec!["/tmp/original.png".to_string()];
        let payload = prompt_payload(&spec);
        assert!(payload.contains("follow up"));
        assert!(payload.contains("/tmp/original.png"));
    }

    #[test]
    fn resume_args_pass_reasoning_effort() {
        let mut spec = test_spec();
        spec.resume_session = Some("01a1a072-105d-7f60-b854-b7746a8ee3fb".to_string());
        spec.reasoning_effort = Some("xhigh".to_string());
        let args = build_traecli_args(&spec);
        assert_eq!(args[0], "exec");
        assert_eq!(args[1], "resume");
        assert!(args.iter().any(|a| a == "model_reasoning_effort=xhigh"));
    }

    #[test]
    fn resolve_model_prefers_explicit_then_env_then_config_then_builtin() {
        assert_eq!(resolve_traecli_model(Some("M"), Some("E"), Some("C")), "M");
        assert_eq!(resolve_traecli_model(None, Some("E"), Some("C")), "E");
        assert_eq!(resolve_traecli_model(None, None, Some("C")), "C");
        assert_eq!(
            resolve_traecli_model(Some("  "), Some(""), Some(" ")),
            TRAECLI_BUILTIN_DEFAULT_MODEL
        );
        assert_eq!(
            resolve_traecli_model(None, None, None),
            TRAECLI_BUILTIN_DEFAULT_MODEL
        );
    }

    #[test]
    fn binary_preflight_rejects_absent_paths() {
        assert!(binary_available("/bin/sh"));
        assert!(!binary_available("/definitely/not/a/traecli-binary"));
    }

    #[test]
    fn prompt_payload_prepends_skills_for_fresh_runs() {
        let mut spec = test_spec();
        spec.skills = Some("<parent_skills>follow me</parent_skills>".to_string());
        let prompt = prompt_payload(&spec);
        assert!(prompt.starts_with("<parent_skills>"));
        assert!(prompt.ends_with("do work"));
        assert!(!build_traecli_args(&spec).iter().any(|a| a == "do work"));
    }

    #[cfg(unix)]
    fn captured_prompt_payload(spec: &ExternalSubagentSpec) -> String {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let script = terminal_test_script(
            r#"/bin/cat > "$0.prompt"
/bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}'"#,
        );
        let outcome = run_traecli_blocking_with(
            spec,
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(outcome.result, "ok");
        let prompt_file = PathBuf::from(format!("{}.prompt", script.display()));
        let captured = std::fs::read_to_string(&prompt_file).unwrap();
        std::fs::remove_file(script).unwrap();
        std::fs::remove_file(prompt_file).unwrap();
        captured
    }

    #[cfg(unix)]
    fn expected_agent_section(agent_prompt: &str) -> String {
        format!(
            "## Agent instructions\n<agent_instructions>\n{agent_prompt}\n\
             </agent_instructions>\n\
             Apply these instructions using your own tools. Active parent skills take\n\
             precedence where they differ; follow your runtime policies and project instructions."
        )
    }

    #[cfg(unix)]
    #[test]
    fn prompt_payload_orders_skills_agent_task_images_and_checkpoint() {
        let mut spec = test_spec();
        spec.skills = Some(" \n<parent_skills>Follow the active skill.</parent_skills>\n ".into());
        spec.agent_prompt =
            Some(" \nAgent system.\n\n  Agent body with {literal} braces.\n ".into());
        spec.image_files = vec!["/tmp/original-a.png".into(), "/tmp/original b.png".into()];
        let schema = serde_json::json!({"type": "object", "required": ["answer"]});
        let task = crate::ai::tools::task_tools::wrap_subagent_prompt(
            "Inspect images",
            "Preserve the task's quoted \"instructions\" and {braces}.",
            Some(&schema),
        );
        spec.prompt = append_original_image_paths(format!(" \n{task}"), &spec.image_files);
        spec.phase_slot = Some(crate::ai::driver::runtime_ctx::new_subagent_progress_slot());
        let expected = format!(
            "<parent_skills>Follow the active skill.</parent_skills>\n\n{}\n\n{}\n\n\
             During long-running work, publish saved findings in a separate progress message \
             using this format:\n<context_checkpoint>\nsummary: Short finding summary\n\
             Checkpoint body with the evidence gathered so far.\n</context_checkpoint>\n\
             Keep each checkpoint concise. Send the final answer separately after finishing.",
            expected_agent_section("Agent system.\n\n  Agent body with {literal} braces."),
            spec.prompt,
        );
        assert_eq!(prompt_payload(&spec), expected);
        assert_eq!(captured_prompt_payload(&spec), expected);
        assert!(expected.contains(&task));
        assert!(
            expected
                .contains("\n\n## Original images\n- /tmp/original-a.png\n- /tmp/original b.png\n")
        );
    }

    #[cfg(unix)]
    #[test]
    fn prompt_payload_omits_missing_or_blank_agent() {
        for agent in [None, Some(""), Some(" \n\t\r ")] {
            for skills in [None, Some(" \nActive skills.\n "), Some(" \n\t ")] {
                let mut spec = test_spec();
                spec.agent_prompt = agent.map(str::to_string);
                spec.skills = skills.map(str::to_string);
                spec.prompt = " \nTask envelope stays untouched.\n ".into();
                let expected = match skills.map(str::trim).filter(|value| !value.is_empty()) {
                    Some(skills) => format!("{skills}\n\n{}", spec.prompt),
                    None => spec.prompt.clone(),
                };
                assert_eq!(prompt_payload(&spec), expected);
                assert_eq!(captured_prompt_payload(&spec), expected);
                assert!(!expected.contains("<agent_instructions>"));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn prompt_payload_preserves_long_agent_prompt() {
        let agent_prompt = format!(
            "{}TRAILING_AGENT_SENTINEL_终点🦀",
            "检查🦀 {literal}\n  Keep indentation.\n\n".repeat(32_768)
        );
        let mut spec = test_spec();
        spec.agent_prompt = Some(format!(" \n{agent_prompt}\n\t "));
        let expected = format!(
            "{}\n\n{}",
            expected_agent_section(&agent_prompt),
            spec.prompt
        );
        let captured = captured_prompt_payload(&spec);
        assert!(
            captured == expected,
            "long prompt bytes differ: captured={}, expected={}",
            captured.len(),
            expected.len(),
        );
        assert!(captured.contains("TRAILING_AGENT_SENTINEL_终点🦀\n</agent_instructions>"));
        assert_eq!(prompt_payload(&spec), captured);
    }

    #[cfg(unix)]
    #[test]
    fn prompt_payload_injects_agent_once_and_preserves_quoted_task_text() {
        let agent_prompt =
            "Use \"quoted\" names, `tools`, {agent_prompt}, and $literal.\n\n  Keep indentation.";
        let mut spec = test_spec();
        spec.agent_prompt = Some(format!(" \n{agent_prompt}\n "));
        spec.skills = Some(" Active skills. ".into());
        spec.prompt =
            format!(" \nThe task quotes the manifest verbatim:\n{agent_prompt}\nTask sentinel.\n ");
        let original = spec.clone();
        let expected = format!(
            "Active skills.\n\n{}\n\n{}",
            expected_agent_section(agent_prompt),
            spec.prompt
        );
        for _ in 0..2 {
            let payload = prompt_payload(&spec);
            assert_eq!(payload, expected);
            assert_eq!(captured_prompt_payload(&spec), expected);
            assert_eq!(payload.matches("## Agent instructions\n").count(), 1);
            assert_eq!(payload.matches("<agent_instructions>\n").count(), 1);
            assert_eq!(payload.matches(agent_prompt).count(), 2);
            assert!(payload.ends_with(&original.prompt));
            assert_eq!(spec.prompt, original.prompt);
            assert_eq!(spec.agent_prompt, original.agent_prompt);
            assert_eq!(spec.skills, original.skills);
        }
    }

    #[cfg(unix)]
    #[test]
    fn prompt_payload_resume_does_not_reinject_agent() {
        let mut spec = test_spec();
        spec.resume_session = Some(" \nrecorded-session\t ".into());
        spec.skills = Some("Do not repeat active skills.".into());
        spec.agent_prompt = Some("Do not repeat selected agent instructions.".into());
        spec.prompt = " \nFollow up with \"quoted\" task text.\n ".into();
        spec.image_files = vec!["/tmp/original-a.png".into(), "/tmp/original b.png".into()];
        let expected = format!(
            "{}\n\n## Original images\n- /tmp/original-a.png\n- /tmp/original b.png\n\
             Use your image viewer on these paths when you need the original again.",
            spec.prompt,
        );
        let captured = captured_prompt_payload(&spec);
        assert_eq!(captured, expected);
        assert_eq!(prompt_payload(&spec), expected);
        assert!(!captured.contains("Do not repeat"));
        assert!(!captured.contains("<agent_instructions>"));
    }

    #[test]
    fn build_args_resume_omits_working_root_and_skills() {
        let mut spec = test_spec();
        spec.skills = Some("<parent_skills>follow me</parent_skills>".to_string());
        spec.resume_session = Some("01a1a036-538a-7003-8c48-7c0d1bef8fdd".to_string());
        let args = build_traecli_args(&spec);
        assert_eq!(
            &args[0..6],
            &[
                "exec",
                "resume",
                "--json",
                "--skip-git-repo-check",
                "--all",
                "01a1a036-538a-7003-8c48-7c0d1bef8fdd"
            ]
        );
        assert!(!args.iter().any(|a| a == "-C" || a == "-s"));
        assert!(!args.iter().any(|a| a == "do work"));
        assert_eq!(prompt_payload(&spec), "do work");
    }

    #[test]
    fn continue_target_resolves_recorded_task_or_uuid_shape() {
        let slot = track_traecli_session("test-task-continue");
        publish_traecli_session(
            std::slice::from_ref(&slot),
            "aaaaaaaa-1111-2222-3333-444444444444",
        );
        assert!(resolve_continue_target("test-task-continue").is_err());
        assert!(resolve_continue_target("AAAAAAAA-1111-2222-3333-444444444444").is_err());
        assert_eq!(
            record_traecli_session("test-task-continue", None).as_deref(),
            Some("aaaaaaaa-1111-2222-3333-444444444444")
        );
        assert_eq!(
            resolve_continue_target("test-task-continue").unwrap(),
            "aaaaaaaa-1111-2222-3333-444444444444"
        );
        let raw_session = "bbbbbbbb-1111-2222-3333-444444444444";
        let _ = track_traecli_session(raw_session);
        assert!(resolve_continue_target(raw_session).is_err());
        assert!(record_traecli_session(raw_session, None).is_none());
        assert_eq!(resolve_continue_target(raw_session).unwrap(), raw_session);
        assert!(resolve_continue_target("no-such-task").is_err());
        assert!(resolve_continue_target("").is_err());
        let error = resolve_continue_target("no-such-task").unwrap_err();
        assert!(error.contains("terminal traecli task_id"), "{error}");
        assert!(error.contains("terminal backend 'traecli' run"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn traecli_side_note_queue_then_resume_prepends_notes() {
        use crate::ai::driver::side_note::{
            drain_side_notes, pending_side_note_count, push_side_note,
        };

        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let root = std::env::temp_dir().join(format!(
            "traecli-side-note-resume-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let history = root.join("lead.sqlite");
        let task_id = format!("task_{}", uuid::Uuid::new_v4().simple());
        let session = uuid::Uuid::new_v4().to_string();
        let _slot = track_traecli_session(&task_id);
        push_side_note(&history, "Keep parser behavior.", "lead", Some(&task_id)).unwrap();
        push_side_note(
            &history,
            "Use \"quoted\" names.\nPreserve ordering.",
            "lead",
            Some(&task_id),
        )
        .unwrap();
        push_side_note(&history, "Foreground only", "user", None).unwrap();
        push_side_note(&history, "Other task", "lead", Some("other-task")).unwrap();
        assert!(prepare_traecli_continuation(Some(&task_id), &history, "do work").is_err());
        assert_eq!(pending_side_note_count(&history, Some(&task_id)), 2);
        let fresh = prepare_traecli_continuation(None, &history, "do work").unwrap();
        assert_eq!(fresh, (None, "do work".to_string(), Vec::new()));
        assert_eq!(pending_side_note_count(&history, Some(&task_id)), 2);

        record_traecli_session(&task_id, Some(session.clone()));
        let (resume_session, prompt, side_note_files) =
            prepare_traecli_continuation(Some(&task_id), &history, "do work").unwrap();
        assert_eq!(resume_session.as_deref(), Some(session.as_str()));
        assert_eq!(
            prompt,
            "Main-agent follow-ups:\n- \"Keep parser behavior.\"\n- \"Use \\\"quoted\\\" names.\\nPreserve ordering.\"\n\ndo work"
        );
        assert_eq!(pending_side_note_count(&history, Some(&task_id)), 2);

        let script = terminal_test_script(
            r#"cat > "$0.prompt"
/bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}'"#,
        );
        let mut spec = test_spec();
        spec.model = Some("test-model".into());
        spec.resume_session = resume_session;
        spec.side_note_files = side_note_files;
        spec.prompt = prompt.clone();
        spec.skills = Some("Already inherited skills".into());
        assert_eq!(&build_traecli_args(&spec)[..2], &["exec", "resume"]);
        let spawn_error = run_traecli_blocking_with(
            &spec,
            Arc::new(AtomicBool::new(false)),
            root.join("missing-traecli").to_str().unwrap(),
            Duration::from_secs(2),
            Vec::new(),
        )
        .unwrap_err();
        assert!(
            spawn_error.contains("failed to spawn traecli"),
            "{spawn_error}"
        );
        assert_eq!(pending_side_note_count(&history, Some(&task_id)), 2);
        let outcome = run_traecli_blocking_with(
            &spec,
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(outcome.result, "ok");
        assert_eq!(pending_side_note_count(&history, Some(&task_id)), 0);
        let prompt_file = PathBuf::from(format!("{}.prompt", script.display()));
        assert_eq!(std::fs::read_to_string(&prompt_file).unwrap(), prompt);
        assert_eq!(
            prepare_traecli_continuation(Some(&task_id), &history, "next").unwrap(),
            (Some(session.clone()), "next".to_string(), Vec::new())
        );

        push_side_note(&history, "Resume by UUID", "lead", Some(&task_id)).unwrap();
        let (resumed, prompt, side_note_files) =
            prepare_traecli_continuation(Some(&session), &history, "next").unwrap();
        assert_eq!(resumed.as_deref(), Some(session.as_str()));
        assert_eq!(
            prompt,
            "Main-agent follow-ups:\n- \"Resume by UUID\"\n\nnext"
        );
        assert_eq!(pending_side_note_count(&history, Some(&task_id)), 1);
        spec.resume_session = resumed;
        spec.prompt = prompt.clone();
        spec.side_note_files = side_note_files;
        run_traecli_blocking_with(
            &spec,
            Arc::new(AtomicBool::new(false)),
            script.to_str().unwrap(),
            Duration::from_secs(2),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(std::fs::read_to_string(&prompt_file).unwrap(), prompt);
        assert_eq!(pending_side_note_count(&history, Some(&task_id)), 0);
        assert_eq!(
            drain_side_notes(&history, None)[0].content,
            "Foreground only"
        );
        assert_eq!(
            drain_side_notes(&history, Some("other-task"))[0].content,
            "Other task"
        );
        forget_traecli_session(&task_id);
        std::fs::remove_file(script).unwrap();
        std::fs::remove_file(prompt_file).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parse_exec_json_collects_all_agent_messages() {
        let output = r#"{"type":"thread.started","thread_id":"t1"}
{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"first"}}
{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"DONE"}}
{"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":20}}"#;
        let outcome = parse_stream_json_output(output).expect("outcome");
        assert_eq!(outcome.messages, ["first", "DONE"]);
        assert_eq!(outcome.result, "DONE");
        assert_eq!(
            outcome.parent_payload(),
            "[Subagent message 1/2]\nfirst\n\n[Subagent message 2/2]\nDONE"
        );
        assert!(!outcome.is_error);
        assert_eq!(outcome.session_id.as_deref(), Some("t1"));
        assert_eq!(outcome.num_turns, Some(1));
        assert_eq!(outcome.input_tokens, Some(100));
        assert_eq!(outcome.output_tokens, Some(20));
    }

    #[test]
    fn parse_exec_json_single_message_payload_stays_unchanged() {
        let output = r#"{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"  sole answer\n"}}"#;
        let outcome = parse_stream_json_output(output).expect("outcome");
        assert_eq!(outcome.messages, ["  sole answer\n"]);
        assert_eq!(outcome.result, "  sole answer\n");
        assert_eq!(outcome.parent_payload(), "  sole answer\n");
    }

    #[test]
    fn parse_exec_json_error_without_messages_keeps_error_payload() {
        let outcome =
            parse_stream_json_output(r#"{"type":"error","message":"boom"}"#).expect("outcome");
        assert!(outcome.messages.is_empty());
        assert_eq!(outcome.parent_payload(), "boom");
    }

    #[cfg(unix)]
    #[test]
    fn traecli_multi_turn_run_delivers_every_agent_message() {
        let _process_guard = lock_unpoisoned(&PROCESS_TEST_LOCK);
        let report = "VERIFICATION_REPORT_SENTINEL_7f3a\n\n**Result**\n- Checks: cargo check passed (path:line 12:34)\n- \"quoted\" text, {braces}, and unicode 终点🦀\n\nNo unresolved risks.";
        let ack = "No new information; the verification report above stands unchanged.";
        let two_turns = [
            serde_json::json!({"type":"thread.started","thread_id":"two-turn-session"}),
            serde_json::json!({"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":report}}),
            serde_json::json!({"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":20}}),
            serde_json::json!({"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":ack}}),
            serde_json::json!({"type":"turn.completed","usage":{"input_tokens":50,"output_tokens":5}}),
        ]
        .map(|value| value.to_string())
        .join("\n");
        let single_turn = serde_json::json!({"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":report}})
            .to_string();
        // The fixture is streamed from a sibling file so the report bytes reach
        // the parser without shell quoting.
        let run = |events: &str| {
            let script = terminal_test_script("/bin/cat > /dev/null\n/bin/cat \"${0%.sh}.jsonl\"");
            let fixture = script.with_extension("jsonl");
            std::fs::write(&fixture, events).unwrap();
            let evidence_slot = Arc::new(Mutex::new(None));
            let outcome = run_traecli_blocking_with_evidence(
                &test_spec(),
                Arc::new(AtomicBool::new(false)),
                script.to_str().unwrap(),
                Duration::from_secs(2),
                Vec::new(),
                Some(evidence_slot.clone()),
            )
            .unwrap();
            std::fs::remove_file(&script).unwrap();
            std::fs::remove_file(&fixture).unwrap();
            let evidence = lock_unpoisoned(&evidence_slot)
                .clone()
                .expect("parsed outcome must be retained as evidence");
            (outcome, evidence)
        };

        let (outcome, evidence) = run(&two_turns);
        let expected = format!("[Subagent message 1/2]\n{report}\n\n[Subagent message 2/2]\n{ack}");
        assert_eq!(outcome.parent_payload(), expected);
        assert_eq!(outcome.messages, [report, ack]);
        assert_eq!(outcome.result, ack);
        assert!(!outcome.is_error);
        assert_eq!(outcome.num_turns, Some(2));
        assert_eq!(outcome.input_tokens, Some(150));
        assert_eq!(outcome.output_tokens, Some(25));
        assert_eq!(outcome.session_id.as_deref(), Some("two-turn-session"));
        assert_eq!(evidence.parent_payload(), expected);
        assert_eq!(evidence.result, ack);

        let (outcome, evidence) = run(&single_turn);
        assert_eq!(outcome.parent_payload(), report);
        assert_eq!(outcome.messages, [report]);
        assert_eq!(outcome.result, report);
        assert_eq!(evidence.parent_payload(), report);
    }

    #[test]
    fn parse_exec_json_ignores_reasoning_and_command_items() {
        let output = r#"{"type":"item.completed","item":{"id":"item_0","type":"reasoning","text":"thinking"}}
{"type":"item.completed","item":{"id":"item_1","type":"command_execution","command":"sed x","aggregated_output":"y","exit_code":0,"status":"completed"}}
{"type":"item.completed","item":{"id":"item_2","type":"agent_message","text":"answer"}}
{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":5}}"#;
        let outcome = parse_stream_json_output(output).expect("outcome");
        assert_eq!(outcome.result, "answer");
        assert!(!outcome.is_error);
    }

    #[test]
    fn parse_exec_json_returns_none_without_events() {
        let output = "not json\n{\"type\":\"turn.started\"}\n{\"type\":\"item.started\"}";
        assert!(parse_stream_json_output(output).is_none());
    }

    #[test]
    fn parse_exec_json_captures_error_event() {
        let output = r#"{"type":"error","message":"boom"}"#;
        let outcome = parse_stream_json_output(output).expect("outcome");
        assert!(outcome.is_error);
        assert_eq!(outcome.result, "boom");
    }

    #[test]
    fn parse_exec_json_keeps_nested_error_for_retry_classification() {
        let output = r#"{"type":"error","error":{"code":"unauthorized","message":"request failed"}}"#;
        let outcome = parse_stream_json_output(output).expect("outcome");
        assert!(outcome.is_error);
        assert_eq!(outcome.result, output);
        assert!(is_permanent_traecli_error(&outcome.result));
    }

    #[test]
    fn parse_exec_json_classifies_explicit_auth_failures() {
        for line in [
            r#"{"type":"error","message":"request failed","error":{"code":"access_denied"}}"#,
            r#"{"type":"turn.failed","error":"Access denied"}"#,
            r#"{"type":"error","error":{"code":401,"message":"request failed"}}"#,
            r#"{"type":"turn.failed","error":{"statusCode":"403"}}"#,
            r#"{"type":"turn.failed","message":"request failed","error":{"message":"HTTP status 401"}}"#,
            r#"{"type":"error","message":"403"}"#,
            r#"{"type":"turn.failed","error":{"message":"无法获取登陆态"}}"#,
        ] {
            assert_eq!(parse_traecli_output(line).auth_error, Some(line));
        }

        for line in [
            r#"{"type":"error","error":{"code":4010,"message":"request 403 failed"}}"#,
            r#"{"type":"turn.failed","error":{"message":"403 tokens exceeded the limit"}}"#,
            r#"{"type":"item.completed","item":{"type":"agent_message","text":"Access denied"}}"#,
        ] {
            assert_eq!(parse_traecli_output(line).auth_error, None, "{line}");
        }

        assert_eq!(auth_text("", "Error: 403"), Some("Error: 403"));
        assert_eq!(auth_text("401", "network disconnected"), Some("401"));
    }
}
