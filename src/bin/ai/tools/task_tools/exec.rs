//! Shared supervision, progress, and result delivery for external CLI workers.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::backend::{
    BackendId, BackendSandbox, BackendUsageAccounting, CLI_DEFAULT_MODEL_LABEL, Events,
    ExternalSubagentSpec, Outcome, RunContext, UsageSettlement, validate_external_skill_context,
};
use super::backend_session::{self, SessionSlot};
use super::registry::lock_unpoisoned;

pub(super) mod args;
pub(super) mod diagnostics;
pub(super) mod events;
pub(super) mod process;
pub(super) mod usage;

use events::{ActiveItems, publish_activity, record_event, truncate_head};
use process::{
    ExecChildGuard, drain_stdout_events, spawn_exec_stdout, take_stderr_snapshot, write_exec_prompt,
};

/// Parsed outcome of an external `exec --json` run.
#[derive(Debug, Clone, Default)]
pub(crate) struct ExecOutcome {
    /// The last non-empty `agent_message` text, or the error text when the run
    /// produced no message. Response validation and handoff parsing read this.
    pub(crate) result: String,
    /// Every non-empty `agent_message` text in emission order, with checkpoint
    /// blocks stripped. Empty when `result` carries an error text instead.
    pub(crate) messages: Vec<String>,
    pub(crate) is_error: bool,
    /// `thread_id` reported by the `thread.started` event.
    pub(crate) session_id: Option<String>,
    /// Count of `turn.completed` events.
    pub(crate) num_turns: Option<u64>,
    pub(crate) input_tokens: Option<u64>,
    pub(crate) output_tokens: Option<u64>,
}

impl ExecOutcome {
    /// Text delivered to the parent. A run with at most one message returns
    /// `result` unchanged. A multi-message run keeps every message in order
    /// under an explicit label, because a later short turn (for example an
    /// acknowledgment of a background notification) must not hide an earlier
    /// report. Nothing is trimmed or capped.
    pub(crate) fn parent_payload(&self) -> String {
        crate::ai::driver::runtime_ctx::format_subagent_message_payload(
            &self.messages,
            &self.result,
        )
    }
}

pub(super) type EvidenceSlot = Arc<Mutex<Option<ExecOutcome>>>;

pub(super) struct ExecProfile {
    pub backend: BackendId,
    pub binary: fn() -> String,
    pub usage_source: &'static str,
    pub own_process_group: bool,
    pub prepare_launch: fn(&ExternalSubagentSpec) -> Result<ExecLaunch, String>,
    pub build_args: fn(&ExternalSubagentSpec, &ExecLaunch, &[PathBuf]) -> Vec<String>,
    pub record_launch: fn(&Path, &str, &ExecLaunch, bool) -> io::Result<()>,
    pub thread_id: fn(&Value) -> Option<&str>,
    pub verdict: fn(ExecExit<'_>) -> Result<ExecOutcome, AttemptFailure>,
}

#[derive(Clone)]
pub(super) struct ExecLaunch {
    pub cwd: PathBuf,
    pub sandbox: &'static str,
    private_cwd: Option<Arc<PrivateCwd>>,
}

impl ExecLaunch {
    pub(super) fn new(cwd: PathBuf, sandbox: &'static str) -> Self {
        Self {
            cwd,
            sandbox,
            private_cwd: None,
        }
    }

    pub(super) fn with_private_cwd(cwd: PathBuf, sandbox: &'static str) -> Self {
        Self {
            private_cwd: Some(Arc::new(PrivateCwd {
                path: cwd.clone(),
                recorded: AtomicBool::new(false),
            })),
            cwd,
            sandbox,
        }
    }

    pub(super) fn owns_private_cwd(&self) -> bool {
        self.private_cwd.is_some()
    }

    fn keep_recorded_cwd(&self) {
        if let Some(private) = &self.private_cwd {
            private.recorded.store(true, Ordering::Release);
        }
    }
}

struct PrivateCwd {
    path: PathBuf,
    recorded: AtomicBool,
}

impl Drop for PrivateCwd {
    fn drop(&mut self) {
        if !self.recorded.load(Ordering::Acquire) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

pub(super) struct AttemptFailure {
    pub message: String,
    pub retryable: bool,
}

impl AttemptFailure {
    pub(super) fn permanent(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            retryable: false,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ExecTimeouts {
    pub startup: Duration,
    pub idle: Duration,
}

impl Default for ExecTimeouts {
    fn default() -> Self {
        Self {
            startup: Duration::from_secs(45),
            idle: EXEC_IDLE_TIMEOUT,
        }
    }
}

pub(super) const EXEC_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
pub(in crate::ai::tools::task_tools) const EXEC_POLL_INTERVAL: Duration = Duration::from_millis(50);
const MAX_RETRIES: usize = 2;
const RETRY_CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(250);
const EVENTS_PER_POLL: usize = 256;

pub(super) enum ExecStop {
    Exited,
    Cancelled,
    StartupTimeout,
    IdleTimeout,
    WaitFailed(io::Error),
}

pub(super) struct ExecExit<'a> {
    pub spec: &'a ExternalSubagentSpec,
    pub launch: &'a ExecLaunch,
    pub binary: &'a str,
    pub status: Option<ExitStatus>,
    pub stop: ExecStop,
    pub stdout: &'a str,
    pub stderr: &'a str,
    sandbox_record: Option<io::Result<std::thread::JoinHandle<io::Result<()>>>>,
    evidence_slot: Option<EvidenceSlot>,
    timeouts: ExecTimeouts,
}

impl ExecExit<'_> {
    pub(super) fn remember_evidence(&self, outcome: Option<&ExecOutcome>) {
        if let (Some(slot), Some(outcome)) = (&self.evidence_slot, outcome) {
            *lock_unpoisoned(slot) = Some(outcome.clone());
        }
    }

    pub(super) fn error(
        &self,
        backend: &str,
        exited: impl FnOnce(ExitStatus) -> Option<String>,
    ) -> Option<String> {
        let mut error = match &self.stop {
            ExecStop::Exited => return exited(self.status.expect("completed child has a status")),
            ExecStop::Cancelled => format!("{backend} subagent cancelled"),
            ExecStop::StartupTimeout => format!(
                "{backend} did not emit a startup event within {}s",
                self.timeouts.startup.as_secs()
            ),
            ExecStop::IdleTimeout => format!(
                "{backend} emitted no events for {}s while awaiting a backend response",
                self.timeouts.idle.as_secs()
            ),
            ExecStop::WaitFailed(error) => format!("failed to wait for {backend}: {error}"),
        };
        let detail = truncate_head(self.stderr.trim(), 1_000);
        if !detail.is_empty() {
            error.push_str(": ");
            error.push_str(&detail);
        }
        Some(error)
    }

    pub(super) fn record_failure(
        &mut self,
        backend: &str,
        exit_error: Option<&str>,
        terminal_event: Option<&str>,
    ) -> Option<AttemptFailure> {
        let error = self
            .sandbox_record
            .take()?
            .and_then(|writer| {
                writer
                    .join()
                    .unwrap_or_else(|_| Err(io::Error::other("sandbox record writer panicked")))
            })
            .err()?;
        let mut message = format!("Could not save the {backend} thread sandbox record: {error}");
        if let Some(detail) = exit_error {
            message.push_str(&format!("\n{detail}"));
        }
        if let Some(event) = terminal_event
            && !message.contains(event)
        {
            message.push_str(&format!("\n{backend} terminal event: {event}"));
        }
        Some(AttemptFailure::permanent(message))
    }
}

pub(super) async fn run_backend(
    profile: &'static ExecProfile,
    context: RunContext,
    mut events: Events,
    cancel: Arc<AtomicBool>,
) -> Outcome {
    let name = profile.backend.as_str();
    let RunContext::External(mut spec) = context else {
        return Outcome::failed(
            format!("{name} backend requires an external run context"),
            &events,
            name,
        );
    };
    if let Some(slot) = &events.phase_slot {
        spec.phase_slot = Some(slot.clone());
    } else {
        events.phase_slot = spec.phase_slot.clone();
    }
    if let Err(error) = validate_external_skill_context(&spec) {
        return Outcome::failed(error, &events, name);
    }
    let session_slot = events
        .session_slot
        .get_or_insert_with(|| Arc::new(Mutex::new(None)))
        .clone();
    let evidence_slot = Arc::new(Mutex::new(None));
    let result = run_with_session(
        profile,
        &spec,
        cancel,
        &(profile.binary)(),
        ExecTimeouts::default(),
        Some(session_slot),
        Some(evidence_slot.clone()),
        events.usage_account.clone(),
    )
    .await;
    let evidence = lock_unpoisoned(&evidence_slot).take();
    execution_outcome(profile.backend, result, evidence, &events)
}

pub(super) fn execution_outcome(
    backend: BackendId,
    result: Result<ExecOutcome, String>,
    evidence: Option<ExecOutcome>,
    events: &Events,
) -> Outcome {
    let name = backend.as_str();
    let (mut outcome, final_body) = match result {
        Ok(final_body) => (
            Outcome {
                backend_session: events
                    .session_slot
                    .as_ref()
                    .and_then(backend_session::captured_session),
                ..Outcome::default()
            },
            Some(final_body),
        ),
        Err(error) => (Outcome::failed(error, events, name), evidence),
    };
    if let Some(final_body) = final_body {
        // Parent delivery carries all messages. Validators read the last body only.
        let parsed_payload = final_body.parent_payload();
        if !parsed_payload.trim().is_empty() {
            if outcome.parent_payload.trim().is_empty() {
                outcome.parent_payload = parsed_payload;
            } else if !outcome.parent_payload.contains(parsed_payload.trim()) {
                outcome
                    .parent_payload
                    .push_str("\n\nParsed backend messages (partial result; unverified):\n");
                outcome.parent_payload.push_str(&parsed_payload);
            }
        }
        if !final_body.result.trim().is_empty() {
            outcome.validation_body = final_body.result;
        }
        outcome.progress = final_body
            .num_turns
            .map(|turns| format!("{name} turns {turns}"))
            .unwrap_or_else(|| name.to_string());
    }
    outcome
}

pub(super) async fn run_with_session(
    profile: &'static ExecProfile,
    spec: &ExternalSubagentSpec,
    cancel: Arc<AtomicBool>,
    binary: &str,
    timeouts: ExecTimeouts,
    supplied_session_slot: Option<SessionSlot>,
    evidence_slot: Option<EvidenceSlot>,
    usage_account: Option<crate::ai::request::LlmUsageAccount>,
) -> Result<ExecOutcome, String> {
    use crate::ai::driver::runtime_ctx;

    let name = profile.backend.as_str();
    if spec.prompt.trim().is_empty() {
        return Err(format!("{name} subagent prompt is empty"));
    }
    let settlement = usage_account
        .map(|account| {
            UsageSettlement::new(
                account,
                spec.model
                    .as_deref()
                    .unwrap_or(CLI_DEFAULT_MODEL_LABEL)
                    .to_owned(),
                profile.usage_source,
            )
            .ok_or_else(|| format!("{name} subagent cancelled during shutdown"))
        })
        .transpose()?;
    let task_id = runtime_ctx::try_subagent_task_id();
    let session_slot = supplied_session_slot.unwrap_or_else(|| Arc::new(Mutex::new(None)));
    if let Some(task_id) = &task_id {
        backend_session::track_session_slot(profile.backend, task_id, session_slot.clone());
    }
    let run_id = task_id
        .clone()
        .unwrap_or_else(|| format!("run-{}", uuid::Uuid::new_v4().simple()));
    let original_resume_session = spec.resume_session.clone();
    let mut attempt_spec = spec.clone();
    let total_attempts = MAX_RETRIES + 1;
    for attempt in 1..=total_attempts {
        if cancel.load(Ordering::Acquire) {
            return Err(format!("{name} subagent cancelled"));
        }
        let launch = (profile.prepare_launch)(&attempt_spec)?;
        let attempt_slot = Arc::new(Mutex::new(None));
        let owned = attempt_spec.clone();
        let usage = settlement.clone().and_then(|settlement| {
            profile
                .backend
                .resolve()
                .usage_accounting(settlement, owned.resume_session.as_deref())
        });
        let guard = backend_session::BackendRunGuard::start(
            profile.backend,
            &run_id,
            session_slot.clone(),
            owned.resume_session.as_deref(),
        )?;
        let blocking_context = runtime_ctx::try_current();
        let blocking_task_id = task_id.clone();
        let worker_cancel = cancel.clone();
        let worker_slots = vec![session_slot.clone(), attempt_slot.clone()];
        let worker_evidence = evidence_slot.clone();
        let binary = binary.to_owned();
        let result = tokio::task::spawn_blocking(move || {
            let _guard = guard;
            let run = || {
                run_attempt(
                    profile,
                    &owned,
                    launch,
                    worker_cancel,
                    &binary,
                    timeouts,
                    worker_slots,
                    worker_evidence,
                    usage,
                )
            };
            let run = || match blocking_context {
                Some(context) => runtime_ctx::DRIVER_CTX.sync_scope(context, run),
                None => run(),
            };
            match blocking_task_id {
                Some(task_id) => runtime_ctx::SUBAGENT_TASK_ID.sync_scope(task_id, run),
                None => run(),
            }
        })
        .await
        .map_err(|err| format!("{name} join failed: {err}"))?;
        let failure = match result {
            Ok(outcome) => return Ok(outcome),
            Err(failure) => failure,
        };
        let error = failure.message;
        if cancel.load(Ordering::Acquire) || error == format!("{name} subagent cancelled") {
            return Err(format!("{name} subagent cancelled"));
        }
        if !failure.retryable {
            return Err(error);
        }
        if attempt == total_attempts {
            return Err(format!(
                "{name} subagent failed after {total_attempts} attempts: {error}"
            ));
        }
        attempt_spec.resume_session = backend_session::captured_session(&attempt_slot)
            .or_else(|| backend_session::captured_session(&session_slot))
            .or_else(|| original_resume_session.clone());
        // A retryable attempt already spawned and consumed these notes. Its
        // prompt is frozen, so do not remove any newly queued notes on retry.
        attempt_spec.side_note_files.clear();
        let delay = retry_backoff(attempt);
        let mode = if attempt_spec
            .resume_session
            .as_ref()
            .is_some_and(|id| !id.trim().is_empty())
        {
            "resuming session"
        } else {
            "fresh start"
        };
        publish_activity(
            spec,
            &format!("waiting to retry {name}"),
            &format!(
                "retrying {name} (attempt {}/{total_attempts}, {mode}); waiting {}s",
                attempt + 1,
                delay.as_secs()
            ),
        );
        wait_for_retry(delay, &cancel, name).await?;
    }
    unreachable!("the last failed attempt returns its error")
}

pub(super) fn retry_backoff(retry: usize) -> Duration {
    Duration::from_secs(1) * 2_u32.pow((retry - 1) as u32)
}

async fn wait_for_retry(delay: Duration, cancel: &AtomicBool, name: &str) -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + delay;
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err(format!("{name} subagent cancelled"));
        }
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Ok(());
        }
        tokio::time::sleep(remaining.min(RETRY_CANCEL_POLL_INTERVAL)).await;
    }
}

pub(super) fn run_attempt(
    profile: &ExecProfile,
    spec: &ExternalSubagentSpec,
    launch: ExecLaunch,
    cancel: Arc<AtomicBool>,
    binary: &str,
    timeouts: ExecTimeouts,
    session_slots: Vec<SessionSlot>,
    evidence_slot: Option<EvidenceSlot>,
    mut usage: Option<Box<dyn BackendUsageAccounting>>,
) -> Result<ExecOutcome, AttemptFailure> {
    let name = profile.backend.as_str();
    if cancel.load(Ordering::Acquire) {
        return Err(AttemptFailure::permanent(format!(
            "{name} subagent cancelled"
        )));
    }
    let cwd = &launch.cwd;
    let roots = if spec.agent_team_mode
        && spec.resume_session.is_none()
        && launch.sandbox != BackendSandbox::ReadOnly.as_str()
    {
        crate::ai::tools::storage::file_store::configured_write_roots(cwd)
    } else {
        Vec::new()
    };
    publish_activity(
        spec,
        &format!("starting {name}"),
        &format!("launching {name}"),
    );
    let mut command = std::process::Command::new(binary);
    command
        .args((profile.build_args)(spec, &launch, &roots))
        .current_dir(cwd);
    if spec.agent_team_mode {
        command.env(crate::ai::write_roots::AGENT_COMMAND_ENV, "1");
    }
    let mut child =
        ExecChildGuard::spawn(&mut command, profile.own_process_group).map_err(|error| {
            AttemptFailure::permanent(format!(
                "failed to spawn {name}: {binary:?} (cwd {cwd:?}): {error}"
            ))
        })?;
    backend_session::DeferredNotes::consume_after_spawn(&spec.side_note_files);
    publish_activity(
        spec,
        &format!("waiting for {name} startup"),
        "waiting for first backend event",
    );

    let (stdout_tx, stdout_rx) = mpsc::channel();
    let stdout = spawn_exec_stdout(
        child.stdout.take().expect("piped stdout"),
        name,
        move |line| {
            if let Some(accounting) = usage.as_mut() {
                accounting.record_event(&line);
            }
            let _ = stdout_tx.send(line);
        },
    );
    let stderr_shared = Arc::new(Mutex::new(String::new()));
    let stderr_sink = stderr_shared.clone();
    let stderr_handle = child.stderr.take().map(|mut stderr| {
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            *lock_unpoisoned(&stderr_sink) = text;
        })
    });
    // The prompt can exceed the OS argv limit. A blocked pipe must leave the watchdog responsive.
    let stdin_handle = write_exec_prompt(&mut child, args::prompt_payload(spec));

    let started_at = Instant::now();
    let mut last_event_at = started_at;
    let mut stdout_text = String::new();
    let mut active_items = ActiveItems::default();
    let mut saw_event = false;
    let fresh_history = spec
        .parent_history
        .as_ref()
        .filter(|_| spec.resume_session.is_none());
    let mut sandbox_record = None;
    let mut observe_stdout =
        |line: &str, stdout_text: &mut String, active_items: &mut ActiveItems| {
            let event = serde_json::from_str::<Value>(line).ok();
            if let Some(thread_id) = event.as_ref().and_then(profile.thread_id) {
                if let Some(history) = fresh_history {
                    // Publish only after committing the launch policy. Writing it off-thread
                    // keeps the stdout reader and cancellation responsive during lock contention.
                    sandbox_record.get_or_insert_with(|| {
                        let history = history.clone();
                        let slots = session_slots.clone();
                        let team = spec.agent_team_mode;
                        let thread_id = thread_id.to_owned();
                        let launch = launch.clone();
                        let record_launch = profile.record_launch;
                        std::thread::Builder::new()
                            .name(format!("{name}-sandbox-record"))
                            .spawn(move || {
                                record_launch(&history, &thread_id, &launch, team)?;
                                launch.keep_recorded_cwd();
                                publish_session(&slots, &thread_id);
                                Ok(())
                            })
                    });
                } else {
                    publish_session(&session_slots, thread_id);
                }
            }
            record_event(spec, line, stdout_text, active_items);
        };
    let (status, stop) = loop {
        let mut queue_empty = false;
        for _ in 0..EVENTS_PER_POLL {
            let Ok(line) = stdout_rx.try_recv() else {
                queue_empty = true;
                break;
            };
            if line.trim().is_empty() {
                continue;
            }
            saw_event = true;
            last_event_at = Instant::now();
            observe_stdout(&line, &mut stdout_text, &mut active_items);
        }
        if cancel.load(Ordering::Acquire) {
            let _ = child.stop();
            break (None, ExecStop::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(exit)) => break (Some(exit), ExecStop::Exited),
            Err(error) => {
                let _ = child.stop();
                break (None, ExecStop::WaitFailed(error));
            }
            Ok(None) if !saw_event && started_at.elapsed() >= timeouts.startup => {
                break (child.stop().ok(), ExecStop::StartupTimeout);
            }
            Ok(None)
                if saw_event
                    && active_items.phase().is_none()
                    && last_event_at.elapsed() >= timeouts.idle =>
            {
                break (child.stop().ok(), ExecStop::IdleTimeout);
            }
            Ok(None) if queue_empty => std::thread::sleep(EXEC_POLL_INTERVAL),
            Ok(None) => {}
        }
    };
    drop(stdout);
    drain_stdout_events(&stdout_rx, |line| {
        observe_stdout(line, &mut stdout_text, &mut active_items)
    });
    // Descendants can inherit the child pipes. The collectors have a bounded drain window.
    drop(stdin_handle);
    let stderr_text = take_stderr_snapshot(stderr_handle, &stderr_shared);
    (profile.verdict)(ExecExit {
        spec,
        launch: &launch,
        binary,
        status,
        stop,
        stdout: &stdout_text,
        stderr: &stderr_text,
        sandbox_record,
        evidence_slot,
        timeouts,
    })
}

pub(super) fn publish_session(slots: &[SessionSlot], session: &str) {
    for slot in slots {
        *lock_unpoisoned(slot) = Some(session.to_owned());
    }
}
