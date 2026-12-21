// =============================================================================
// AIOS Driver Runtime Context - Sub-agent dispatch context bridge
// =============================================================================
// `DRIVER_CTX` is a `tokio::task_local!` that exposes a snapshot of the
// pieces required to spawn a sub-agent's `run_turn` from inside a tool
// invocation.
//
// Each driver turn receives a scoped snapshot. Sub-agent dispatch explicitly
// scopes it into spawned tasks; task-local values are not inherited by
// `tokio::spawn`.
//
// Holding `Arc<DriverContext>` keeps the structure cheap to clone while
// still letting tools synthesise a fresh `task_app` for the spawned
// sub-agent without having to plumb additional parameters through every
// tool call.
//
// In addition to the parent-runtime snapshot, this module exposes several
// finer-grained task-locals that drive persona isolation plus the
// `inherit.memory` / `inherit.cwd` flags of the `task_spawn`
// tools:
//
//   - `PERSONA_MEMORY_PATH` overrides `MemoryStore::from_env_or_config`
//     for the whole foreground turn so each persona gets an isolated
//     long-term memory / memo store.
//
//   - `SUBAGENT_MEMORY_PATH` overrides `MemoryStore::from_env_or_config`
//     more strongly than `PERSONA_MEMORY_PATH`, so a sub-agent that opted
//     out of `inherit.memory` writes / reads its own jsonl file instead of
//     the persona-shared one.
//
//   - `SUBAGENT_CWD` overrides the project-wide `effective_cwd()` helper
//     so tools that consult it (e.g. ripgrep / find / fingerprint) honour
//     the sub-agent's scoped working directory instead of the parent's.
//
//   - `AUTO_MODEL_FALLBACK` marks sub-agent turns whose model was chosen
//     automatically. Request failures in that scope may retry with another
//     healthy auto-selected model; explicit model overrides do not.
// =============================================================================

use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use crate::ai::{
    agents::AgentManifest, mcp::SharedMcpClient, models::AutoModelFallbackSpec,
    skills::SkillManifest, types::App,
};
use rust_tools::commonw::FastMap;
use tokio::sync::Mutex;

/// Result published by a subagent to its parent. `parent_payload` may contain tool evidence for the parent to reuse;
/// `final_assistant_text` keeps the model's original final body for `response_schema` validation.
/// The two must stay separate so evidence wrapping cannot break structured JSON output.
#[derive(Clone, Debug, Default)]
pub(crate) struct SubagentResult {
    pub(crate) parent_payload: String,
    pub(crate) final_assistant_text: String,
}

/// Slot used by a sub-agent's `finalize_turn` to publish its result back to
/// the caller. The parent installs a fresh slot before invoking `run_turn`,
/// then reads it once the child returns.
pub(crate) type SubagentResultSlot = Arc<Mutex<SubagentResult>>;

const SUBAGENT_PROGRESS_TIMELINE_CAPACITY: usize = 12;
const SUBAGENT_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(60);
const SUBAGENT_CHECKPOINT_EXCERPT_MAX_CHARS: usize = 800;
const SUBAGENT_CHECKPOINT_EXCERPT_MAX_LINES: usize = 8;
const SUBAGENT_COMPLETED_MESSAGE_CAPACITY: usize = 8;
const SUBAGENT_COMPLETED_MESSAGE_MAX_CHARS: usize = 4_000;
const SUBAGENT_COMPLETED_MESSAGE_TRUNCATED_MARKER: &str = "\n… [message truncated]";

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SubagentProgressEventKind {
    Phase,
    Activity,
    Checkpoint,
}

impl SubagentProgressEventKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Phase => "phase",
            Self::Activity => "activity",
            Self::Checkpoint => "checkpoint",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub(crate) struct SubagentProgressEvent {
    pub(crate) sequence: u64,
    pub(crate) kind: SubagentProgressEventKind,
    #[serde(
        rename = "elapsed_ms",
        deserialize_with = "deserialize_progress_duration"
    )]
    pub(crate) elapsed: Duration,
    pub(crate) summary: String,
}

/// Structured snapshot shared by all parent-observable paths. Display, wakeup, persistence, and hard-timeout recovery
/// all project from here, preventing each path from assembling a semantically inconsistent state of its own.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub(crate) struct SubagentProgressSnapshot {
    pub(crate) phase: String,
    pub(crate) checkpoint_summary: Option<String>,
    #[serde(default)]
    pub(crate) checkpoint_excerpt: Option<String>,
    #[serde(default)]
    pub(crate) checkpoint_revision: u64,
    #[serde(
        rename = "elapsed_ms",
        deserialize_with = "deserialize_progress_duration"
    )]
    pub(crate) elapsed: Duration,
    #[serde(
        rename = "stale_for_ms",
        deserialize_with = "deserialize_progress_duration"
    )]
    pub(crate) stale_for: Duration,
    pub(crate) checkpoint_due: bool,
    pub(crate) sequence: u64,
    pub(crate) timeline: Vec<SubagentProgressEvent>,
}

impl SubagentProgressSnapshot {
    pub(crate) fn display(&self) -> String {
        let mut display = self.display_status_line();
        if let Some(excerpt) = self
            .checkpoint_excerpt
            .as_deref()
            .filter(|text| !text.is_empty())
        {
            display.push_str(
                "\n  Assistant-authored progress (partial checkpoint excerpt; unverified):",
            );
            for line in bounded_checkpoint_excerpt(excerpt).lines() {
                display.push_str("\n    ");
                display.push_str(line);
            }
        }
        display
    }

    pub(crate) fn display_status_line(&self) -> String {
        let activity = self
            .timeline
            .iter()
            .rev()
            .find(|event| event.kind == SubagentProgressEventKind::Activity)
            .map(|event| event.summary.as_str())
            .filter(|summary| !summary.is_empty() && *summary != self.phase);
        let Some(activity) = activity else {
            let mut display = match self.checkpoint_summary.as_deref() {
                Some(summary) if !summary.is_empty() => {
                    format!("{} · plan: {summary}", self.phase)
                }
                _ => self.phase.clone(),
            };
            display.push_str(&format!(
                " · elapsed {} · last activity {} ago",
                format_progress_duration(self.elapsed),
                format_progress_duration(self.stale_for)
            ));
            if self.checkpoint_due {
                display.push_str(" · checkpoint due");
            }
            return display;
        };
        // The status line is clamped to the terminal width from the right, so
        // the current action and its age lead: static phase text and counters
        // are what may be truncated, not the live signal.
        let mut display = compact_progress_text(activity, 100);
        display.push_str(&format!(
            " · last activity {} ago · {}",
            format_progress_duration(self.stale_for),
            self.phase
        ));
        if self.sequence > 1 {
            display.push_str(&format!(" · updates {}", self.sequence));
        }
        if let Some(summary) = self.checkpoint_summary.as_deref() {
            if !summary.is_empty() {
                display.push_str(&format!(" · plan: {summary}"));
            }
        }
        display.push_str(&format!(
            " · elapsed {}",
            format_progress_duration(self.elapsed)
        ));
        if self.checkpoint_due {
            display.push_str(" · checkpoint due");
        }
        display
    }
}

fn deserialize_progress_duration<'de, D>(deserializer: D) -> Result<Duration, D::Error>
where
    D: serde::Deserializer<'de>,
{
    <u64 as serde::Deserialize>::deserialize(deserializer).map(Duration::from_millis)
}

/// A subagent's live progress. The event timeline stays bounded; long-term diagnostic evidence is persisted at low frequency by the task layer.
#[derive(Debug, Clone)]
pub(crate) struct SubagentProgress {
    phase: String,
    checkpoint_summary: Option<String>,
    checkpoint_excerpt: Option<String>,
    completed_messages: Vec<String>,
    completed_messages_omitted: u64,
    checkpoint_revision: u64,
    delivered_checkpoint_revision: u64,
    started_at: Instant,
    updated_at: Instant,
    last_checkpoint_at: Option<Instant>,
    last_checkpoint_reminder_at: Option<Instant>,
    sequence: u64,
    timeline: VecDeque<SubagentProgressEvent>,
}

impl SubagentProgress {
    fn new(phase: &str) -> Self {
        let now = Instant::now();
        let phase = compact_progress_text(phase, 80);
        let mut timeline = VecDeque::with_capacity(SUBAGENT_PROGRESS_TIMELINE_CAPACITY);
        timeline.push_back(SubagentProgressEvent {
            sequence: 1,
            kind: SubagentProgressEventKind::Phase,
            elapsed: Duration::ZERO,
            summary: phase.clone(),
        });
        Self {
            phase,
            checkpoint_summary: None,
            checkpoint_excerpt: None,
            completed_messages: Vec::new(),
            completed_messages_omitted: 0,
            checkpoint_revision: 0,
            delivered_checkpoint_revision: 0,
            started_at: now,
            updated_at: now,
            last_checkpoint_at: None,
            last_checkpoint_reminder_at: None,
            sequence: 1,
            timeline,
        }
    }

    fn push_event(&mut self, kind: SubagentProgressEventKind, summary: String, now: Instant) {
        self.sequence = self.sequence.saturating_add(1);
        self.updated_at = now;
        if self.timeline.len() == SUBAGENT_PROGRESS_TIMELINE_CAPACITY {
            self.timeline.pop_front();
        }
        self.timeline.push_back(SubagentProgressEvent {
            sequence: self.sequence,
            kind,
            elapsed: now.saturating_duration_since(self.started_at),
            summary,
        });
    }

    fn snapshot(&self, now: Instant) -> SubagentProgressSnapshot {
        let checkpoint_reference = self.last_checkpoint_at.unwrap_or(self.started_at);
        SubagentProgressSnapshot {
            phase: self.phase.clone(),
            checkpoint_summary: self.checkpoint_summary.clone(),
            checkpoint_excerpt: self.checkpoint_excerpt.clone(),
            checkpoint_revision: self.checkpoint_revision,
            elapsed: now.saturating_duration_since(self.started_at),
            stale_for: now.saturating_duration_since(self.updated_at),
            checkpoint_due: now.saturating_duration_since(checkpoint_reference)
                >= SUBAGENT_CHECKPOINT_INTERVAL,
            sequence: self.sequence,
            timeline: self.timeline.iter().cloned().collect(),
        }
    }
}

/// Keep every completed assistant message when a later short message would otherwise hide earlier
/// evidence. A single message retains its original bytes; an empty message list uses the supplied
/// fallback so backend error text keeps its existing representation.
pub(crate) fn format_subagent_message_payload(messages: &[String], fallback: &str) -> String {
    if messages.len() <= 1 {
        return fallback.to_string();
    }
    let total = messages.len();
    let mut payload = String::new();
    for (index, message) in messages.iter().enumerate() {
        if index > 0 {
            payload.push_str("\n\n");
        }
        payload.push_str(&format!("[Subagent message {}/{total}]\n", index + 1));
        payload.push_str(message);
    }
    payload
}

/// Unlike `SubagentResultSlot`, this uses a synchronous lock: subagent writes never span an `.await`,
/// and the parent's foreground wait/refresh loop only takes a short snapshot.
pub(crate) type SubagentPhaseSlot = Arc<std::sync::Mutex<SubagentProgress>>;

/// One-shot wrap-up signal: the parent wait loop sets it when the reserved wrap-up time arrives, and the subagent consumes it before its next
/// model request, switching to the tool-free final answer mode.
pub(crate) type SubagentWrapUpSignal = Arc<AtomicBool>;

/// A task `task_spawn` created during the current turn, queued for an immediate
/// start once the tool round that spawned it has finished.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InlineStartRequest {
    pub(crate) session_id: String,
    pub(crate) owner_pid: u64,
    pub(crate) pid: u64,
}

/// Snapshot of the live runtime that a sub-agent dispatch needs.
///
/// Shared runtime handles and an `App` prototype let dispatch prepare a child
/// without retaining a borrow of the parent's foreground turn.
pub(crate) struct DriverContext {
    /// Prototype `App` cloned from the parent turn. Mutate the clone, never
    /// the prototype.
    pub(crate) app_proto: App,
    pub(crate) mcp_client: SharedMcpClient,
    pub(crate) skill_manifests: Arc<Vec<SkillManifest>>,
    pub(crate) agent_manifests: Arc<Vec<AgentManifest>>,
    /// Names of the skills active in the current turn, refreshed whenever the
    /// turn guard is (re)built. External subagents scope their skill overlay
    /// to this set instead of inheriting the whole manifest catalog.
    pub(crate) active_skill_names: Arc<std::sync::RwLock<Vec<String>>>,
    /// Status delivery cursor shared by this parent turn's parallel tool workers.
    /// Opt-in persistence restores previously observed revisions for the same session and owner.
    pub(crate) agent_team_task_status_cursor:
        std::sync::Mutex<FastMap<String, (String, String, u64, u64)>>,
    /// Tasks `task_spawn` created in the current turn, waiting for the tool
    /// round to finish so they can start without another model round trip.
    /// Interior mutability: `task_spawn` runs inside a synchronous tool call
    /// that only holds a shared snapshot of this context.
    pub(crate) inline_start_queue: std::sync::Mutex<Vec<InlineStartRequest>>,
}

impl DriverContext {
    pub(crate) fn from_app_snapshot(
        app: &App,
        mcp_client: SharedMcpClient,
        skill_manifests: Arc<Vec<SkillManifest>>,
        agent_manifests: Arc<Vec<AgentManifest>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            app_proto: app.snapshot_for_driver_context(),
            mcp_client,
            skill_manifests,
            agent_manifests,
            active_skill_names: Arc::new(std::sync::RwLock::new(Vec::new())),
            agent_team_task_status_cursor: std::sync::Mutex::new(
                crate::ai::tools::task_tools::initial_agent_team_task_status_cursor(app),
            ),
            inline_start_queue: std::sync::Mutex::new(Vec::new()),
        })
    }

    #[cfg(test)]
    pub(crate) fn new(
        app_proto: App,
        mcp_client: SharedMcpClient,
        skill_manifests: Arc<Vec<SkillManifest>>,
        agent_manifests: Arc<Vec<AgentManifest>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            app_proto,
            mcp_client,
            skill_manifests,
            agent_manifests,
            active_skill_names: Arc::new(std::sync::RwLock::new(Vec::new())),
            agent_team_task_status_cursor: std::sync::Mutex::new(FastMap::default()),
            inline_start_queue: std::sync::Mutex::new(Vec::new()),
        })
    }
}

/// Queue a freshly spawned task for an immediate start at the end of the tool
/// round that spawned it. The request is bound to the spawning turn's session
/// and process. No-op outside a driver turn, where the regular dispatcher starts
/// the task instead.
pub(crate) fn queue_inline_start(pid: u64) {
    let Some(context) = try_current() else {
        return;
    };
    let Some(owner_pid) = super::TASK_PID.try_with(|pid| *pid).ok().flatten() else {
        return;
    };
    let session_id = current_session_id_or_empty();
    let _ = context.inline_start_queue.lock().map(|mut queue| {
        queue.push(InlineStartRequest {
            session_id,
            owner_pid,
            pid,
        })
    });
}

/// Take every task queued for an immediate start in the current turn.
pub(crate) fn take_inline_start_requests() -> Vec<InlineStartRequest> {
    try_current()
        .and_then(|context| {
            context
                .inline_start_queue
                .lock()
                .ok()
                .map(|mut queue| std::mem::take(&mut *queue))
        })
        .unwrap_or_default()
}

/// Put back the requests a drain could not serve, ahead of anything queued
/// later, so a following tool round of the same turn can start them.
pub(crate) fn requeue_inline_starts(requests: Vec<InlineStartRequest>) {
    if requests.is_empty() {
        return;
    }
    let _ = try_current().and_then(|context| {
        context.inline_start_queue.lock().ok().map(|mut queue| {
            queue.splice(0..0, requests);
        })
    });
}

/// Record the active skills in the current driver context; no-op when
/// `DRIVER_CTX` is not scoped.
pub(crate) fn set_active_skill_names(names: Vec<String>) {
    let _ = DRIVER_CTX.try_with(|ctx| {
        if let Ok(mut active) = ctx.active_skill_names.write() {
            *active = names;
        }
    });
}

/// Skills active for the current turn; empty when no driver turn is active.
pub(crate) fn active_skill_names() -> Vec<String> {
    DRIVER_CTX
        .try_with(|ctx| {
            ctx.active_skill_names
                .read()
                .map(|active| active.clone())
                .unwrap_or_default()
        })
        .unwrap_or_default()
}

/// Decision-log destination fixed for one turn.
#[derive(Clone, Debug)]
pub(crate) struct DecisionLogTarget {
    /// Persist path for this turn, or `None` when persistence is disabled.
    pub(crate) log_path: Option<PathBuf>,
    /// History file of the session that owns the turn. A turn that outlives a
    /// session deletion must not recreate the deleted session's log files.
    pub(crate) session_history_file: PathBuf,
}

/// Scheduler control state carried separately from the rendered notice.
#[derive(Default)]
pub(super) struct SchedulerWake {
    pub(super) original_question: String,
    pub(super) event_wake: bool,
    pub(super) results_delivered: bool,
    pub(super) quiet_wait: bool,
    pub(super) interrupted: std::cell::Cell<bool>,
    /// Mail already queued when a background task runs for the first time.
    pub(super) initial_notice: Option<String>,
}

tokio::task_local! {
    pub(crate) static DRIVER_CTX: Arc<DriverContext>;
    /// Memory file bound to the current persona. The foreground turn / one-shot note flows scope it
    /// in, keeping long-term memory fully isolated across personas.
    pub(crate) static PERSONA_MEMORY_PATH: PathBuf;
    /// When set, every `MemoryStore::from_env_or_config()` inside this
    /// task scope reads/writes from this path instead of the shared
    /// `RUST_TOOLS_MEMORY_FILE` / `ai.memory.file` location. Used by
    /// `inherit.memory == false` to give the sub-agent a private memory
    /// jsonl.
    pub(crate) static SUBAGENT_MEMORY_PATH: PathBuf;
    /// When set, every `runtime_ctx::effective_cwd()` consumer inside this
    /// task scope sees this directory as the active working directory
    /// instead of `std::env::current_dir()`. Used by `inherit.cwd == false`
    /// to scope the sub-agent to a per-task scratch workspace, and by
    /// `inherit.cwd == true` to carry the parent's effective cwd explicitly
    /// (resolution-only; the inherited directory is never registered for
    /// deletion with the history guard).
    pub(crate) static SUBAGENT_CWD: PathBuf;
    /// When set, the sub-agent's `finalize_turn` publishes its final
    /// assistant text into this slot so the spawning tool can return it
    /// to the parent agent. Absence means "no parent is interested".
    pub(crate) static SUBAGENT_RESULT_SLOT: SubagentResultSlot;
    /// When set, `runtime_ctx::publish_subagent_phase` writes the sub-agent's
    /// current execution phase here so the spawning tool's heartbeat
    /// line can surface it. Absence means "no parent is showing a heartbeat".
    pub(crate) static SUBAGENT_PHASE: SubagentPhaseSlot;
    /// Stable task id for background async tasks. Progress publication uses it
    /// for snapshot persistence and scheduler status refreshes; foreground
    /// runners can show progress through the shared slot.
    pub(crate) static SUBAGENT_TASK_ID: String;
    /// Set when a foreground parent's wait is about to hit its hard timeout; the subagent consumes it once to request immediate wrap-up.
    pub(crate) static SUBAGENT_WRAP_UP_SIGNAL: SubagentWrapUpSignal;
    /// Background subagents do not own the terminal. Their full responses are still parsed, persisted, and returned to the parent through the
    /// result slot as usual, but streaming body, thinking, tool status, etc. must never write directly to stdout/stderr,
    /// or concurrent tasks would overwrite each other's cursor and garble foreground output.
    pub(crate) static SUPPRESS_TERMINAL_OUTPUT: bool;
    /// Subagent nesting depth. Unset for the top-level agent (equivalent to 0); incremented each time
    /// a subagent is spawned. Guards against recursive fan-out of `mode: all` heavy agents
    /// exhausting resources — `task_spawn` refuses to delegate further once `MAX_SUBAGENT_SPAWN_DEPTH`
    /// is exceeded.
    pub(crate) static SUBAGENT_DEPTH: usize;
    /// The current turn's `(session_id, turn_id)` tuple, scoped by `run_turn`.
    /// Decision-log and feedback paths use it to attribute tool results; readers
    /// fall back to `("", 0)` when no turn identity is scoped.
    pub(crate) static TURN_IDENTITY: (String, usize);
    /// Decision-log target fixed for the current turn.
    ///
    /// `run_turn` scopes this to the file of the session that owns the turn.
    /// Subagent turns temporarily point `App::session_history_file` at a child
    /// history file, and a concurrent session or persona switch moves the
    /// process-wide target; neither may reroute a running turn's diagnostics.
    pub(crate) static DECISION_LOG_TARGET: DecisionLogTarget;
    pub(crate) static AUTO_MODEL_FALLBACK: AutoModelFallbackSpec;
    /// Scheduler wakeup of a foreground or background process. The turn entry
    /// uses this to give the notice a synthetic origin before message assembly.
    pub(crate) static IS_RESUME_TURN: bool;
    pub(super) static SCHEDULER_WAKE: SchedulerWake;
    /// Exact skill set active when the foreground process suspended. Resume
    /// turns restore it instead of rebuilding with only the default core tools.
    pub(crate) static RESUME_SKILL_NAMES: Vec<String>;
}

/// Read the current turn's session_id; returns an empty string outside a turn.
pub(crate) fn current_session_id_or_empty() -> String {
    TURN_IDENTITY
        .try_with(|(s, _)| s.clone())
        .unwrap_or_default()
}

/// Read the current turn's turn_id; returns 0 outside a turn.
pub(crate) fn current_turn_id_or_zero() -> usize {
    TURN_IDENTITY.try_with(|(_, t)| *t).unwrap_or(0)
}

/// Decision-log target fixed by the current turn, if a turn scope is active.
pub(crate) fn decision_log_target() -> Option<DecisionLogTarget> {
    DECISION_LOG_TARGET.try_with(|target| target.clone()).ok()
}

/// Whether the current turn is resumed execution after a scheduler wakeup.
pub(crate) fn is_resume_turn() -> bool {
    IS_RESUME_TURN.try_with(|v| *v).unwrap_or(false)
}

pub(super) fn scheduler_original_question() -> String {
    SCHEDULER_WAKE
        .try_with(|wake| wake.original_question.clone())
        .unwrap_or_default()
}

pub(crate) fn resume_skill_names() -> Vec<String> {
    RESUME_SKILL_NAMES
        .try_with(|names| names.clone())
        .unwrap_or_default()
}

/// Publish the parent-side payload together with the original final body into the active result slot. A top-level
/// foreground turn without an installed slot silently skips this.
pub(crate) async fn publish_subagent_result(parent_payload: &str, final_assistant_text: &str) {
    if parent_payload.trim().is_empty() {
        return;
    }
    let slot = match SUBAGENT_RESULT_SLOT.try_with(|slot| slot.clone()) {
        Ok(slot) => slot,
        Err(_) => return,
    };
    let mut guard = slot.lock().await;
    *guard = SubagentResult {
        parent_payload: parent_payload.to_string(),
        final_assistant_text: final_assistant_text.to_string(),
    };
}

pub(crate) fn has_subagent_result_slot() -> bool {
    SUBAGENT_RESULT_SLOT.try_with(|_| ()).is_ok()
}

/// Whether the current task owns terminal output. Allowed by default; background subagent scopes turn it off explicitly.
pub(crate) fn terminal_output_enabled() -> bool {
    !SUPPRESS_TERMINAL_OUTPUT
        .try_with(|value| *value)
        .unwrap_or(false)
}

/// Whether stdout is a real terminal.
///
/// Output meant for a terminal is redrawn in place (a row is rewritten with a
/// carriage return), which a pipe consumer cannot interpret: it reads whole
/// lines, so an unterminated row only surfaces once the next line arrives.
/// Producers that must reach a pipe have to terminate their rows themselves.
pub(crate) fn stdout_is_terminal() -> bool {
    use std::io::IsTerminal;
    std::io::stdout().is_terminal()
}

/// Publish the sub-agent's current execution phase into the active phase
/// slot if one was installed by the spawning tool. Silent no-op when no
/// slot is set (top-level foreground turn, unit tests, …).
pub(crate) fn publish_subagent_phase(phase: &str) {
    let Ok(slot) = SUBAGENT_PHASE.try_with(|slot| slot.clone()) else {
        return;
    };
    publish_subagent_phase_to_slot(&slot, phase);
}

/// Update a specific phase slot. External subagent runners execute on blocking
/// threads where the task-local [`SUBAGENT_PHASE`] is unavailable, so the
/// spawning tool passes its slot explicitly.
pub(crate) fn publish_subagent_phase_to_slot(slot: &SubagentPhaseSlot, phase: &str) {
    let phase = compact_progress_text(phase, 80);
    let snapshot = match slot.lock() {
        Ok(mut guard) if guard.phase != phase => {
            guard.phase = phase.clone();
            guard.push_event(SubagentProgressEventKind::Phase, phase, Instant::now());
            Some(guard.snapshot(Instant::now()))
        }
        _ => None,
    };
    if let Some(snapshot) = snapshot {
        publish_progress_update(slot, &snapshot, SubagentProgressEventKind::Phase);
    }
}

/// Publish a human-readable activity line (tool, command, message, error) in
/// addition to the coarse phase. The two are separate events so the status
/// line can keep a stable phase summary while still showing what just happened.
pub(crate) fn publish_subagent_activity_to_slot(
    slot: &SubagentPhaseSlot,
    phase: &str,
    activity: &str,
) {
    let phase = compact_progress_text(phase, 80);
    let activity = compact_progress_text(activity, 100);
    if activity.is_empty() {
        publish_subagent_phase_to_slot(slot, &phase);
        return;
    }
    let snapshot = match slot.lock() {
        Ok(mut guard) => {
            let now = Instant::now();
            let phase_changed = guard.phase != phase;
            if phase_changed {
                guard.phase = phase.clone();
                guard.push_event(SubagentProgressEventKind::Phase, phase, now);
            }
            let duplicate = guard.timeline.back().is_some_and(|event| {
                event.kind == SubagentProgressEventKind::Activity && event.summary == activity
            });
            if !duplicate {
                guard.push_event(SubagentProgressEventKind::Activity, activity, now);
            }
            (phase_changed || !duplicate).then(|| guard.snapshot(now))
        }
        Err(_) => None,
    };
    if let Some(snapshot) = snapshot {
        publish_progress_update(slot, &snapshot, SubagentProgressEventKind::Activity);
    }
}

/// Keep the latest checkpoint summary and excerpt available for parent display.
/// Phase changes update `phase` without replacing this checkpoint.
pub(crate) fn publish_subagent_checkpoint_summary(summary: &str, body: &str) {
    let Ok(slot) = SUBAGENT_PHASE.try_with(|slot| slot.clone()) else {
        return;
    };
    publish_subagent_checkpoint_to_slot(&slot, summary, body);
}

/// External runners share the bounded checkpoint carrier without requiring a task-local phase.
pub(crate) fn publish_subagent_checkpoint_to_slot(
    slot: &SubagentPhaseSlot,
    summary: &str,
    body: &str,
) {
    let summary = summary
        .strip_prefix("working_checkpoint:")
        .unwrap_or(summary)
        .trim();
    let summary = compact_progress_text(summary, 120);
    let snapshot = match slot.lock() {
        Ok(mut guard) => {
            let now = Instant::now();
            guard.checkpoint_summary = Some(summary.clone());
            let excerpt = bounded_checkpoint_excerpt(body);
            guard.checkpoint_excerpt = (!excerpt.is_empty()).then_some(excerpt);
            guard.checkpoint_revision = guard.checkpoint_revision.saturating_add(1);
            guard.last_checkpoint_at = Some(now);
            guard.push_event(SubagentProgressEventKind::Checkpoint, summary, now);
            Some(guard.snapshot(now))
        }
        Err(_) => None,
    };
    if let Some(snapshot) = snapshot {
        publish_progress_update(slot, &snapshot, SubagentProgressEventKind::Checkpoint);
    }
}

/// Record one progress event and deliver it to a serve client immediately. The
/// scheduling loop only refreshes between turns, so a turn blocked in a model
/// call would otherwise keep serving the snapshot it published before the call.
fn publish_progress_update(
    slot: &SubagentPhaseSlot,
    snapshot: &SubagentProgressSnapshot,
    kind: SubagentProgressEventKind,
) {
    // In-process subagents carry the task-local id. External runner threads do
    // not, and reach their task through the slot they were handed.
    if let Ok(task_id) = SUBAGENT_TASK_ID.try_with(Clone::clone) {
        crate::ai::tools::task_tools::record_subagent_progress_update(&task_id, snapshot, kind);
        crate::ai::driver::background_dispatch::publish_subagent_progress_now(&task_id);
        return;
    }
    if let Some(task_id) = crate::ai::tools::task_tools::task_id_for_progress_slot(slot) {
        crate::ai::driver::background_dispatch::publish_subagent_progress_now(&task_id);
    }
}

pub(crate) fn new_subagent_progress_slot() -> SubagentPhaseSlot {
    Arc::new(std::sync::Mutex::new(SubagentProgress::new("starting")))
}

/// Retain completed backend messages outside the explicit checkpoint carrier. Cancellation can
/// abort the async adapter before it returns parsed evidence, but this slot remains task-owned.
/// Keep only the most recent messages and bound each body so a noisy backend cannot grow the slot
/// without limit; the payload records both kinds of omission.
pub(crate) fn append_subagent_completed_message_to_slot(slot: &SubagentPhaseSlot, message: &str) {
    if message.trim().is_empty() {
        return;
    }
    let message = if message.chars().count() > SUBAGENT_COMPLETED_MESSAGE_MAX_CHARS {
        let keep = SUBAGENT_COMPLETED_MESSAGE_MAX_CHARS
            - SUBAGENT_COMPLETED_MESSAGE_TRUNCATED_MARKER.chars().count();
        let mut truncated = message.chars().take(keep).collect::<String>();
        truncated.push_str(SUBAGENT_COMPLETED_MESSAGE_TRUNCATED_MARKER);
        truncated
    } else {
        message.to_string()
    };
    if let Ok(mut guard) = slot.lock() {
        if guard.completed_messages.len() == SUBAGENT_COMPLETED_MESSAGE_CAPACITY {
            guard.completed_messages.remove(0);
            guard.completed_messages_omitted = guard.completed_messages_omitted.saturating_add(1);
        }
        guard.completed_messages.push(message);
    }
}

/// Combine assistant-authored partial evidence without presenting it as a final answer. Explicit
/// checkpoints remain separate from ordinary completed messages and neither advances the other's
/// revision or delivery state.
pub(crate) fn subagent_partial_evidence_payload(slot: &SubagentPhaseSlot) -> Option<String> {
    let guard = slot.lock().ok()?;
    let mut sections = Vec::new();
    if !guard.completed_messages.is_empty() {
        let fallback = guard
            .completed_messages
            .last()
            .map(String::as_str)
            .unwrap_or_default();
        let mut messages = String::new();
        if guard.completed_messages_omitted > 0 {
            messages.push_str(&format!(
                "[Earlier completed messages omitted: {}; retaining the most recent {}]\n\n",
                guard.completed_messages_omitted,
                guard.completed_messages.len()
            ));
        }
        messages.push_str(&format_subagent_message_payload(
            &guard.completed_messages,
            fallback,
        ));
        sections.push(format!(
            "Completed backend messages (partial result; unverified):\n{messages}"
        ));
    }
    if let Some(excerpt) = guard
        .checkpoint_excerpt
        .as_deref()
        .filter(|excerpt| !excerpt.trim().is_empty())
    {
        sections.push(format!(
            "Saved checkpoint excerpt (partial result):\n{excerpt}"
        ));
    }
    (!sections.is_empty()).then(|| sections.join("\n\n"))
}

pub(crate) fn subagent_progress_snapshot(slot: &SubagentPhaseSlot) -> Option<String> {
    subagent_progress_state_snapshot(slot).map(|progress| progress.display_status_line())
}

pub(crate) fn subagent_progress_state_snapshot(
    slot: &SubagentPhaseSlot,
) -> Option<SubagentProgressSnapshot> {
    slot.lock()
        .ok()
        .map(|progress| progress.snapshot(Instant::now()))
}

/// Consume only the checkpoint excerpt delivery edge; ordinary progress remains pollable.
pub(crate) fn take_subagent_parent_progress_snapshot(
    slot: &SubagentPhaseSlot,
    pending: bool,
) -> Option<SubagentProgressSnapshot> {
    let mut progress = slot.lock().ok()?;
    let mut snapshot = progress.snapshot(Instant::now());
    if !pending || snapshot.checkpoint_revision <= progress.delivered_checkpoint_revision {
        snapshot.checkpoint_excerpt = None;
    } else if snapshot.checkpoint_excerpt.is_some() {
        progress.delivered_checkpoint_revision = snapshot.checkpoint_revision;
    }
    Some(snapshot)
}

/// Only explicit saved checkpoint bodies enter this path, never general tool output or reasoning.
fn bounded_checkpoint_excerpt(body: &str) -> String {
    const MARKER: &str = "… [truncated]";
    let mut excerpt = String::new();
    let mut count = 0;
    let mut lines = 1;
    for ch in body.trim().chars() {
        if count == SUBAGENT_CHECKPOINT_EXCERPT_MAX_CHARS
            || (ch == '\n' && lines == SUBAGENT_CHECKPOINT_EXCERPT_MAX_LINES)
        {
            let keep = count.min(SUBAGENT_CHECKPOINT_EXCERPT_MAX_CHARS - MARKER.chars().count());
            excerpt = excerpt.chars().take(keep).collect();
            excerpt.push_str(MARKER);
            return excerpt;
        }
        excerpt.push(if ch.is_control() && ch != '\n' {
            ' '
        } else {
            ch
        });
        count += 1;
        if ch == '\n' {
            lines += 1;
        }
    }
    excerpt
}

/// Checkpoints for long tasks are driven by runtime state, not by the model remembering fixed turn counts.
/// At most one reminder is injected per due window; the timer restarts after a checkpoint is published successfully.
pub(crate) fn take_subagent_checkpoint_due_reminder() -> bool {
    let Ok(slot) = SUBAGENT_PHASE.try_with(|slot| slot.clone()) else {
        return false;
    };
    let Ok(mut progress) = slot.lock() else {
        return false;
    };
    let now = Instant::now();
    let checkpoint_reference = progress.last_checkpoint_at.unwrap_or(progress.started_at);
    if now.saturating_duration_since(checkpoint_reference) < SUBAGENT_CHECKPOINT_INTERVAL {
        return false;
    }
    if progress
        .last_checkpoint_reminder_at
        .is_some_and(|last| now.saturating_duration_since(last) < SUBAGENT_CHECKPOINT_INTERVAL)
    {
        return false;
    }
    progress.last_checkpoint_reminder_at = Some(now);
    true
}

fn compact_progress_text(value: &str, max_chars: usize) -> String {
    // Progress eventually reaches the parent's TTY; at the shared-slot write boundary, strip ESC, BEL, carriage returns, and other
    // terminal control characters so no foreground render path mistakes model-provided tool args for control sequences.
    let sanitized: String = value
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let normalized = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = normalized.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

pub(crate) fn format_progress_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    if seconds < 60 {
        format!("{seconds}s")
    } else if seconds < 3_600 {
        format!("{}m{:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{}h{:02}m", seconds / 3_600, (seconds % 3_600) / 60)
    }
}

/// Consume one wrap-up request from the parent. If this task-local is not installed, the current turn has no
/// pre-timeout wrap-up policy and keeps the normal execution path.
pub(crate) fn take_subagent_wrap_up_request() -> bool {
    SUBAGENT_WRAP_UP_SIGNAL
        .try_with(|signal| signal.swap(false, Ordering::AcqRel))
        .unwrap_or(false)
}

/// Non-consuming check: whether the parent has already sent a pre-timeout wrap-up request. Used to interrupt the in-flight
/// model request and immediately enter the forced wrap-up iteration (see the request-interrupt branch in `iteration.rs`).
pub(crate) fn has_subagent_wrap_up_pending() -> bool {
    SUBAGENT_WRAP_UP_SIGNAL
        .try_with(|signal| signal.load(Ordering::Acquire))
        .unwrap_or(false)
}

/// Whether this turn installed a pre-timeout wrap-up signal at all. Distinguishes
/// "no signal for this turn" from "signal installed but not yet sent".
pub(crate) fn has_subagent_wrap_up_signal() -> bool {
    SUBAGENT_WRAP_UP_SIGNAL.try_with(|_| ()).is_ok()
}

// =============================================================================
// DRIVER_CTX fallback for parallel read-only batch threads
// =============================================================================
// `run_parallel_readonly_batch` runs read-only tools on raw OS threads via `std::thread::scope`.
// The tokio task-local `DRIVER_CTX` is visible only to the tokio task that installed it; on those
// threads `try_with` always fails, hard-failing tools that depend on session context (such as search_overflow's
// `current_session_assets_dir`) during batched parallelism. Before running, a batch thread installs the parent task's
// context into the fallback slot below, and `try_current()` reads it when the task-local is missing;
// on thread exit (guard drop) the original value is restored and nothing leaks to other threads.
thread_local! {
    static THREAD_CTX_FALLBACK: RefCell<Option<Arc<DriverContext>>> =
        const { RefCell::new(None) };
}

/// RAII guard: temporarily installs/restores the `DRIVER_CTX` fallback inside a `std::thread::scope` batch thread,
/// letting read-only tools still resolve session context on those threads.
pub(crate) struct DriverCtxThreadFallback {
    previous: Option<Arc<DriverContext>>,
}

impl DriverCtxThreadFallback {
    /// Install the fallback context; the returned guard restores the thread's previous value on drop.
    pub(crate) fn install(ctx: Option<Arc<DriverContext>>) -> Self {
        let previous =
            THREAD_CTX_FALLBACK.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), ctx));
        Self { previous }
    }
}

impl Drop for DriverCtxThreadFallback {
    fn drop(&mut self) {
        THREAD_CTX_FALLBACK.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// Try to read the current `DRIVER_CTX`. Returns `None` when called from a
/// thread that has no active scope (e.g. unit tests or one-shot tool
/// invocations outside a turn). Falls back to the thread-installed
/// [`DriverCtxThreadFallback`] value on raw threads (parallel readonly batch).
pub(crate) fn try_current() -> Option<Arc<DriverContext>> {
    DRIVER_CTX
        .try_with(Arc::clone)
        .ok()
        .or_else(|| THREAD_CTX_FALLBACK.with(|slot| slot.borrow().clone()))
}

/// Additional writable directories belong to the current App snapshot, never global config.
/// Native children inherit them with the App; raw tool threads use `try_current`'s fallback.
pub(crate) fn additional_write_roots() -> Vec<PathBuf> {
    try_current()
        .map(|context| {
            let mut roots = context.app_proto.cli.add_dirs.clone();
            for root in
                crate::ai::write_roots::available_roots(&context.app_proto.cli.session_add_dirs).0
            {
                if !roots.contains(&root) {
                    roots.push(root);
                }
            }
            crate::ai::write_roots::bounded_roots(&roots).0
        })
        .unwrap_or_default()
}

pub(crate) fn auto_model_fallback_spec() -> Option<AutoModelFallbackSpec> {
    AUTO_MODEL_FALLBACK.try_with(|value| *value).ok()
}

/// Read the current sub-agent nesting depth. `0` means top-level agent
/// (no `SUBAGENT_DEPTH` task-local set). Each spawn level increments by 1.
pub(crate) fn current_subagent_depth() -> usize {
    SUBAGENT_DEPTH.try_with(|d| *d).unwrap_or(0)
}

/// Wall-clock budget for one model request inside a sub-agent turn.
///
/// A sub-agent is a bounded leaf task: one request that keeps streaming, or keeps
/// retrying its headers, must not consume the whole task budget. The budget is per
/// request; the turn itself stays bounded by the caller's hard timeout and the
/// iteration cap.
const SUBAGENT_MODEL_REQUEST_BUDGET: Duration = Duration::from_secs(5 * 60);
/// A forced wrap-up request only synthesizes evidence already collected, so it gets
/// a shorter budget instead of another full request window.
const SUBAGENT_WRAP_UP_REQUEST_BUDGET: Duration = Duration::from_secs(90);
/// Keep a 30-second margin between an audit request deadline and the foreground
/// handoff marker it must finish before (the next request-budget reset or the
/// parent's hard timeout).
const AUDIT_HANDOFF_MARGIN: Duration = Duration::from_secs(30);

/// Audit agents run one deep, max-reasoning review pass. Their request budgets are
/// derived from the `/audit` hard timeout and wrap-up lead time so both the full and
/// `--fast` modes always finish inside the foreground wait window instead of
/// racing the parent's hard cutoff.
fn audit_model_request_budget(force_final: bool, fast: bool) -> Duration {
    use crate::ai::driver::commands::audit::{
        AUDIT_SUBAGENT_HARD_TIMEOUT, AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME,
        FAST_AUDIT_SUBAGENT_HARD_TIMEOUT, FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME,
    };

    let (hard_timeout, wrap_up_lead) = if fast {
        (
            FAST_AUDIT_SUBAGENT_HARD_TIMEOUT,
            FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME,
        )
    } else {
        (
            AUDIT_SUBAGENT_HARD_TIMEOUT,
            AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME,
        )
    };
    if force_final {
        wrap_up_lead.saturating_sub(AUDIT_HANDOFF_MARGIN)
    } else {
        hard_timeout.saturating_sub(wrap_up_lead)
    }
}

/// Absolute deadline for the current model request, or `None` for foreground turns.
///
/// `force_final` selects the shorter wrap-up budget; `agent_name` selects the
/// audit-specific budgets (`audit` or `audit-fast`). The deadline covers the whole
/// request (headers, retries, and streaming), not a single network attempt.
pub(crate) fn subagent_model_request_deadline(
    force_final: bool,
    agent_name: &str,
) -> Option<Instant> {
    (current_subagent_depth() > 0).then(|| {
        let audit_agent =
            crate::ai::driver::turn_runtime::is_evidence_gated_audit_agent(agent_name);
        Instant::now()
            + if audit_agent {
                audit_model_request_budget(force_final, agent_name == "audit-fast")
            } else if force_final {
                SUBAGENT_WRAP_UP_REQUEST_BUDGET
            } else {
                SUBAGENT_MODEL_REQUEST_BUDGET
            }
    })
}

/// Read the current sub-agent task id when inside a sub-agent dispatch.
/// Returns None on foreground turns. Exposed for `side_note::current_target_id`
/// so file-queue routing can distinguish foreground vs per-task queues.
pub(crate) fn try_subagent_task_id() -> Option<String> {
    SUBAGENT_TASK_ID.try_with(|id| id.clone()).ok()
}

/// Read the optional sub-agent memory path override. `None` means
/// "fall back to persona memory file / shared memory file".
pub(crate) fn override_memory_path() -> Option<PathBuf> {
    SUBAGENT_MEMORY_PATH
        .try_with(|p| p.clone())
        .ok()
        .or_else(|| PERSONA_MEMORY_PATH.try_with(|p| p.clone()).ok())
}

/// Resolve the effective working directory for tools that consult the
/// process cwd. Honours `SUBAGENT_CWD` first, then falls back to
/// `std::env::current_dir()`.
pub(crate) fn effective_cwd() -> std::io::Result<PathBuf> {
    if let Ok(p) = SUBAGENT_CWD.try_with(|p| p.clone()) {
        return Ok(p);
    }
    std::env::current_dir()
}

// =============================================================================
// Per-session temp directory + persistent temp-file registry
// =============================================================================
// Agents often need to write temp/intermediate files while working (scripts, snippet output, dumps, etc.).
// `temp_dir()` provides a unified, per-session isolated temp directory, created on demand.
//
// Prefer the session assets directory resolved by `SessionStore`, keeping
// temporary files with the session's other assets. Without a driver context,
// use `<std::env::temp_dir()/.agent_tmp/<session>/`.
//
// Files written into this dir via `write_file(temp=true)` are recorded in a persistent registry
// (`storage::temp_registry`) for audit tracking. Temp files are cleaned up by the runtime when the session ends.
// The registry is persisted as a JSON file and remains readable after restarts following a session termination.
// =============================================================================

/// Return the current session's temp dir path, creating the directory on demand. Used by `write_file(temp=true)`
/// and other flows that need to write temp files.
///
/// Prefers `<sessions_root>/<session>.assets/tmp/` via `SessionStore`; without
/// a driver context, uses `<std::env::temp_dir()/.agent_tmp/<session>/`.
pub(crate) fn temp_dir() -> std::io::Result<PathBuf> {
    // Use SessionStore's assets root so temp files stay beside this session's
    // overflow archives.
    if let Some(ctx) = try_current() {
        let history_file = ctx.app_proto.config.history_file.clone();
        let session_id = ctx.app_proto.session_id.clone();
        let store = crate::ai::history::SessionStore::new(&history_file);
        store.ensure_root_dir()?;
        let dir = store.session_assets_dir(&session_id).join("tmp");
        std::fs::create_dir_all(&dir)?;
        return Ok(dir);
    }

    // Fallback: without DRIVER_CTX (tests / one-shot calls), use the system temp dir,
    // never under effective_cwd, keeping the project workspace clean.
    let base = std::env::temp_dir();
    let session = current_session_id_or_empty();
    let session_part = if session.is_empty() {
        "default".to_string()
    } else {
        session
    };
    let dir = base.join(".agent_tmp").join(session_part);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Deterministic scratch-workspace path for a sub-agent that opted out of
/// `inherit.cwd`. Single source of truth for the path rule so that the
/// creation site ([`make_subagent_cwd`]) and the cleanup site (the history
/// guard) can never drift out of sync.
pub(crate) fn subagent_cwd_path(base: &Path, task_id: &str) -> PathBuf {
    base.join(format!("subagent-cwd-{task_id}"))
}

/// Build a default scratch workspace path for a sub-agent that opted out
/// of `inherit.cwd`. The directory is created on demand. Returns `None`
/// if the directory cannot be created (caller should fall back to
/// inheriting cwd in that case).
pub(crate) fn make_subagent_cwd(base: &Path, task_id: &str) -> Option<PathBuf> {
    let dir = subagent_cwd_path(base, task_id);
    std::fs::create_dir_all(&dir).ok().map(|_| dir)
}

/// Build the per-subagent memory file path next to the parent's history
/// file. Used by `inherit.memory == false`.
pub(crate) fn make_subagent_memory_path(base_history: &Path, task_id: &str) -> PathBuf {
    let parent = base_history.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!("agent_memory.subagent-{task_id}.jsonl"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subagent_wrap_up_request_is_consumed_once() {
        let signal = Arc::new(AtomicBool::new(true));
        let (first, second) = SUBAGENT_WRAP_UP_SIGNAL.sync_scope(signal, || {
            (
                take_subagent_wrap_up_request(),
                take_subagent_wrap_up_request(),
            )
        });

        assert!(first);
        assert!(!second);
    }

    #[test]
    fn model_request_deadline_is_subagent_only_and_shorter_for_wrap_up() {
        assert!(subagent_model_request_deadline(false, "build").is_none());
        assert!(subagent_model_request_deadline(false, "audit").is_none());

        let before = Instant::now();
        let (normal, wrap_up, audit_normal, audit_wrap_up, fast_normal, fast_wrap_up) =
            SUBAGENT_DEPTH.sync_scope(1, || {
                (
                    subagent_model_request_deadline(false, "build"),
                    subagent_model_request_deadline(true, "build"),
                    subagent_model_request_deadline(false, "audit"),
                    subagent_model_request_deadline(true, "audit"),
                    subagent_model_request_deadline(false, "audit-fast"),
                    subagent_model_request_deadline(true, "audit-fast"),
                )
            });
        let normal = normal.expect("subagent request should have a deadline");
        let wrap_up = wrap_up.expect("subagent wrap-up request should have a deadline");
        let audit_normal = audit_normal.expect("audit request should have a deadline");
        let audit_wrap_up = audit_wrap_up.expect("audit wrap-up request should have a deadline");
        let fast_normal = fast_normal.expect("fast audit request should have a deadline");
        let fast_wrap_up = fast_wrap_up.expect("fast audit wrap-up request should have a deadline");

        assert!(normal > wrap_up);
        assert!(wrap_up > Instant::now());
        assert!(audit_normal > normal + Duration::from_secs(60));
        assert!(audit_normal > audit_wrap_up);
        assert!(audit_wrap_up > wrap_up + Duration::from_secs(60));

        use crate::ai::driver::commands::audit::{
            AUDIT_SUBAGENT_HARD_TIMEOUT, AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME,
            FAST_AUDIT_SUBAGENT_HARD_TIMEOUT, FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME,
        };
        let budget_secs = |deadline: Instant| deadline.saturating_duration_since(before).as_secs();
        assert_eq!(budget_secs(normal), SUBAGENT_MODEL_REQUEST_BUDGET.as_secs());
        assert_eq!(
            budget_secs(wrap_up),
            SUBAGENT_WRAP_UP_REQUEST_BUDGET.as_secs()
        );
        // Audit budgets must fit inside the parent wait window and stop before the
        // foreground wraps up or hard-cuts the child.
        assert_eq!(
            budget_secs(audit_normal),
            (AUDIT_SUBAGENT_HARD_TIMEOUT - AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME).as_secs()
        );
        assert_eq!(
            budget_secs(audit_wrap_up),
            (AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME - AUDIT_HANDOFF_MARGIN).as_secs()
        );
        assert_eq!(
            budget_secs(fast_normal),
            (FAST_AUDIT_SUBAGENT_HARD_TIMEOUT - FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME).as_secs()
        );
        assert_eq!(
            budget_secs(fast_wrap_up),
            (FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME - AUDIT_HANDOFF_MARGIN).as_secs()
        );
        assert!(audit_wrap_up <= before + AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME);
        assert!(fast_wrap_up <= before + FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME);
        assert!(fast_normal <= before + FAST_AUDIT_SUBAGENT_HARD_TIMEOUT);
        assert!(audit_normal <= before + AUDIT_SUBAGENT_HARD_TIMEOUT);
    }

    #[test]
    fn override_memory_path_is_none_outside_scope() {
        assert!(override_memory_path().is_none());
    }

    #[test]
    fn terminal_output_is_disabled_only_inside_suppressed_scope() {
        assert!(terminal_output_enabled());
        let enabled = SUPPRESS_TERMINAL_OUTPUT.sync_scope(true, terminal_output_enabled);
        assert!(!enabled);
        assert!(terminal_output_enabled());
    }

    #[test]
    fn subagent_progress_keeps_saved_plan_while_phase_changes() {
        let slot = new_subagent_progress_slot();
        let rendered = SUBAGENT_PHASE.sync_scope(slot.clone(), || {
            publish_subagent_checkpoint_summary(
                "working_checkpoint: inspect the task path",
                "Saved task plan",
            );
            publish_subagent_phase("calling model");
            subagent_progress_snapshot(&slot)
        });

        let rendered = rendered.expect("progress snapshot");
        assert!(rendered.starts_with("calling model · plan: inspect the task path"));
        assert!(rendered.contains("elapsed "));
        assert!(rendered.contains("last activity "));
        assert!(
            !rendered.contains("Saved task plan"),
            "status lines omit excerpts"
        );
    }

    #[test]
    fn checkpoint_revision_advances_only_when_published() {
        let slot = new_subagent_progress_slot();
        SUBAGENT_PHASE.sync_scope(slot.clone(), || {
            {
                let mut progress = slot.lock().unwrap();
                progress.started_at = Instant::now() - SUBAGENT_CHECKPOINT_INTERVAL;
            }
            publish_subagent_activity_to_slot(&slot, "working", "reading a file");
            assert!(take_subagent_checkpoint_due_reminder());
            let before = subagent_progress_state_snapshot(&slot).unwrap();
            assert!(before.checkpoint_due);
            assert_eq!(before.checkpoint_revision, 0);

            publish_subagent_checkpoint_summary(
                "saved plan",
                "Confirmed the saved checkpoint path.",
            );
            let first = subagent_progress_state_snapshot(&slot).unwrap();
            assert_eq!(first.checkpoint_revision, 1);
            assert!(!first.checkpoint_due);
            assert_eq!(
                first.checkpoint_excerpt.as_deref(),
                Some("Confirmed the saved checkpoint path.")
            );

            publish_subagent_activity_to_slot(&slot, "working", "editing a file");
            let activity = subagent_progress_state_snapshot(&slot).unwrap();
            assert!(activity.sequence > first.sequence);
            assert_eq!(activity.checkpoint_revision, 1);
            publish_subagent_checkpoint_summary("saved plan", "The edit is ready to verify.");
            assert_eq!(
                subagent_progress_state_snapshot(&slot)
                    .unwrap()
                    .checkpoint_revision,
                2
            );
        });
    }

    #[test]
    fn completed_messages_are_partial_evidence_not_checkpoints() {
        let slot = new_subagent_progress_slot();
        append_subagent_completed_message_to_slot(&slot, "first finding");
        append_subagent_completed_message_to_slot(&slot, "later acknowledgment");
        publish_subagent_checkpoint_to_slot(&slot, "Saved finding", "checkpoint body");

        let payload = subagent_partial_evidence_payload(&slot).unwrap();
        assert!(payload.contains("[Subagent message 1/2]\nfirst finding"));
        assert!(payload.contains("[Subagent message 2/2]\nlater acknowledgment"));
        assert!(payload.contains("Saved checkpoint excerpt (partial result):\ncheckpoint body"));
        assert_eq!(
            subagent_progress_state_snapshot(&slot)
                .unwrap()
                .checkpoint_revision,
            1
        );
    }

    #[test]
    fn completed_message_retention_is_bounded_and_marks_omissions() {
        let slot = new_subagent_progress_slot();
        for index in 0..(SUBAGENT_COMPLETED_MESSAGE_CAPACITY + 3) {
            append_subagent_completed_message_to_slot(&slot, &format!("finding-{index}"));
        }
        append_subagent_completed_message_to_slot(
            &slot,
            &"x".repeat(SUBAGENT_COMPLETED_MESSAGE_MAX_CHARS + 100),
        );

        let guard = slot.lock().unwrap();
        assert_eq!(
            guard.completed_messages.len(),
            SUBAGENT_COMPLETED_MESSAGE_CAPACITY
        );
        assert_eq!(guard.completed_messages_omitted, 4);
        assert!(
            guard
                .completed_messages
                .iter()
                .all(|message| message.chars().count() <= SUBAGENT_COMPLETED_MESSAGE_MAX_CHARS)
        );
        drop(guard);

        let payload = subagent_partial_evidence_payload(&slot).unwrap();
        assert!(payload.contains("Earlier completed messages omitted: 4"));
        assert!(!payload.contains("finding-0"));
        assert!(payload.contains("finding-9"));
        assert!(payload.contains(SUBAGENT_COMPLETED_MESSAGE_TRUNCATED_MARKER));
    }

    #[test]
    fn checkpoint_excerpt_is_bounded_and_sanitized() {
        let exact = "界".repeat(SUBAGENT_CHECKPOINT_EXCERPT_MAX_CHARS);
        assert_eq!(bounded_checkpoint_excerpt(&exact), exact);
        for body in [
            "界".repeat(SUBAGENT_CHECKPOINT_EXCERPT_MAX_CHARS + 1),
            (0..20).map(|index| format!("line {index}\n")).collect(),
        ] {
            let excerpt = bounded_checkpoint_excerpt(&body);
            assert!(excerpt.chars().count() <= SUBAGENT_CHECKPOINT_EXCERPT_MAX_CHARS);
            assert!(excerpt.lines().count() <= SUBAGENT_CHECKPOINT_EXCERPT_MAX_LINES);
            assert!(excerpt.ends_with("… [truncated]"));
        }
        assert_eq!(
            bounded_checkpoint_excerpt("first\n\u{1b}[31m\u{7}\rsecond"),
            "first\n [31m  second"
        );

        let mut snapshot = SubagentProgress::new("working").snapshot(Instant::now());
        snapshot.checkpoint_excerpt = Some("x".repeat(2_000));
        let rendered = snapshot.display();
        assert!(rendered.contains(
            "\n  Assistant-authored progress (partial checkpoint excerpt; unverified):\n    "
        ));
        assert!(rendered.ends_with("… [truncated]"));
    }

    #[test]
    fn old_progress_snapshot_json_defaults_checkpoint_fields() {
        let snapshot: SubagentProgressSnapshot = serde_json::from_value(serde_json::json!({
            "version": 1,
            "task_id": "older-task",
            "phase": "working",
            "checkpoint_summary": "saved summary",
            "elapsed_ms": 12_000,
            "stale_for_ms": 3_000,
            "checkpoint_due": false,
            "sequence": 1,
            "timeline": [{ "sequence": 1, "kind": "phase", "elapsed_ms": 0, "summary": "working" }]
        }))
        .unwrap();
        assert_eq!(snapshot.checkpoint_excerpt, None);
        assert_eq!(snapshot.checkpoint_revision, 0);
        assert_eq!(snapshot.elapsed, Duration::from_secs(12));
        assert_eq!(snapshot.stale_for, Duration::from_secs(3));
        assert_eq!(snapshot.timeline[0].kind, SubagentProgressEventKind::Phase);
    }

    #[test]
    fn subagent_progress_timeline_is_bounded_and_keeps_latest_events() {
        let mut progress = SubagentProgress::new("starting");
        let start = progress.started_at;
        for index in 0..20 {
            progress.push_event(
                SubagentProgressEventKind::Phase,
                format!("phase-{index}"),
                start + Duration::from_secs(index + 1),
            );
        }

        let snapshot = progress.snapshot(start + Duration::from_secs(21));
        assert_eq!(snapshot.timeline.len(), SUBAGENT_PROGRESS_TIMELINE_CAPACITY);
        assert_eq!(snapshot.timeline.first().unwrap().summary, "phase-8");
        assert_eq!(snapshot.timeline.last().unwrap().summary, "phase-19");
    }

    #[tokio::test]
    async fn published_subagent_result_keeps_parent_payload_and_raw_final_separate() {
        let slot: SubagentResultSlot = Arc::new(Mutex::new(SubagentResult::default()));
        SUBAGENT_RESULT_SLOT
            .scope(slot.clone(), async {
                publish_subagent_result(
                    "[Subagent tool evidence]\nread_file(...)\n\n[Subagent final answer]\n{\"ok\":true}",
                    "{\"ok\":true}",
                )
                .await;
            })
            .await;

        let result = slot.lock().await.clone();
        assert!(
            result
                .parent_payload
                .starts_with("[Subagent tool evidence]")
        );
        assert_eq!(result.final_assistant_text, "{\"ok\":true}");
    }

    #[test]
    fn override_memory_path_returns_value_inside_scope() {
        let want = PathBuf::from("/tmp/agent_memory.subagent-test.jsonl");
        let got = SUBAGENT_MEMORY_PATH.sync_scope(want.clone(), || override_memory_path());
        assert_eq!(got, Some(want));
    }

    #[test]
    fn override_memory_path_falls_back_to_persona_scope() {
        let want = PathBuf::from("/tmp/agent_memory.persona-test.jsonl");
        let got = PERSONA_MEMORY_PATH.sync_scope(want.clone(), || override_memory_path());
        assert_eq!(got, Some(want));
    }

    #[test]
    fn effective_cwd_falls_back_to_process_cwd() {
        let process_cwd = std::env::current_dir().unwrap();
        let got = effective_cwd().unwrap();
        assert_eq!(got, process_cwd);
    }

    #[test]
    fn effective_cwd_honours_subagent_override() {
        let want = std::env::temp_dir();
        let got = SUBAGENT_CWD.sync_scope(want.clone(), || effective_cwd().unwrap());
        assert_eq!(got, want);
    }

    #[test]
    fn make_subagent_memory_path_lands_next_to_parent_history() {
        let parent = PathBuf::from("/tmp/sessions/session-foo.jsonl");
        let got = make_subagent_memory_path(&parent, "abc123");
        assert_eq!(
            got,
            PathBuf::from("/tmp/sessions/agent_memory.subagent-abc123.jsonl")
        );
    }

    #[test]
    fn make_subagent_memory_path_handles_root_history() {
        let parent = PathBuf::from("session.jsonl");
        let got = make_subagent_memory_path(&parent, "abc");
        assert_eq!(got, PathBuf::from("agent_memory.subagent-abc.jsonl"));
    }

    #[test]
    fn make_subagent_cwd_creates_scoped_directory() {
        let base = std::env::temp_dir().join(format!(
            "rust_tools_runtime_ctx_test_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let got = make_subagent_cwd(&base, "tid").unwrap();
        assert!(got.is_dir());
        assert!(got.starts_with(&base));
        assert!(got.ends_with("subagent-cwd-tid"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn is_resume_turn_defaults_false_outside_scope() {
        assert!(!is_resume_turn());
    }

    #[test]
    fn is_resume_turn_true_inside_scope() {
        let got = IS_RESUME_TURN.sync_scope(true, || is_resume_turn());
        assert!(got);
    }

    #[test]
    fn add_dir_context_isolation_inheritance_and_thread_fallback() {
        let make_context = |directory: &str| {
            let mut app = crate::ai::driver::tests::test_app("build");
            app.cli.add_dirs = vec![PathBuf::from(directory)];
            DriverContext::new(
                app,
                Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new())),
                Arc::new(Vec::new()),
                Arc::new(Vec::new()),
            )
        };
        let first = make_context("/projects/first");
        let second = make_context("/projects/second");
        assert!(additional_write_roots().is_empty());
        DRIVER_CTX.sync_scope(first.clone(), || {
            assert_eq!(additional_write_roots(), [PathBuf::from("/projects/first")]);
            SUBAGENT_CWD.sync_scope(PathBuf::from("/scratch/child"), || {
                assert_eq!(additional_write_roots(), [PathBuf::from("/projects/first")]);
            });
            DRIVER_CTX.sync_scope(second.clone(), || {
                assert_eq!(
                    additional_write_roots(),
                    [PathBuf::from("/projects/second")]
                );
            });
            let child = DriverContext::new(
                first.app_proto.clone(),
                first.mcp_client.clone(),
                first.skill_manifests.clone(),
                first.agent_manifests.clone(),
            );
            DRIVER_CTX.sync_scope(child, || {
                assert_eq!(additional_write_roots(), [PathBuf::from("/projects/first")]);
            });
        });
        std::thread::scope(|scope| {
            for (context, expected) in [(first, "/projects/first"), (second, "/projects/second")] {
                scope.spawn(move || {
                    let fallback = DriverCtxThreadFallback::install(Some(context));
                    assert_eq!(additional_write_roots(), [PathBuf::from(expected)]);
                    drop(fallback);
                    assert!(additional_write_roots().is_empty());
                });
            }
        });
        assert!(additional_write_roots().is_empty());
    }

    #[test]
    fn try_current_falls_back_to_thread_installed_ctx_on_raw_threads() {
        // Regression: parallel read-only batches run on raw OS threads via `std::thread::scope`, where the tokio
        // task-local `DRIVER_CTX` does not exist (batched parallel search_overflow once
        // hard-failed because of this). After a batch thread installs the `DriverCtxThreadFallback`,
        // `try_current()` must still resolve the context; the fallback is restored automatically on thread exit,
        // and nothing leaks between threads.
        let ctx = DriverContext::new(
            crate::ai::driver::tests::test_app("build"),
            Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        assert!(try_current().is_none(), "测试线程默认无 DRIVER_CTX");

        std::thread::scope(|scope| {
            scope.spawn({
                let ctx = Arc::clone(&ctx);
                move || {
                    assert!(try_current().is_none(), "原始线程上默认无 DRIVER_CTX");
                    let guard = DriverCtxThreadFallback::install(Some(ctx));
                    assert!(
                        try_current().is_some(),
                        "安装回退后 try_current() 必须能解析上下文"
                    );
                    drop(guard);
                    assert!(try_current().is_none(), "guard drop 后恢复无上下文");
                }
            });
            scope.spawn(move || {
                // Concurrent threads do not affect each other: the fallback is thread-local.
                assert!(try_current().is_none());
            });
        });

        assert!(try_current().is_none(), "线程退出后回退不泄漏到测试线程");
    }
}
