//! Serve-mode HTTP request/response types, shared state, and helpers used by
//! the route modules (see `mod.rs`).

#[cfg(feature = "serve")]
use super::*;
#[cfg(feature = "serve")]
use base64::Engine as _;
use serde::{Deserialize, Serialize};
#[cfg(feature = "serve")]
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
#[cfg(feature = "serve")]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "serve")]
use tokio::sync::{broadcast, watch};

pub(crate) const DEFAULT_BIND: &str = "127.0.0.1:8080";

#[derive(Debug, Clone)]
#[cfg(feature = "serve")]
pub(crate) struct ServeState {
    pub(crate) history_file: PathBuf,
    pub(crate) token: String,
    /// Daemon defaults apply to all sessions; session commands never mutate this set.
    pub(crate) default_add_dirs: Arc<Vec<PathBuf>>,
    /// Session id -> per-session virtual working directory (serve-chat
    /// `/cd`). The daemon keeps a single real process cwd, but every session's
    /// turn child is spawned with `.current_dir()` set to its own entry here,
    /// so relative paths in all tools, MCP children and the system prompt
    /// resolve per session. An absent entry means "the daemon's own cwd".
    pub(crate) cwds: Arc<std::sync::Mutex<HashMap<String, SessionCwd>>>,
    /// Sidebar organization only; independent of runtime context and grants.
    pub(crate) groups: Arc<std::sync::Mutex<super::session_groups::SessionGroups>>,
    /// Per-session async mutex: at most one turn writer per session.
    pub(crate) locks: Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>,
    /// Session id -> pid of the running turn child, for
    /// `POST /sessions/{id}/interrupt`. `locks` allows at most one live entry
    /// per session; the entry is removed when the child is reaped.
    pub(crate) active_turns: Arc<std::sync::Mutex<HashMap<String, u32>>>,
    /// Durable mirror of `active_turns`. A restarted daemon reads it to adopt
    /// turn children that outlived the previous daemon. `None` disables
    /// persistence, which tests and embedded servers use.
    pub(crate) active_turns_file: Option<PathBuf>,
    /// Session ids in `active_turns` that came from that durable file rather
    /// than a child spawned by this daemon. They have no local event stream or
    /// confirmation pipe, so clients treat them as remote but may still stop
    /// them through `/interrupt`.
    pub(crate) adopted_turns: Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
    /// Session id -> the running turn's confirmation channel, for
    /// `GET`/`POST /sessions/{id}/confirm`. Registered before the turn can ask
    /// anything and removed when its child is reaped, so a question never
    /// outlives the process that asked it.
    pub(crate) confirms: Arc<std::sync::Mutex<HashMap<String, Arc<std::sync::Mutex<ConfirmSlot>>>>>,
    /// Per-session live event log for reconnects: retained with sequence
    /// numbers so a page that lost its stream can replay progress, including a
    /// pending native or confirmation request.
    pub(crate) events: Arc<SessionEventBus>,
    /// Session id -> the one browser client that currently has the session
    /// open. Heartbeats renew the claim until release or expiry; read-only
    /// event followers do not need this browser open slot.
    pub(crate) open_sessions: Arc<std::sync::Mutex<HashMap<String, OpenSession>>>,
}

#[cfg(feature = "serve")]
#[derive(Debug)]
pub(crate) struct OpenSession {
    pub(crate) owner: String,
    pub(crate) expires_at: std::time::Instant,
    pub(crate) _lease: aios_kernel::flock::SessionOpenLease,
}

const OPEN_SESSION_TTL: std::time::Duration = std::time::Duration::from_secs(300);

/// Claim the single browser open slot for `session_id`. The same client may
/// renew (reload, reconnect) by presenting the same token; a different client
/// is rejected while the first still holds the slot. A claim that stops
/// heartbeating expires after [`OPEN_SESSION_TTL`].
#[cfg(feature = "serve")]
pub(crate) fn claim_web_session(
    state: &ServeState,
    session_id: &str,
    client: &str,
) -> Result<(), String> {
    let mut sessions = state
        .open_sessions
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let now = std::time::Instant::now();
    if let Some(entry) = sessions.get_mut(session_id) {
        if entry.expires_at > now {
            if entry.owner == client {
                entry.expires_at = now + OPEN_SESSION_TTL;
                return Ok(());
            }
            return Err(format!(
                "session '{session_id}' is already open in another terminal or browser"
            ));
        }
        sessions.remove(session_id);
    }
    let history_file =
        crate::ai::history::SessionStore::new(&state.history_file).session_history_file(session_id);
    let lease =
        aios_kernel::flock::SessionOpenLease::acquire_for_history(&history_file, session_id)
            .map_err(|err| err.to_string())?
            .ok_or_else(|| {
                format!("session '{session_id}' history is not a shared SQLite database")
            })?;
    sessions.insert(
        session_id.to_string(),
        OpenSession {
            owner: client.to_string(),
            expires_at: now + OPEN_SESSION_TTL,
            _lease: lease,
        },
    );
    Ok(())
}

#[cfg(feature = "serve")]
pub(crate) fn heartbeat_web_session(
    state: &ServeState,
    session_id: &str,
    client: &str,
) -> Result<(), String> {
    let mut sessions = state
        .open_sessions
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match sessions.get_mut(session_id) {
        Some(entry) if entry.owner == client => {
            entry.expires_at = std::time::Instant::now() + OPEN_SESSION_TTL;
            Ok(())
        }
        Some(_) => Err(format!(
            "session '{session_id}' is already open in another terminal or browser"
        )),
        None => Err(format!("session '{session_id}' is not open")),
    }
}

#[cfg(feature = "serve")]
pub(crate) fn release_web_session(state: &ServeState, session_id: &str, client: &str) {
    let mut sessions = state
        .open_sessions
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let owned = sessions
        .get(session_id)
        .is_some_and(|entry| entry.owner == client);
    if owned {
        sessions.remove(session_id);
    }
}

/// One retained SSE event from a running turn.
#[cfg(feature = "serve")]
#[derive(Debug, Clone)]
pub(crate) struct EventRecord {
    pub(crate) seq: u64,
    pub(crate) event: String,
    pub(crate) data: String,
    /// Publication time, used to age live task counters when the record is
    /// replayed to a client that attached later.
    pub(crate) created_at: std::time::Instant,
}

/// Bounded per-session event logs plus metadata invalidations that outlive one turn.
#[cfg(feature = "serve")]
pub(crate) struct SessionEventBus {
    logs: std::sync::Mutex<HashMap<String, Arc<SessionEventLog>>>,
    metadata: broadcast::Sender<String>,
}

#[cfg(feature = "serve")]
impl Default for SessionEventBus {
    fn default() -> Self {
        Self {
            logs: Default::default(),
            metadata: broadcast::channel(64).0,
        }
    }
}

#[cfg(feature = "serve")]
impl std::fmt::Debug for SessionEventBus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionEventBus").finish_non_exhaustive()
    }
}

#[cfg(feature = "serve")]
pub(crate) struct SessionEventLog {
    next_seq: AtomicU64,
    events: std::sync::Mutex<VecDeque<EventRecord>>,
    /// The original prompt stays bound to this turn when its event is evicted.
    user_message_id: std::sync::OnceLock<i64>,
    /// The proxy backend stays available even if its initial event is evicted.
    proxy_backend: std::sync::OnceLock<BackendId>,
    /// Task metadata survives byte-budget eviction; bodies use explicit replay previews.
    task_reports: std::sync::Mutex<VecDeque<EventRecord>>,
    bytes: AtomicUsize,
    running: AtomicBool,
    /// Change version, bumped by every `publish` and `finish`. A follower
    /// subscribes before taking its snapshot, so a change landing between
    /// the snapshot and the wait is still reported.
    changes: watch::Sender<u64>,
}

#[cfg(feature = "serve")]
impl Default for SessionEventLog {
    fn default() -> Self {
        Self {
            next_seq: AtomicU64::new(0),
            events: std::sync::Mutex::new(VecDeque::new()),
            user_message_id: std::sync::OnceLock::new(),
            proxy_backend: std::sync::OnceLock::new(),
            task_reports: std::sync::Mutex::new(VecDeque::new()),
            bytes: AtomicUsize::new(0),
            running: AtomicBool::new(true),
            changes: watch::channel(0).0,
        }
    }
}

#[cfg(feature = "serve")]
const MAX_EVENT_RECORDS: usize = 2000;
#[cfg(feature = "serve")]
pub(super) const MAX_EVENT_BYTES: usize = 1 << 20;
#[cfg(feature = "serve")]
const TASK_REPLAY_OUTPUT_BYTES: usize = 2000;
/// How long a follower waits for the log's change signal before re-reading
/// the log anyway. The signal carries a version, so this only bounds the
/// staleness of a signal that is ever left unbumped by a mutation.
#[cfg(feature = "serve")]
pub(crate) const CHANGE_BACKSTOP: std::time::Duration = std::time::Duration::from_secs(2);

#[cfg(feature = "serve")]
fn task_report_replay_preview(event: &str, data: &str) -> Option<String> {
    if !matches!(event, "tool" | "subagent_progress") {
        return None;
    }
    // Producers serialize the key literally, so a payload without these bytes
    // cannot carry a report; skip parsing the (possibly huge) body.
    if !data.contains("task_report") {
        return None;
    }
    let mut value: serde_json::Value = serde_json::from_str(data).ok()?;
    // Read the report from the borrowed tree and cut the output down in
    // place: neither is copied in full before being truncated.
    let mut report: crate::ai::tools::task_tools::TaskReport =
        Deserialize::deserialize(value.get("task_report")?).ok()?;
    if !report.supported() {
        return None;
    }
    report.truncate_outputs(TASK_REPLAY_OUTPUT_BYTES);
    if let Some(serde_json::Value::String(output)) = value.get_mut("output")
        && output.len() > TASK_REPLAY_OUTPUT_BYTES
    {
        let mut end = TASK_REPLAY_OUTPUT_BYTES;
        while !output.is_char_boundary(end) {
            end -= 1;
        }
        output.truncate(end);
        value["output_truncated"] = serde_json::json!(true);
    }
    let payload = ReplayPayload {
        fields: value.as_object()?,
        report: &report,
    };
    // The truncated report is written straight into the payload rather than
    // rebuilt as a `Value` tree and serialized from there.
    Some(serde_json::to_string(&payload).ok()?)
}

/// A replayed payload: every field keeps its position and value except
/// `task_report`, which is written from the truncated report.
#[cfg(feature = "serve")]
struct ReplayPayload<'a> {
    fields: &'a serde_json::Map<String, serde_json::Value>,
    report: &'a crate::ai::tools::task_tools::TaskReport,
}

#[cfg(feature = "serve")]
impl Serialize for ReplayPayload<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap as _;
        let mut map = serializer.serialize_map(Some(self.fields.len()))?;
        for (key, value) in self.fields {
            if key == "task_report" {
                map.serialize_entry(key, self.report)?;
            } else {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}

#[cfg(feature = "serve")]
impl SessionEventBus {
    /// Invalidate a session title after its durable metadata commit. Receivers
    /// re-read `/sessions`; the event deliberately carries no title text.
    pub(crate) fn publish_session_title(&self, session: &str) {
        let _ = self.metadata.send(session.to_string());
    }

    pub(crate) fn subscribe_session_metadata(&self) -> broadcast::Receiver<String> {
        self.metadata.subscribe()
    }

    /// Start a fresh log for a turn, replacing any previous finished log.
    pub(crate) fn begin(&self, session: &str) -> Arc<SessionEventLog> {
        let log = Arc::new(SessionEventLog::default());
        if let Ok(mut logs) = self.logs.lock() {
            if let Some(previous) = logs.insert(session.to_string(), Arc::clone(&log)) {
                previous.finish();
            }
        }
        log
    }

    /// Test-only convenience: production forwarders hold their turn's log.
    #[cfg(test)]
    pub(crate) fn publish(&self, session: &str, event: &str, data: &str) {
        if let Some(log) = self.log(session) {
            log.publish(event, data);
        }
    }

    /// Test-only convenience: production forwarders finish their turn's log.
    #[cfg(test)]
    pub(crate) fn finish(&self, session: &str) {
        if let Some(log) = self.log(session) {
            log.finish();
        }
    }

    /// Retained events after `after`, the running flag, the log to follow, and
    /// a change receiver created before the snapshot was read. `None` means
    /// this session has no live turn to attach to.
    pub(crate) fn snapshot(
        &self,
        session: &str,
        after: u64,
    ) -> Option<(
        Vec<EventRecord>,
        bool,
        Arc<SessionEventLog>,
        watch::Receiver<u64>,
    )> {
        let log = self.log(session)?;
        let changes = log.subscribe();
        let (events, running) = log.since(after);
        Some((events, running, log, changes))
    }

    fn log(&self, session: &str) -> Option<Arc<SessionEventLog>> {
        self.logs.lock().ok()?.get(session).cloned()
    }
}

/// Records after `after` in one log deque. Records are appended with rising
/// sequence numbers, so the unconsumed ones are a suffix: locate where it
/// starts instead of scanning every retained record on each poll.
#[cfg(feature = "serve")]
fn records_after(
    records: &VecDeque<EventRecord>,
    after: u64,
) -> impl Iterator<Item = &EventRecord> {
    let consumed = records.partition_point(|record| record.seq <= after);
    records.iter().skip(consumed)
}

#[cfg(feature = "serve")]
impl SessionEventLog {
    pub(super) fn record_user_message_id(&self, id: i64) {
        let _ = self.user_message_id.set(id);
    }

    pub(super) fn user_message_id(&self) -> Option<i64> {
        self.user_message_id.get().copied()
    }

    pub(super) fn record_proxy_backend(&self, backend: BackendId) -> bool {
        self.proxy_backend.set(backend).is_ok()
    }

    pub(super) fn proxy_backend(&self) -> Option<BackendId> {
        self.proxy_backend.get().copied()
    }

    /// Append one event to this log. A turn's forwarder holds the log returned
    /// by [`SessionEventBus::begin`], so a later turn replacing the session
    /// entry cannot redirect or finish this turn's records.
    pub(crate) fn publish(&self, event: &str, data: &str) {
        let event = event.to_string();
        let data = data.to_string();
        let size = data.len();
        let preview = task_report_replay_preview(&event, &data);
        let created_at = std::time::Instant::now();
        if let Ok(mut events) = self.events.lock() {
            // Assign the sequence under the lock: the deque is then ordered by
            // sequence, which is what `since` relies on to find a cursor.
            let seq = self.next_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let record = EventRecord { seq, event, data, created_at };
            if let Some(data) = preview {
                if let Ok(mut reports) = self.task_reports.lock() {
                    reports.push_back(EventRecord {
                        seq,
                        event: record.event.clone(),
                        data,
                        created_at,
                    });
                    while reports.len() > MAX_EVENT_RECORDS {
                        reports.pop_front();
                    }
                }
            }
            events.push_back(record);
            self.bytes.fetch_add(size, Ordering::Relaxed);
            while events.len() > MAX_EVENT_RECORDS
                || (self.bytes.load(Ordering::Relaxed) > MAX_EVENT_BYTES && events.len() > 1)
            {
                let Some(old) = events.pop_front() else { break };
                self.bytes.fetch_sub(old.data.len(), Ordering::Relaxed);
            }
        }
        self.changes.send_modify(|version| *version += 1);
    }

    pub(crate) fn finish(&self) {
        self.running.store(false, Ordering::Relaxed);
        self.changes.send_modify(|version| *version += 1);
    }

    pub(crate) fn since(&self, after: u64) -> (Vec<EventRecord>, bool) {
        // A cursor from a previous turn can exceed this turn's sequence (each
        // log restarts at 1). Treat it as stale instead of silently skipping
        // every event of the new turn.
        let latest = self.next_seq.load(Ordering::Relaxed);
        let after = if after > latest { 0 } else { after };
        let mut events: Vec<EventRecord> = self
            .events
            .lock()
            .map(|events| records_after(&events, after).cloned().collect())
            .unwrap_or_default();
        if let Ok(reports) = self.task_reports.lock() {
            let mut previews = records_after(&reports, after).peekable();
            // A retained complete payload wins over its preview, so a preview
            // whose ordinary record was just cloned is skipped rather than
            // cloned only for a dedup pass to drop it.
            if previews.peek().is_some() {
                let retained: HashSet<u64> = events.iter().map(|record| record.seq).collect();
                events.extend(
                    previews
                        .filter(|record| !retained.contains(&record.seq))
                        .cloned(),
                );
            }
        }
        // Ordinary records are first, so a retained complete payload wins over its preview.
        events.sort_by_key(|record| record.seq);
        events.dedup_by_key(|record| record.seq);
        (events, self.running.load(Ordering::Relaxed))
    }

    /// Register interest in this log's changes. Create the receiver before
    /// reading a snapshot: it reports every change made after this call, so a
    /// change landing between the snapshot and the wait is never lost.
    pub(crate) fn subscribe(&self) -> watch::Receiver<u64> {
        self.changes.subscribe()
    }

    /// Wait for the next change reported to `changes`, a receiver from
    /// [`Self::subscribe`]. The wait is bounded so a follower still re-reads
    /// the log if a signal is ever missed.
    pub(crate) async fn changed(changes: &mut watch::Receiver<u64>) {
        let _ = tokio::time::timeout(CHANGE_BACKSTOP, changes.changed()).await;
    }
}

#[cfg(feature = "serve")]
impl EventRecord {
    pub(crate) fn into_event(mut self) -> Event {
        // Whole seconds only: a record served while still live stays
        // byte-identical, and the client keeps aging the remainder from its
        // own receipt time.
        let age = std::time::Duration::from_secs(self.created_at.elapsed().as_secs());
        age_replayed_task_report(&mut self.data, age);
        Event::default()
            .id(self.seq.to_string())
            .event(self.event)
            .data(self.data)
    }
}

/// Age the live counters of a replayed task report by the record's own age.
///
/// A task report is sampled when its event is published, so a running task's
/// elapsed time and its "last activity" age are exact only at that moment.
/// The activity age is near zero in the sample because publication follows the
/// activity itself. A client attaching later (a reloaded page replays from
/// sequence 0) would restart both counters from those sampled values; adding
/// the record's age resumes them instead. Only running tasks age: a finished
/// task's elapsed time is final.
#[cfg(feature = "serve")]
fn age_replayed_task_report(data: &mut String, age: std::time::Duration) {
    let age_ms = age.as_millis().min(u64::MAX as u128) as u64;
    // Producers serialize the key literally; skip parsing payloads without it.
    if age_ms == 0 || !data.contains("task_report") {
        return;
    }
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(data) else {
        return;
    };
    let Some(tasks) = value
        .get_mut("task_report")
        .and_then(|report| report.get_mut("tasks"))
        .and_then(serde_json::Value::as_array_mut)
    else {
        return;
    };
    let mut changed = false;
    for task in tasks {
        if task.get("active").and_then(serde_json::Value::as_bool) != Some(true) {
            continue;
        }
        if let Some(elapsed) = task.get("elapsed_ms").and_then(serde_json::Value::as_u64) {
            task["elapsed_ms"] = elapsed.saturating_add(age_ms).into();
            changed = true;
        }
        if let Some(progress) = task.get_mut("progress").and_then(serde_json::Value::as_object_mut)
            && let Some(stale) = progress
                .get("stale_for_ms")
                .and_then(serde_json::Value::as_u64)
        {
            progress.insert("stale_for_ms".into(), stale.saturating_add(age_ms).into());
            changed = true;
        }
    }
    if changed {
        *data = value.to_string();
    }
}

/// Per-session `/cd` state: the session's current directory and the one it
/// switched from (for `/cd -`), mirroring the local REPL's process-global
/// pair one level up.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg(feature = "serve")]
pub(crate) struct SessionCwd {
    pub(crate) current: PathBuf,
    pub(crate) previous: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
pub(crate) struct Healthz {
    pub(crate) ok: bool,
    pub(crate) version: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct SessionItem {
    pub(crate) id: String,
    pub(crate) size_bytes: u64,
    pub(crate) summary: Option<String>,
    pub(crate) first_user_prompt: Option<String>,
    pub(crate) marked: bool,
    /// Formal archive flag (`/archive`). Clients hide these from the default
    /// listing and expose them through a dedicated archive view.
    pub(crate) archived: bool,
    pub(crate) group_id: Option<String>,
    /// The session's virtual working directory (`/cd`), or the daemon's own
    /// directory when the session never switched. The web UI shows it in the
    /// session bar so a new session's default directory is visible.
    pub(crate) cwd: String,
    /// Live turn or parked-work ownership sampled independently of persisted history.
    pub(crate) activity: SessionActivity,
    /// The question this session's turn child is blocked on, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) waiting: Option<SessionWaiting>,
    /// First line of that question, capped for a sidebar tooltip.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) waiting_prompt: Option<String>,
}

/// The kind of question a session's turn child is blocked on. Sampled from the
/// daemon's live confirm slot, which is also what the answer path writes to, so
/// a parked session can be flagged in the client's session list without
/// touching history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SessionWaiting {
    /// A yes/no gate answered by allow/deny.
    Confirm,
    /// A free-text question answered through the input field.
    Input,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SessionActivity {
    Idle,
    Running,
    Unknown,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SessionActivityReq {
    pub(crate) ids: Vec<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct SessionActivityItem {
    pub(crate) id: String,
    pub(crate) activity: SessionActivity,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) waiting: Option<SessionWaiting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) waiting_prompt: Option<String>,
}

#[derive(Debug, Serialize)]
pub(super) struct SessionGroupActivityResponse {
    pub(super) groups: Vec<SessionGroupActivity>,
}

#[derive(Debug, Serialize)]
pub(super) struct SessionGroupActivity {
    pub(super) group_id: String,
    pub(super) running: u32,
    pub(super) waiting: u32,
    pub(super) unknown: u32,
    pub(super) active: Vec<SessionGroupActiveItem>,
}

/// Hidden-group polls publish explicit nulls for sessions without a question.
#[derive(Debug, Serialize)]
pub(super) struct SessionGroupActiveItem {
    pub(super) id: String,
    pub(super) activity: SessionActivity,
    pub(super) waiting: Option<SessionWaiting>,
    pub(super) waiting_prompt: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SessionsQuery {
    /// Archive and group constraints apply before search, paging and inclusion.
    pub(crate) archived: Option<String>,
    pub(crate) group: Option<String>,
    pub(crate) limit: Option<usize>,
    pub(crate) offset: Option<usize>,
    /// Case-insensitive whitespace-separated keywords; all must match the
    /// displayed title or full ID. Filtering precedes paging and inclusion.
    pub(crate) query: Option<String>,
    /// Restrict the full metadata set to starred sessions before search/paging.
    #[serde(default)]
    pub(crate) marked: bool,
    /// Explicit ordering for paged UI clients; omitted keeps the legacy API.
    #[serde(default)]
    pub(crate) newest: bool,
    /// Keep the selected session addressable when it falls outside the newest
    /// page. It is appended without contributing to the page offset, provided
    /// it also matches the active query and starred constraint.
    pub(crate) include: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CreateSessionResp {
    pub(crate) id: String,
    pub(crate) group_id: Option<String>,
    /// The directory the new session's first turn will run in.
    pub(crate) cwd: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct SetSessionMarkReq {
    pub(crate) marked: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct HistoryQuery {
    pub(crate) limit: Option<usize>,
    /// `?meta=roles` returns only the per-message roles (a bare array of
    /// role strings, one per canonical message) instead of full message
    /// bodies. Runtime-synthetic users use a distinct sentinel so they do not
    /// consume a `u<N>` ordinal. Unknown values are ignored by older clients.
    #[serde(default)]
    pub(crate) meta: Option<String>,
    /// serve-chat preview views: filter by role before the tail cut.
    /// `"system"` also covers `internal_note` rows, matching the client rule.
    /// `"questions"` selects real user prompts and committed side notes; notes
    /// remain synthetic user rows rather than turn boundaries.
    #[serde(default)]
    pub(crate) role: Option<String>,
    /// serve-chat preview views: return at most this many rows, cut from the
    /// end of the role-filtered list. Preview roles are capped server-side;
    /// `"questions"` can grow its tail to reach older navigator entries.
    /// Absent keeps the mobile tail-cut semantics of `limit`.
    #[serde(default)]
    pub(crate) count: Option<usize>,
    /// serve-chat `/history last [N]`: 1-based N-th-most-recent assistant
    /// conclusion selected by `is_serve_assistant_conclusion` in `history.rs`.
    /// This view takes precedence over user-conclusion and role/count views;
    /// not found returns 400 with the local error wording.
    #[serde(default)]
    pub(crate) conclusion: Option<usize>,
    /// serve-chat `/history u<N>`: 1-based real-user ordinal whose final
    /// assistant conclusion should be returned. The scan stops at the next
    /// real user row; runtime-synthetic users remain inside the current turn.
    #[serde(default)]
    pub(crate) user_conclusion: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct TurnReq {
    pub(crate) prompt: String,
    /// Title seed for this turn. Absent = legacy client (use `prompt`).
    /// Some("") = this turn has no user question (state command); generate no title from it.
    /// Some(text) = extract-only question; title generation must use this text.
    #[serde(default)]
    pub(crate) title_seed: Option<String>,
    /// Per-turn model override for serve-chat `/model` switching. Absent values
    /// inherit the session's stored model, then the server default from
    /// `GET /info`. An explicit value is forwarded as the child `--model` flag.
    #[serde(default)]
    pub(crate) model: Option<String>,
    /// Per-turn agent override, forwarded as the child `--agent` flag.
    /// Absent values inherit the session's stored agent, then child defaults.
    #[serde(default)]
    pub(crate) agent: Option<String>,
    /// Per-turn reasoning-effort override for serve-chat `/effort`
    /// switching (`minimal|low|medium|high|xhigh|max|off`, case-insensitive).
    /// Absent values inherit the session's stored effort, then child defaults;
    /// explicit values are forwarded as the child `--reasoning-effort` flag.
    #[serde(default)]
    pub(crate) reasoning_effort: Option<String>,
    /// Client-uploaded images for `[[image:name]]` placeholders in `prompt`.
    /// A remote serve-chat client shares no filesystem with the server, so
    /// pasted images travel inside the request (base64) and are staged under
    /// the same filenames before the turn runs. Absent for old clients and
    /// for text-only turns.
    #[serde(default)]
    pub(crate) images: Vec<ServeImageUpload>,
    /// Whether this client renders and answers remote confirmation requests
    /// (`confirm_request` SSE events plus `GET`/`POST .../confirm`). Only an
    /// explicit `true` opens the child's channel: a client that cannot answer
    /// (older pages, non-interactive terminals) keeps the previous fail-closed
    /// behavior instead of hanging the turn on a question nobody can see.
    #[serde(default)]
    pub(crate) confirm: Option<bool>,
    /// Per-turn forced skills for serve-chat `/skills` switching. Each name is
    /// validated like a skill identifier and prepended to the child prompt as
    /// an `@skills:<name>` token, so the turn child forces them through the
    /// same inline-reference path as the local REPL. Empty (or absent, for
    /// old clients) means "no forced skills". Never persisted: like the local
    /// `/skills use`, the selection applies to the next turn only and the
    /// child consumes it.
    #[serde(default)]
    pub(crate) skills: Vec<String>,
    /// Display width (in columns) of the client that renders this turn's
    /// output. The turn child lays its rows out for a terminal it cannot
    /// see — its own stdout is a pipe — so the client reports the width it
    /// draws at and the daemon forwards it to the child. Absent (web and
    /// mobile clients) keeps the server-side default.
    #[serde(default, deserialize_with = "deserialize_term_cols")]
    pub(crate) cols: Option<u16>,
}

/// Resolve the title seed before applying skill prefixes to the child input.
pub(crate) fn turn_title_seed(req: &TurnReq) -> crate::ai::driver::turn_runtime::SessionTitleSeed {
    crate::ai::driver::turn_runtime::SessionTitleSeed::from_optional(
        req.title_seed.as_deref(),
        Some(&req.prompt),
    )
}

/// Max length for one per-turn model/agent override: identifiers are short
/// registry names; the cap keeps a chatty client from bloating argv.
pub(crate) const MAX_TURN_OVERRIDE_CHARS: usize = 128;
/// Max forced skills carried by one turn request. Skill names are short
/// identifiers; the cap keeps a chatty client from bloating the child prompt.
pub(crate) const MAX_TURN_SKILLS: usize = 8;

/// Validated per-turn overrides extracted from [`TurnReq`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct TurnOverrides {
    pub(crate) model: Option<String>,
    pub(crate) agent: Option<String>,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) skills: Vec<String>,
    /// The daemon classified the submission before adding an inline prefix.
    pub(crate) native_skill_prefix: bool,
    pub(crate) add_dirs: Vec<PathBuf>,
    /// Captured upload names and absolute paths for the one-shot proxy child.
    pub(crate) proxy_images_json: Option<String>,
}

/// Normalize a free-form model/agent override: blank input becomes `None`;
/// non-blank values must be short and never flag-shaped (the child CLI parser
/// only claims non-`-` tokens for `--model`/`--agent` values).
pub(crate) fn sanitize_turn_name_override(
    value: Option<String>,
    field: &str,
) -> Result<Option<String>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        return Ok(None);
    }
    Ok(Some(validate_turn_name_value(trimmed, field)?))
}

/// Validate one non-empty model/agent value: short, and never flag-shaped (a
/// `--x` value would confuse the child CLI parser, which only claims
/// non-`-` tokens for `--model`/`--agent` values).
pub(crate) fn validate_turn_name_value(trimmed: String, field: &str) -> Result<String, String> {
    if trimmed.len() > MAX_TURN_OVERRIDE_CHARS {
        return Err(format!("{field} override is too long"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("{field} override must not start with '-'"));
    }
    Ok(trimmed)
}

/// Effort levels a remote client may offer per turn. Single source of truth
/// for the `sanitize_turn_effort_override` whitelist below and the `efforts`
/// list published via `GET /info` (`off` included; clearing is expressed by
/// omitting the field, matching the local `/effort auto` semantics).
pub(crate) const SERVE_EFFORT_LEVELS: &[&str] =
    &["minimal", "low", "medium", "high", "xhigh", "max", "off"];

/// Validate the `--reasoning-effort` override against the child CLI's
/// accepted values (see `SERVE_EFFORT_LEVELS`).
pub(crate) fn sanitize_turn_effort_override(
    value: Option<String>,
) -> Result<Option<String>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return Ok(None);
    }
    if SERVE_EFFORT_LEVELS.contains(&normalized.as_str()) {
        Ok(Some(normalized))
    } else {
        Err(format!(
            "reasoning_effort override must be minimal|low|medium|high|xhigh|max|off, got {raw:?}"
        ))
    }
}

/// Validate one skill name for per-turn forcing: an ASCII letter/digit/`-`/`_`
/// identifier, never flag-shaped (it is spliced into the child prompt, where
/// a `--x` token could confuse downstream parsing).
fn validate_turn_skill_value(trimmed: String) -> Result<String, String> {
    if trimmed.is_empty() {
        return Err("skills entry is empty".to_string());
    }
    if trimmed.len() > MAX_TURN_OVERRIDE_CHARS {
        return Err(format!("skills entry {trimmed:?} is too long"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("skills entry {trimmed:?} must not be flag-shaped"));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(format!(
            "skills entry {trimmed:?} must be a kebab-case identifier"
        ));
    }
    Ok(trimmed)
}

/// Validate the per-turn forced skills of a turn request: trims, drops
/// blanks, dedupes case-insensitively keeping input order, and caps the
/// count. Existence is deliberately not checked here: the turn child
/// resolves names against its own manifests and skips unknowns one by one,
/// exactly like local `@skills:` references.
pub(crate) fn sanitize_turn_skills(names: Vec<String>) -> Result<Vec<String>, String> {
    let mut valid: Vec<String> = Vec::new();
    for raw in names {
        let trimmed = raw.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }
        let name = validate_turn_skill_value(trimmed)?;
        if !valid.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            valid.push(name);
        }
    }
    if valid.len() > MAX_TURN_SKILLS {
        return Err(format!(
            "too many skills: {} (max {MAX_TURN_SKILLS})",
            valid.len()
        ));
    }
    Ok(valid)
}

/// Prepend validated forced skills to a child prompt as `@skills:<name>`
/// tokens. The turn child parses them through the same inline-reference path
/// as the local REPL (`extract_forced_skill_references`), which strips the
/// tokens from the model-visible text, so persisted history stays clean.
/// Empty input returns the prompt unchanged.
pub(crate) fn apply_turn_skills_prefix(prompt: &str, skills: &[String]) -> String {
    if skills.is_empty() {
        return prompt.to_string();
    }
    let refs: Vec<String> = skills.iter().map(|s| format!("@skills:{s}")).collect();
    if prompt.trim().is_empty() {
        refs.join(" ")
    } else {
        format!("{} {prompt}", refs.join(" "))
    }
}

/// Validate the per-turn overrides of a turn request.
pub(crate) fn turn_overrides(req: &TurnReq) -> Result<TurnOverrides, String> {
    Ok(TurnOverrides {
        model: sanitize_turn_name_override(req.model.clone(), "model")?,
        agent: sanitize_turn_name_override(req.agent.clone(), "agent")?,
        reasoning_effort: sanitize_turn_effort_override(req.reasoning_effort.clone())?,
        skills: sanitize_turn_skills(req.skills.clone())?,
        ..Default::default()
    })
}

/// Lower bound for a client-reported display width: a narrower row cannot
/// hold a readable command, so such a value is ignored.
pub(crate) const MIN_TURN_TERM_COLS: u16 = 20;
/// Upper bound for a client-reported display width: keeps a bogus value from
/// stretching the child's rows across an unbounded line. A client above it
/// is clamped down rather than dropped, so an ultra-wide terminal still
/// gets a wide layout.
pub(crate) const MAX_TURN_TERM_COLS: u16 = 2000;

/// Read a client-reported display width. A value that is not a number the
/// request can carry is read as "not reported": a cosmetic hint must never
/// reject a turn.
fn deserialize_term_cols<'de, D>(deserializer: D) -> Result<Option<u16>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(value.and_then(|value| value.as_u64().and_then(|cols| u16::try_from(cols).ok())))
}

/// Display width a client reported for this turn, when the value is usable.
/// A width too narrow to hold a readable row is ignored (`None` keeps the
/// server-side default); a width above the sanity bound is clamped.
pub(crate) fn turn_term_cols(req: &TurnReq) -> Option<u16> {
    req.cols
        .filter(|cols| *cols >= MIN_TURN_TERM_COLS)
        .map(|cols| cols.min(MAX_TURN_TERM_COLS))
}

/// Append validated per-turn overrides as child CLI flags. Empty means
/// "server default", so no flag is emitted and old bare-`--session` behavior
/// is preserved.
pub(crate) fn push_turn_override_args(cmd: &mut std::process::Command, overrides: &TurnOverrides) {
    if let Some(model) = &overrides.model {
        cmd.arg("--model").arg(model);
    }
    if let Some(agent) = &overrides.agent {
        cmd.arg("--agent").arg(agent);
    }
    if let Some(effort) = &overrides.reasoning_effort {
        cmd.arg("--reasoning-effort").arg(effort);
    }
}

/// Append the full child argv for one turn: session, validated overrides, then
/// the prompt behind `--`.
///
/// `--` is required: it ends option parsing in the child, so the client's line
/// stays prompt text even when it starts with `-`, carries quote characters,
/// or contains a `--key=value` token. Without it the child would re-read the
/// prompt as argv and silently change what the model sees.
///
/// Keeping this in one function is what fixes the order: every option must be
/// emitted *before* the terminator, or it would be appended to the prompt.
pub(crate) fn push_turn_args(
    cmd: &mut std::process::Command,
    session_id: &str,
    prompt: &str,
    overrides: &TurnOverrides,
) {
    cmd.arg("--session").arg(session_id);
    push_turn_override_args(cmd, overrides);
    for root in &overrides.add_dirs {
        cmd.arg("--add-dir").arg(root);
    }
    if overrides.native_skill_prefix {
        cmd.env(crate::ai::background::SERVE_NATIVE_SKILL_PREFIX_ENV, "1");
    }
    if let Some(images) = &overrides.proxy_images_json {
        cmd.env(crate::ai::background::SERVE_PROXY_IMAGES_ENV, images);
    } else {
        cmd.env_remove(crate::ai::background::SERVE_PROXY_IMAGES_ENV);
    }
    cmd.arg("--").arg(prompt);
}

/// Request body for `POST /sessions/{id}/config`. Absent model/agent/effort
/// fields keep their stored values; blank strings clear them.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SessionConfigReq {
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) agent: Option<String>,
    #[serde(default)]
    pub(crate) reasoning_effort: Option<String>,
    #[serde(default)]
    pub(crate) subagents: Option<SubagentsReq>,
}

/// A session subagent-default command, independent of turn submission.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SubagentsReq {
    #[serde(default)]
    pub(crate) action: String,
    #[serde(default)]
    pub(crate) backend: Option<String>,
    #[serde(default)]
    pub(crate) model: Option<String>,
}

/// Normalize one model/agent field of a session-config update. A blank value
/// clears the stored pick; a non-blank one is validated like a per-turn
/// override.
pub(crate) fn sanitize_session_config_name(
    value: Option<String>,
    field: &str,
) -> Result<Option<Option<String>>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let trimmed = raw.trim().to_string();
    if trimmed.is_empty() {
        return Ok(Some(None));
    }
    Ok(Some(Some(validate_turn_name_value(trimmed, field)?)))
}

/// Normalize the reasoning-effort field of a session-config update, whitelisted
/// against `SERVE_EFFORT_LEVELS` like a per-turn override.
pub(crate) fn sanitize_session_config_effort(
    value: Option<String>,
) -> Result<Option<Option<String>>, String> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return Ok(Some(None));
    }
    if SERVE_EFFORT_LEVELS.contains(&normalized.as_str()) {
        Ok(Some(Some(normalized)))
    } else {
        Err(format!(
            "reasoning_effort override must be minimal|low|medium|high|xhigh|max|off, got {raw:?}"
        ))
    }
}

/// Fold the session's persisted serve config into a turn's per-request
/// overrides: an explicit per-turn override wins; a field the request left
/// absent falls back to the session's stored model/agent/effort, so a turn
/// spawned without client flags still runs with the session's picks.
#[cfg(feature = "serve")]
pub(crate) fn merge_session_config(overrides: &mut TurnOverrides, stored: &SessionServeConfig) {
    if overrides.model.is_none() {
        overrides.model = stored.model.clone();
    }
    if overrides.agent.is_none() {
        overrides.agent = stored.agent.clone();
    }
    if overrides.reasoning_effort.is_none() {
        overrides.reasoning_effort = stored.reasoning_effort.clone();
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct ServeImageUpload {
    pub(crate) filename: String,
    pub(crate) data_base64: String,
}

/// Per-turn image upload caps: pasted screenshots are small, but the API
/// must not become an arbitrary file drop. The child resolves placeholders
/// against the session assets dir, so only bare filenames with an image
/// extension are accepted — never a path.
pub(crate) const MAX_TURN_IMAGES: usize = 10;
pub(crate) const MAX_TURN_IMAGE_BYTES: usize = 10 * 1024 * 1024;
pub(crate) const MAX_TURN_IMAGES_TOTAL_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const TURN_IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "bmp"];

/// Max JSON body for the two turn endpoints. Images travel base64 (~4/3
/// overhead) inside the request, so the framework default (2MB) would reject
/// legitimate multi-image turns with 413 before the handler caps run.
/// Handler-level caps (10MiB per file, 32MiB total decoded) still enforce the
/// real policy; this only lets those requests reach the handler.
pub(crate) const MAX_TURN_REQUEST_BYTES: usize = 48 * 1024 * 1024;

/// Validate and decode a complete batch without filesystem side effects.
#[cfg(feature = "serve")]
pub(super) fn decode_turn_images(
    images: &[ServeImageUpload],
) -> Result<Vec<(String, Vec<u8>)>, String> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    if images.len() > MAX_TURN_IMAGES {
        return Err(format!(
            "too many images: {} (max {MAX_TURN_IMAGES})",
            images.len()
        ));
    }
    // Validate and decode everything before touching the filesystem: a late
    // rejection must not leave a directory or partially staged files behind.
    let mut staged = Vec::with_capacity(images.len());
    let mut total_bytes = 0usize;
    for image in images {
        let name = image.filename.trim();
        if name.is_empty()
            || name == "."
            || name == ".."
            || name.contains('/')
            || name.contains('\\')
        {
            return Err(format!("invalid image filename: {:?}", image.filename));
        }
        let ext = std::path::Path::new(name)
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !TURN_IMAGE_EXTS.contains(&ext.as_str()) {
            return Err(format!("unsupported image type for {name:?}"));
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(image.data_base64.trim())
            .map_err(|_| format!("image {name:?} is not valid base64"))?;
        if bytes.is_empty() || bytes.len() > MAX_TURN_IMAGE_BYTES {
            return Err(format!(
                "image {name:?} is {} bytes (max {MAX_TURN_IMAGE_BYTES})",
                bytes.len()
            ));
        }
        total_bytes += bytes.len();
        if total_bytes > MAX_TURN_IMAGES_TOTAL_BYTES {
            return Err(format!(
                "images exceed {MAX_TURN_IMAGES_TOTAL_BYTES} bytes in total"
            ));
        }
        staged.push((name.to_owned(), bytes));
    }
    Ok(staged)
}

/// Stage native turn uploads under the filenames used by inline markers.
/// The turn handler holds the session lock until the child finishes.
#[cfg(feature = "serve")]
pub(super) fn stage_turn_images(
    assets_dir: &std::path::Path,
    images: &[(String, Vec<u8>)],
) -> Result<(), String> {
    if images.is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(assets_dir)
        .map_err(|err| format!("cannot prepare session assets dir: {err}"))?;
    for (name, bytes) in images {
        std::fs::write(assets_dir.join(name), bytes)
            .map_err(|err| format!("cannot stage image {name:?}: {err}"))?;
    }
    Ok(())
}

/// Capture each upload at a distinct path, retaining its extension.
/// Return normalized client names and their written paths in upload order so
/// marker binding never reconstructs a path from an unvalidated filename.
#[cfg(feature = "serve")]
pub(super) fn capture_uploaded_images(
    assets_dir: &std::path::Path,
    images: Vec<(String, Vec<u8>)>,
) -> Result<Vec<(String, PathBuf)>, String> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    let images_dir = std::path::absolute(assets_dir)
        .map_err(|err| format!("cannot resolve session assets dir: {err}"))?
        .join("attachments")
        .join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&images_dir)
        .map_err(|err| format!("cannot prepare session assets dir: {err}"))?;
    let mut captured = Vec::with_capacity(images.len());
    for (index, (name, bytes)) in images.into_iter().enumerate() {
        let extension = std::path::Path::new(&name).extension().unwrap_or_default();
        let path = images_dir.join(index.to_string()).with_extension(extension);
        if let Err(err) = std::fs::write(&path, bytes) {
            let _ = std::fs::remove_dir_all(&images_dir);
            return Err(format!("cannot stage image {name:?}: {err}"));
        }
        captured.push((name, path));
    }
    Ok(captured)
}

#[derive(Debug, Serialize)]
pub(crate) struct TurnResp {
    pub(crate) session_id: String,
    pub(crate) output: String,
}

#[cfg(feature = "serve")]
pub(crate) fn unauthorized(msg: &str) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({"error": msg})),
    )
}

#[cfg(feature = "serve")]
pub(crate) fn bad_request(msg: String) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({"error": msg})),
    )
}

#[cfg(feature = "serve")]
pub(crate) fn check_auth(
    state: &ServeState,
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    if state.token.is_empty() {
        return Ok(());
    }
    let got = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let want = format!("Bearer {}", state.token);
    // Constant-time compare to avoid leaking prefix length via timing.
    let ok = got.len() == want.len()
        && got
            .bytes()
            .zip(want.bytes())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0;
    if ok {
        Ok(())
    } else {
        // Log only lengths, never secret content: separates "client sent
        // nothing" (0) from "wrong value with the right length" (typo/case).
        eprintln!(
            "[serve] auth rejected: got {} chars, want {} chars",
            got.len(),
            want.len()
        );
        Err(unauthorized("invalid bearer token"))
    }
}

#[cfg(feature = "serve")]
pub(crate) async fn session_lock(state: &ServeState, session_id: &str) -> Arc<Mutex<()>> {
    let mut map = state.locks.lock().await;
    map.get(session_id).cloned().unwrap_or_else(|| {
        let lock = Arc::new(Mutex::new(()));
        map.insert(session_id.to_string(), lock.clone());
        lock
    })
}

#[cfg(all(test, feature = "serve"))]
mod tests {
    use super::*;

    #[test]
    fn task_report_replay_keeps_metadata_after_large_body_byte_budget_eviction() {
        use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
        let body = "界🙂\n".repeat(MAX_EVENT_BYTES / 4);
        let mut report = TaskReport::for_task(TaskReportTask {
            task_id: Some("first".into()),
            description: "first\n  multiline description  ".into(),
            agent: "build".into(),
            model: "model with spaces".into(),
            status: "completed".into(),
            output: Some(body.clone()),
            ..TaskReportTask::default()
        });
        report.tasks.push(TaskReportTask {
            task_id: Some("second".into()),
            description: "Second task".into(),
            agent: "review".into(),
            model: "second model".into(),
            status: "waiting".into(),
            active: true,
            ..TaskReportTask::default()
        });
        let payload = serde_json::json!({"id":"call", "name":"task_wait", "phase":"finished", "output":body, "task_report":report}).to_string();
        let bus = SessionEventBus::default();
        let log = bus.begin("task-report-budget");
        log.publish("tool", &payload);
        log.publish("delta", "later answer");
        let (records, _, _, _) = bus.snapshot("task-report-budget", 0).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].seq, 1);
        assert_eq!(records[1].seq, 2);
        let value: serde_json::Value = serde_json::from_str(&records[0].data).unwrap();
        let replay: TaskReport = serde_json::from_value(value["task_report"].clone()).unwrap();
        assert_eq!(replay.tasks.len(), 2);
        assert!(replay.tasks[0].output_truncated);
        assert!(body.starts_with(replay.tasks[0].output.as_deref().unwrap()));
        assert!(replay.tasks[0].output.as_ref().unwrap().len() <= TASK_REPLAY_OUTPUT_BYTES);
        assert_eq!(replay.tasks[0].description, report.tasks[0].description);
        assert_eq!(replay.tasks[1], report.tasks[1]);
        assert_eq!(value["output_truncated"], true);
        assert_eq!(bus.snapshot("task-report-budget", 1).unwrap().0.len(), 1);
    }

    #[test]
    fn event_log_replays_after_sequence_and_finishes() {
        let bus = SessionEventBus::default();
        bus.begin("s");
        bus.publish("s", "delta", "a");
        bus.publish("s", "tool", "b");
        bus.publish("s", "delta", "c");
        let (events, running, _, _) = bus.snapshot("s", 1).expect("live log");
        assert!(running);
        assert_eq!(
            events.iter().map(|record| record.seq).collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(events[1].data, "c");
        bus.finish("s");
        let (_, running, _, _) = bus.snapshot("s", 3).expect("finished log");
        assert!(!running);
        assert!(bus.snapshot("missing", 0).is_none());
    }

    #[test]
    fn event_log_is_owned_by_the_turn_that_started_it() {
        let bus = SessionEventBus::default();
        let first = bus.begin("s");
        first.publish("delta", "one");
        // A later turn replaces the session entry; the first turn's forwarder
        // still holds its own log handle.
        let second = bus.begin("s");
        first.publish("delta", "two");
        first.finish();
        let (events, running, _, _) = bus.snapshot("s", 0).expect("second log");
        assert!(
            events.is_empty(),
            "a stale turn must not write into the new log"
        );
        assert!(running, "a stale turn must not finish the new log");
        second.publish("delta", "three");
        second.finish();
        // Each log restarts its sequence: a cursor beyond the new log is stale.
        let (events, running, _, _) = bus.snapshot("s", 99).expect("finished log");
        assert!(!running);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "three");
    }

    #[test]
    fn task_report_replay_preview_skips_payloads_without_the_key() {
        // A body that merely mentions the key as text still parses to no report.
        assert_eq!(
            task_report_replay_preview("tool", r#"{"id":"c","output":"task_report is absent"}"#),
            None
        );
        assert_eq!(task_report_replay_preview("tool", "not json"), None);
        assert_eq!(
            task_report_replay_preview("delta", r#"{"task_report":"text"}"#),
            None
        );
        assert_eq!(
            task_report_replay_preview("tool", r#"{"task_report":"text"}"#),
            None
        );
    }

    /// The preview before the typed path: clone the report subtree, reparse
    /// it, rebuild it as a `Value` tree, then reserialize the whole payload.
    fn legacy_task_report_replay_preview(event: &str, data: &str) -> Option<String> {
        if !matches!(event, "tool" | "subagent_progress") {
            return None;
        }
        if !data.contains("task_report") {
            return None;
        }
        let mut value: serde_json::Value = serde_json::from_str(data).ok()?;
        let mut report: crate::ai::tools::task_tools::TaskReport =
            serde_json::from_value(value.get("task_report")?.clone()).ok()?;
        if !report.supported() {
            return None;
        }
        report.truncate_outputs(TASK_REPLAY_OUTPUT_BYTES);
        value["task_report"] = serde_json::to_value(report).ok()?;
        if let Some(output) = value
            .get("output")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
        {
            if output.len() > TASK_REPLAY_OUTPUT_BYTES {
                let mut end = TASK_REPLAY_OUTPUT_BYTES;
                while !output.is_char_boundary(end) {
                    end -= 1;
                }
                value["output"] = serde_json::json!(&output[..end]);
                value["output_truncated"] = serde_json::json!(true);
            }
        }
        Some(value.to_string())
    }

    #[test]
    fn task_report_replay_preview_matches_the_legacy_payload_byte_for_byte() {
        use crate::ai::tools::task_tools::{
            TaskReport, TaskReportProgress, TaskReportProgressEvent, TaskReportTask, TaskReportWait,
        };
        let long = "x".repeat(TASK_REPLAY_OUTPUT_BYTES + 1);
        let mut report = TaskReport::for_task(TaskReportTask {
            task_id: Some("task".into()),
            description: "report".into(),
            agent: "build".into(),
            model: "model".into(),
            status: "completed".into(),
            output: Some(long.clone()),
            partial_output: Some(long.clone()),
            progress: Some(TaskReportProgress {
                phase: "working".into(),
                latest_activity: Some("activity".into()),
                checkpoint_summary: None,
                checkpoint_excerpt: None,
                checkpoint_revision: 3,
                elapsed_ms: 1200,
                stale_for_ms: 0,
                checkpoint_due: false,
                sequence: 7,
                timeline: vec![TaskReportProgressEvent {
                    sequence: 1,
                    kind: "activity".into(),
                    elapsed_ms: 100,
                    summary: "started".into(),
                }],
            }),
            ..TaskReportTask::default()
        });
        report.wait = Some(TaskReportWait {
            reason: "busy".into(),
            waited_ms: 10,
            timeout_secs: 30,
        });
        report.tasks_omitted = Some(2);
        let supported = serde_json::to_string(&report).unwrap();
        let cases = [
            ("tool", "typical", format!(r#"{{"id":"call","name":"task_wait","phase":"finished","output":"short","task_report":{supported}}}"#)),
            ("subagent_progress", "report before a long output", format!(r#"{{"task_report":{supported},"output":"{long}","id":"p1"}}"#)),
            ("tool", "multibyte output crosses the budget", format!(r#"{{"task_report":{supported},"output":"{}"}}"#, "界".repeat(700))),
            ("tool", "output absent", format!(r#"{{"id":"c","task_report":{supported}}}"#)),
            ("tool", "output null", format!(r#"{{"output":null,"task_report":{supported}}}"#)),
            ("tool", "output number", format!(r#"{{"output":42,"task_report":{supported}}}"#)),
            ("tool", "output object", format!(r#"{{"output":{{"a":1}},"task_report":{supported}}}"#)),
            ("tool", "output exactly at the budget", format!(r#"{{"output":"{}","task_report":{supported}}}"#, "x".repeat(TASK_REPLAY_OUTPUT_BYTES))),
            ("tool", "existing false flag", format!(r#"{{"output_truncated":false,"output":"{long}","task_report":{supported}}}"#)),
            ("tool", "existing null flag", format!(r#"{{"output_truncated":null,"output":"{long}","task_report":{supported}}}"#)),
            ("tool", "existing true flag with a short output", format!(r#"{{"output_truncated":true,"output":"short","task_report":{supported}}}"#)),
            ("tool", "existing non-bool flag with a short output", format!(r#"{{"output_truncated":"keep","output":"short","task_report":{supported}}}"#)),
            ("tool", "unsupported schema", r#"{"task_report":{"schema":"other","version":1,"operation":"o","snapshot":false,"tasks":[]}}"#.to_string()),
            ("tool", "unsupported version", r#"{"task_report":{"schema":"ai.task-report","version":2,"operation":"o","snapshot":false,"tasks":[]}}"#.to_string()),
            ("tool", "report is a string", r#"{"task_report":"text"}"#.to_string()),
            ("tool", "report lacks required tasks", r#"{"task_report":{"schema":"ai.task-report","version":1,"operation":"o","snapshot":false}}"#.to_string()),
            ("tool", "unknown report fields are dropped", format!(r#"{{"task_report":{{"schema":"ai.task-report","version":1,"operation":"o","snapshot":false,"tasks":[],"extra":"dropped"}}}}"#)),
            ("tool", "explicit nulls for optional report fields", format!(r#"{{"task_report":{{"schema":"ai.task-report","version":1,"operation":"o","snapshot":false,"tasks":[],"wait":null,"error":null,"error_truncated":false,"tasks_omitted":null}}}}"#)),
            ("tool", "top-level array", format!(r#"[{{"task_report":{supported}}}]"#)),
            ("tool", "top-level string", r#""task_report""#.to_string()),
            ("tool", "report nested deeper", format!(r#"{{"result":{{"task_report":{supported}}}}}"#)),
            ("tool", "empty object", "{}".to_string()),
            ("tool", "invalid json", r#"{"task_report":"#.to_string()),
            ("delta", "other event kinds", format!(r#"{{"task_report":{supported}}}"#)),
            ("tool", "whitespace and escapes", format!(r#"{{ "id" : "c\u00e9" , "task_report" : {supported} , "n" : 1.0 }}"#)),
            ("tool", "numbers keep their text", format!(r#"{{"a":-0.0,"b":18446744073709551615,"c":1e2,"task_report":{supported}}}"#)),
            ("tool", "duplicate output keys", format!(r#"{{"output":"first","output":"{long}","task_report":{supported}}}"#)),
        ];
        for (event, name, data) in &cases {
            assert_eq!(
                task_report_replay_preview(event, data),
                legacy_task_report_replay_preview(event, data),
                "{name}"
            );
        }

        // The exposed shape, independent of the legacy copy.
        let preview = task_report_replay_preview("tool", &cases[0].2).unwrap();
        assert!(preview.starts_with(
            r#"{"id":"call","name":"task_wait","phase":"finished","output":"short","task_report":"#
        ));
        let value: serde_json::Value = serde_json::from_str(&preview).unwrap();
        assert_eq!(value["id"], "call");
        assert_eq!(value["output"], "short");
        assert!(value.get("output_truncated").is_none());
        let task = &value["task_report"]["tasks"][0];
        assert_eq!(
            task["output"].as_str().unwrap().len(),
            TASK_REPLAY_OUTPUT_BYTES
        );
        assert_eq!(
            task["partial_output"].as_str().unwrap().len(),
            TASK_REPLAY_OUTPUT_BYTES
        );
        assert_eq!(task["output_truncated"], true);
        assert_eq!(task["output_total_bytes"], TASK_REPLAY_OUTPUT_BYTES + 1);
        assert_eq!(task["description"], "report");
        assert_eq!(task["progress"]["timeline"][0]["summary"], "started");
        assert_eq!(value["task_report"]["wait"]["reason"], "busy");
        assert_eq!(value["task_report"]["tasks_omitted"], 2);

        let preview = task_report_replay_preview("subagent_progress", &cases[1].2).unwrap();
        let value: serde_json::Value = serde_json::from_str(&preview).unwrap();
        assert_eq!(
            value["output"].as_str().unwrap().len(),
            TASK_REPLAY_OUTPUT_BYTES
        );
        assert_eq!(value["output_truncated"], true);
        // A flag the producer did not write is appended after its fields.
        assert!(preview.ends_with(r#""id":"p1","output_truncated":true}"#));

        let preview = task_report_replay_preview("tool", &cases[2].2).unwrap();
        let value: serde_json::Value = serde_json::from_str(&preview).unwrap();
        let output = value["output"].as_str().unwrap();
        assert_eq!(output.len(), 1998);
        assert_eq!(output.chars().count(), 666);
    }

    #[test]
    fn replay_ages_running_task_counters_by_the_record_age() {
        let data = serde_json::json!({
            "text": "subagents",
            "task_report": {
                "schema": "ai.task-report",
                "version": 1,
                "operation": "task_wait",
                "snapshot": false,
                "tasks": [
                    {
                        "task_id": "run",
                        "description": "d",
                        "agent": "build",
                        "model": "model",
                        "status": "running",
                        "active": true,
                        "elapsed_ms": 1_000,
                        "progress": {
                            "phase": "working",
                            "elapsed_ms": 1_000,
                            "stale_for_ms": 0,
                            "checkpoint_due": false,
                            "sequence": 3,
                            "checkpoint_revision": 0,
                            "timeline": [],
                        },
                    },
                    {
                        "task_id": "done",
                        "description": "d",
                        "agent": "build",
                        "model": "model",
                        "status": "completed",
                        "active": false,
                        "elapsed_ms": 900,
                    },
                ],
            },
        })
        .to_string();
        let mut aged = data.clone();
        age_replayed_task_report(&mut aged, std::time::Duration::from_secs(65));
        let value: serde_json::Value = serde_json::from_str(&aged).unwrap();
        assert_eq!(value["task_report"]["tasks"][0]["elapsed_ms"], 66_000);
        assert_eq!(
            value["task_report"]["tasks"][0]["progress"]["stale_for_ms"],
            65_000
        );
        // A finished task's elapsed time is final; untouched fields keep their values.
        assert_eq!(value["task_report"]["tasks"][1]["elapsed_ms"], 900);
        assert_eq!(value["task_report"]["tasks"][0]["progress"]["sequence"], 3);
        assert_eq!(value["text"], "subagents");
        // No age (a record served while still live) leaves the payload byte-identical.
        let mut fresh = data.clone();
        age_replayed_task_report(&mut fresh, std::time::Duration::ZERO);
        assert_eq!(fresh, data);
    }

    /// Sequence numbers and data a client receives for a cursor.
    fn replayed(log: &SessionEventLog, after: u64) -> Vec<String> {
        log.since(after)
            .0
            .iter()
            .map(|record| format!("{}:{}", record.seq, record.data))
            .collect()
    }

    #[test]
    fn event_log_since_on_an_empty_log() {
        let log = SessionEventLog::default();
        for after in [0, 1, u64::MAX] {
            let (events, running) = log.since(after);
            assert!(events.is_empty(), "after={after}");
            assert!(running, "after={after}");
        }
        log.finish();
        let (events, running) = log.since(0);
        assert!(events.is_empty());
        assert!(!running);
    }

    #[test]
    fn event_log_since_returns_only_records_after_the_cursor() {
        let log = SessionEventLog::default();
        for i in 1..=5 {
            log.publish("delta", &format!("m{i}"));
        }
        let all = ["1:m1", "2:m2", "3:m3", "4:m4", "5:m5"];
        assert_eq!(replayed(&log, 0), all);
        assert_eq!(replayed(&log, 1), ["2:m2", "3:m3", "4:m4", "5:m5"]);
        assert_eq!(replayed(&log, 4), ["5:m5"]);
        // The newest sequence is fully consumed.
        assert!(replayed(&log, 5).is_empty());
        // A cursor past the newest sequence belongs to an earlier turn: the
        // whole turn is replayed rather than nothing.
        assert_eq!(replayed(&log, 6), all);
        assert_eq!(replayed(&log, u64::MAX), all);
    }

    #[test]
    fn event_log_since_starts_after_consumed_previews() {
        use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
        let report = |id: &str| {
            serde_json::json!({
                "id": id,
                "name": "task_wait",
                "phase": "finished",
                "task_report": TaskReport::for_task(TaskReportTask {
                    task_id: Some(id.into()),
                    description: "report".into(),
                    agent: "build".into(),
                    model: "model".into(),
                    status: "completed".into(),
                    ..TaskReportTask::default()
                }),
            })
            .to_string()
        };
        let log = SessionEventLog::default();
        log.publish("delta", "one");
        log.publish("tool", &report("two"));
        log.publish("delta", "three");
        log.publish("tool", &report("four"));
        log.publish("delta", "five");
        // A body over the byte budget evicts every earlier ordinary record;
        // the report previews survive in their own deque.
        log.publish("delta", &"y".repeat(MAX_EVENT_BYTES + 1));
        let seqs = |after: u64| {
            log.since(after)
                .0
                .iter()
                .map(|record| record.seq)
                .collect::<Vec<_>>()
        };
        assert_eq!(seqs(0), [2, 4, 6]);
        assert_eq!(seqs(1), [2, 4, 6]);
        assert_eq!(seqs(2), [4, 6]);
        assert_eq!(seqs(3), [4, 6]);
        assert_eq!(seqs(4), [6]);
        assert_eq!(seqs(5), [6]);
        assert!(seqs(6).is_empty());
        assert_eq!(seqs(7), [2, 4, 6]);
        let (records, _) = log.since(1);
        assert!(records[0].data.contains(r#""task_id":"two""#));
        assert_eq!(records[2].data.len(), MAX_EVENT_BYTES + 1);
    }

    #[test]
    fn event_log_since_waits_for_new_events_without_duplicates() {
        let log = SessionEventLog::default();
        log.publish("delta", "a");
        log.publish("delta", "b");
        // Attach: replay the backlog, then follow from the newest sequence.
        let (mut backlog, running) = log.since(0);
        assert!(running);
        let mut next_seq = backlog.last().map(|record| record.seq).unwrap_or(0);
        // Nothing was published while waiting: the follower stays parked.
        let (events, running) = log.since(next_seq);
        assert!(events.is_empty());
        assert!(running);
        // Events published while waiting arrive once, in order.
        log.publish("delta", "c");
        log.publish("tool", "d");
        let (events, running) = log.since(next_seq);
        assert!(running);
        backlog.extend(events);
        next_seq = backlog.last().map(|record| record.seq).unwrap_or(next_seq);
        assert!(log.since(next_seq).0.is_empty());
        // The turn ends: the tail is delivered once, then nothing is left.
        log.publish("delta", "e");
        log.finish();
        let (events, running) = log.since(next_seq);
        assert!(!running);
        backlog.extend(events);
        next_seq = backlog.last().map(|record| record.seq).unwrap_or(next_seq);
        let (events, running) = log.since(next_seq);
        assert!(events.is_empty());
        assert!(!running);
        let delivered = backlog
            .iter()
            .map(|record| record.data.as_str())
            .collect::<Vec<_>>();
        assert_eq!(delivered, ["a", "b", "c", "d", "e"]);
        // A cursor left over from an earlier turn is stale for a new log: the
        // follower replays the new turn from its first event instead of
        // waiting for a sequence that will never be published.
        let next_turn = SessionEventLog::default();
        next_turn.publish("delta", "new");
        let (events, running) = next_turn.since(next_seq);
        assert!(running);
        assert_eq!(events.len(), 1);
        assert_eq!((events[0].seq, events[0].data.as_str()), (1, "new"));
    }

    #[test]
    fn event_log_concurrent_publish_keeps_records_ordered_by_sequence() {
        let log = Arc::new(SessionEventLog::default());
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..250 {
                        log.publish("delta", "concurrent");
                    }
                });
            }
        });
        let stored = log
            .events
            .lock()
            .unwrap()
            .iter()
            .map(|record| record.seq)
            .collect::<Vec<_>>();
        assert_eq!(stored, (1..=2000).collect::<Vec<_>>());
        // Every cursor then splits the log without a gap or a duplicate.
        for after in [0, 1, 999, 1000, 1999, 2000] {
            let seqs = log
                .since(after)
                .0
                .iter()
                .map(|record| record.seq)
                .collect::<Vec<_>>();
            assert_eq!(
                seqs,
                (after + 1..=2000).collect::<Vec<_>>(),
                "after={after}"
            );
        }
    }

    /// The replay before the tail optimization: clone every matching record
    /// from both deques, then let a stable sort plus dedup keep the ordinary
    /// record over its preview.
    fn reference_since(log: &SessionEventLog, after: u64) -> (Vec<EventRecord>, bool) {
        let latest = log.next_seq.load(Ordering::Relaxed);
        let after = if after > latest { 0 } else { after };
        let mut events: Vec<EventRecord> = log
            .events
            .lock()
            .map(|events| {
                events
                    .iter()
                    .filter(|record| record.seq > after)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if let Ok(reports) = log.task_reports.lock() {
            events.extend(reports.iter().filter(|record| record.seq > after).cloned());
        }
        events.sort_by_key(|record| record.seq);
        events.dedup_by_key(|record| record.seq);
        (events, log.running.load(Ordering::Relaxed))
    }

    fn assert_replay_matches_reference(log: &SessionEventLog, cursors: &[u64]) {
        let rows = |records: &[EventRecord]| {
            records
                .iter()
                .map(|record| (record.seq, record.event.clone(), record.data.clone()))
                .collect::<Vec<_>>()
        };
        for after in cursors {
            let (actual, running) = log.since(*after);
            let (expected, expected_running) = reference_since(log, *after);
            assert_eq!(running, expected_running, "after={after}");
            assert_eq!(rows(&actual), rows(&expected), "after={after}");
        }
    }

    #[test]
    fn event_log_since_matches_full_clone_reference_past_the_record_cap() {
        use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
        // An output past the preview budget makes every preview distinguishable
        // from the ordinary record that must win the dedup.
        let body = "x".repeat(TASK_REPLAY_OUTPUT_BYTES + 200);
        let report = |id: &str| {
            serde_json::json!({
                "id": id,
                "name": "task_wait",
                "phase": "finished",
                "output": body,
                "task_report": TaskReport::for_task(TaskReportTask {
                    task_id: Some("task".into()),
                    description: "report".into(),
                    agent: "build".into(),
                    model: "model".into(),
                    status: "completed".into(),
                    ..TaskReportTask::default()
                }),
            })
            .to_string()
        };
        let bus = SessionEventBus::default();
        let log = bus.begin("tail");
        // Reports that the record cap later evicts from `events` survive only
        // as previews in `task_reports`.
        for i in 0..100 {
            log.publish("tool", &report(&format!("evicted-{i}")));
        }
        // Plain records overflow the cap, pushing the first reports out of `events`.
        for i in 0..(MAX_EVENT_RECORDS + 300) {
            log.publish("delta", &format!("plain-{i}"));
        }
        // Reports inside the retained window sit in both deques.
        for i in 0..100 {
            log.publish("tool", &report(&format!("retained-{i}")));
        }
        let latest = log.next_seq.load(Ordering::Relaxed);
        {
            let events = log.events.lock().unwrap();
            let reports = log.task_reports.lock().unwrap();
            assert_eq!(events.len(), MAX_EVENT_RECORDS);
            assert_eq!(reports.len(), 200);
            // Guard the scenario: 100 previews are duplicated by an ordinary
            // record and 100 are the only surviving copy.
            let duplicated = reports
                .iter()
                .filter(|report| events.iter().any(|event| event.seq == report.seq))
                .count();
            assert_eq!(duplicated, 100);
        }
        assert_replay_matches_reference(
            &log,
            &[
                0,
                1,
                99,
                100,
                101,
                399,
                400,
                401,
                2399,
                2400,
                2401,
                2499,
                2500,
                latest,
                u64::MAX,
            ],
        );
        // The ordinary payload, not its truncated preview, is replayed for a
        // sequence present in both deques.
        let (records, _) = log.since(2400);
        assert_eq!(records.len(), 100);
        assert!(records.iter().all(|record| record.data.contains(&body)));
        // A stale cursor replays the whole turn, leading with evicted previews.
        let (records, _) = log.since(u64::MAX);
        assert_eq!(records.len(), 100 + MAX_EVENT_RECORDS);
        assert_eq!(records[0].seq, 1);
        assert!(
            !records[0].data.contains(&body),
            "evicted reports replay as previews"
        );

        // A body over the byte budget evicts every earlier record from `events`
        // while `task_reports` keeps all 200 previews.
        log.publish("delta", &"y".repeat(MAX_EVENT_BYTES + 1));
        let latest = log.next_seq.load(Ordering::Relaxed);
        assert_eq!(log.events.lock().unwrap().len(), 1);
        assert_eq!(log.task_reports.lock().unwrap().len(), 200);
        assert_replay_matches_reference(&log, &[0, 1, 100, 2400, 2500, 2501, latest, u64::MAX]);

        // Fresh reports after the eviction are duplicated again, and a finished
        // turn reports the same records with the running flag cleared.
        for i in 0..5 {
            log.publish("tool", &report(&format!("fresh-{i}")));
        }
        let latest = log.next_seq.load(Ordering::Relaxed);
        let cursors = [0, 2500, 2501, 2505, 2506, latest, u64::MAX];
        assert_replay_matches_reference(&log, &cursors);
        log.finish();
        assert_replay_matches_reference(&log, &cursors);
    }
}
