//! Turn lifecycle helpers and the `/interrupt` and `/confirm` routes.
//! The SSE stream bridge core lives in `mod.rs` and uses the guards and
//! parsers defined here.

use super::*;

/// Server-default model, used when neither the turn nor its session specifies
/// a model.
///
/// Mirrors `models::initial_model` minus its CLI-override branch: the child CLI
/// carries no `--model`, so the config default (resolved through the registry,
/// falling back to the registry default) is what the turn uses.
pub(crate) fn default_turn_model() -> String {
    let cfg = configw::get_all_config();
    cfg.get_opt(AiConfig::MODEL_DEFAULT)
        .filter(|v| !v.trim().is_empty())
        .map(|v| super::models::determine_model(&v))
        .unwrap_or_else(super::models::default_model)
}

/// Generate the session's model title for a served turn.
///
/// The daemon calls this twice per turn: at the start, in parallel with the
/// turn child (an explicit question is authoritative without the child's
/// writes), and after the child was reaped, as a retry when the
/// parallel attempt failed. Turn children deliberately skip the title
/// round-trip: they hold the session's turn lock until they exit, so the extra
/// request would stall the session's next turn. Best-effort by construction:
/// it never delays or fails a turn, and it leaves a session that already has a
/// model title (or a user-set one) alone.
pub(crate) fn spawn_session_title_task(
    history_file: PathBuf,
    session_id: String,
    model: Option<String>,
    title_seed: SessionTitleSeed,
    events: Arc<SessionEventBus>,
) {
    if title_seed == SessionTitleSeed::Disabled {
        return;
    }
    // A per-turn `--model` override is resolved through the registry in the
    // child too, so resolve it here to keep the title request on the same
    // model the turn actually ran with.
    let model = model
        .map(|model| super::models::determine_model(&model))
        .unwrap_or_else(default_turn_model);
    tokio::task::spawn(async move {
        let written = crate::ai::driver::turn_runtime::generate_session_title_outside_turn(
            history_file.as_path(),
            &session_id,
            &model,
            &title_seed,
        )
        .await;
        publish_session_title_result(&events, &session_id, written);
    });
}

pub(super) fn publish_session_title_result(
    events: &SessionEventBus,
    session_id: &str,
    written: bool,
) {
    if written {
        events.publish_session_title(session_id);
    }
}

/// Follow session metadata invalidations independently of any turn stream.
/// Lagging or disconnected clients recover by re-reading `/sessions` on reconnect.
#[cfg(feature = "serve")]
pub(crate) async fn stream_session_metadata(
    State(state): State<ServeState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    let events = state.events.subscribe_session_metadata();
    let stream = stream::unfold(events, |mut events| async move {
        let session_id = events.recv().await.ok()?;
        let data = serde_json::json!({"session_id": session_id}).to_string();
        Some((
            Ok::<_, std::convert::Infallible>(ServeSse::new("session_title", data).into_event()),
            events,
        ))
    });
    Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

/// Ask the in-flight turn child for `session_id` to stop early by delivering
/// SIGINT to it. The child is the same one-shot binary the local REPL runs, so
/// it takes the local first-Ctrl+C path (cancel the stream, finalize the
/// partial turn) instead of being killed. `false` means no registered child
/// could be signalled, including a child that exited before signal delivery.
pub(crate) fn interrupt_active_turn(
    active_turns: &std::sync::Mutex<HashMap<String, u32>>,
    session_id: &str,
) -> bool {
    let pid = active_turns
        .lock()
        .ok()
        .and_then(|turns| turns.get(session_id).copied());
    #[cfg(unix)]
    if let Some(pid) = pid {
        // SAFETY: `kill` only delivers a signal. A child that exited between
        // the lookup above and here yields ESRCH, reported as "not
        // interrupted" rather than an error.
        return unsafe { libc::kill(pid as libc::pid_t, libc::SIGINT) == 0 };
    }
    #[cfg(not(unix))]
    let _ = pid;
    false
}

/// `POST /sessions/{id}/interrupt` (authed): stop this session's in-flight
/// turn, the remote counterpart of the local REPL's first Ctrl+C. Only this
/// session's turn child is signalled, so turns on other sessions keep running.
/// A turn parked on a confirmation question is unblocked as well, by closing
/// the pipe that its answer would travel on (see [`dismiss_pending_confirm`]).
/// `{"interrupted": false}` means no turn child was successfully signalled.
pub(crate) async fn post_interrupt(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let interrupted = interrupt_active_turn(&state.active_turns, &id);
    // A turn can also be parked on a question. SIGINT reaches that child but
    // not its blocked stdin read, so stopping has to close the pipe as well;
    // otherwise the button would report success while the turn sits there.
    dismiss_pending_confirm(&state.confirms, &id);
    (
        StatusCode::OK,
        Json(serde_json::json!({"session_id": id, "interrupted": interrupted})),
    )
        .into_response()
}

/// Read the durable active-turn map. A missing or malformed file is treated as
/// empty: it is a recovery hint, never session truth.
pub(crate) fn load_active_turns(path: &std::path::Path) -> std::collections::HashMap<String, u32> {
    std::fs::read(path)
        .ok()
        .and_then(|body| serde_json::from_slice(&body).ok())
        .unwrap_or_default()
}

/// Replace the durable active-turn map. The write is best-effort: a failure
/// must never fail a turn, so the in-memory registry stays authoritative.
pub(crate) fn persist_active_turns(
    path: &std::path::Path,
    turns: &std::collections::HashMap<String, u32>,
) {
    if turns.is_empty() {
        let _ = std::fs::remove_file(path);
        return;
    }
    let Ok(body) = serde_json::to_vec(turns) else {
        return;
    };
    let tmp = path.with_extension("json.tmp");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if std::fs::write(&tmp, body).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

static ACTIVE_TURNS_PERSIST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn persist_active_turn_map(
    path: Option<&std::path::Path>,
    turns: &Arc<std::sync::Mutex<HashMap<String, u32>>>,
) {
    let Some(path) = path else {
        return;
    };
    // Serialize the snapshot-and-write pair: a concurrent register/drop must
    // not let an older snapshot overwrite a newer one.
    let _serial = ACTIVE_TURNS_PERSIST_LOCK.lock().ok();
    let snapshot = turns.lock().ok().map(|turns| turns.clone());
    if let Some(snapshot) = snapshot {
        persist_active_turns(path, &snapshot);
    }
}

/// Removes this turn's registry entry after the child is reaped and its output
/// is drained, so completed turns no longer remain interrupt targets.
pub(crate) struct ActiveTurnGuard {
    map: Arc<std::sync::Mutex<HashMap<String, u32>>>,
    session_id: String,
    pid: u32,
    path: Option<PathBuf>,
}

impl ActiveTurnGuard {
    pub(crate) fn register(
        map: &Arc<std::sync::Mutex<HashMap<String, u32>>>,
        session_id: &str,
        pid: u32,
        path: Option<&std::path::Path>,
    ) -> Self {
        if let Ok(mut turns) = map.lock() {
            turns.insert(session_id.to_string(), pid);
        }
        persist_active_turn_map(path, map);
        Self {
            map: Arc::clone(map),
            session_id: session_id.to_string(),
            pid,
            path: path.map(std::path::Path::to_path_buf),
        }
    }
}

impl Drop for ActiveTurnGuard {
    fn drop(&mut self) {
        if let Ok(mut turns) = self.map.lock() {
            // Only clear our own entry: a stale guard must never hide a newer
            // turn on the same session.
            if turns.get(&self.session_id).copied() == Some(self.pid) {
                turns.remove(&self.session_id);
            }
        }
        persist_active_turn_map(self.path.as_deref(), &self.map);
    }
}

/// One unanswered confirmation question, as published by a turn child.
#[derive(Debug, Clone)]
pub(crate) struct PendingConfirm {
    pub(crate) id: u64,
    pub(crate) prompt: String,
    /// Whether the client answers with `yes`/`no` or with free text.
    pub(crate) kind: ConfirmKind,
    /// Token handed to the client with the question; an answer must echo it.
    /// Child-side ids restart at 1 in every turn, so the id alone cannot tell
    /// one turn's question from another's.
    pub(crate) token: u64,
}

/// How the client answers a pending question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConfirmKind {
    /// `yes` / `no` line, decided by Allow / Deny buttons.
    Confirm,
    /// Free text line (with a Cancel path), collected through a text field.
    Input,
}

/// Hands out the [`PendingConfirm::token`] values. Comparing the echoed token
/// is what keeps a dialog left over from an earlier turn from deciding the
/// question that took its id.
pub(crate) static NEXT_CONFIRM_TOKEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Per-turn confirmation channel: the question the child is blocked on (if
/// any) and the pipe that answers it. The slot lives in [`ServeState`], not in
/// the SSE handler, so a question asked while the page is away (phone in the
/// background, connection dropped) is still there to be answered later.
#[derive(Debug, Default)]
pub(crate) struct ConfirmSlot {
    pub(crate) pending: Option<PendingConfirm>,
    /// Writing end of the turn child's stdin, taken from the spawned child.
    /// Held here so the answer path never depends on the client that started
    /// the turn.
    pub(crate) answers: Option<std::process::ChildStdin>,
}

/// Owns the session's confirmation entry for one turn: inserted before the
/// FIFO pump starts, removed when the turn child is reaped on any exit path.
pub(crate) struct ConfirmGuard {
    map: Arc<std::sync::Mutex<HashMap<String, Arc<std::sync::Mutex<ConfirmSlot>>>>>,
    session_id: String,
    slot: Arc<std::sync::Mutex<ConfirmSlot>>,
}

impl ConfirmGuard {
    pub(crate) fn register(
        map: &Arc<std::sync::Mutex<HashMap<String, Arc<std::sync::Mutex<ConfirmSlot>>>>>,
        session_id: &str,
        slot: Arc<std::sync::Mutex<ConfirmSlot>>,
    ) -> Self {
        if let Ok(mut confirms) = map.lock() {
            confirms.insert(session_id.to_string(), Arc::clone(&slot));
        }
        Self {
            map: Arc::clone(map),
            session_id: session_id.to_string(),
            slot,
        }
    }

    pub(crate) fn slot(&self) -> &Arc<std::sync::Mutex<ConfirmSlot>> {
        &self.slot
    }
}

impl Drop for ConfirmGuard {
    fn drop(&mut self) {
        if let Ok(mut confirms) = self.map.lock() {
            // Only clear our own entry: a stale guard must never hide a newer
            // turn's channel on the same session.
            if confirms
                .get(&self.session_id)
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.slot))
            {
                confirms.remove(&self.session_id);
            }
        }
    }
}

/// Parse `{"id":<u64>,"prompt":"..."}` as published by a turn child. A
/// malformed frame is dropped rather than stored: the child always publishes
/// both fields, and a half-parsed question could not be answered.
pub(crate) fn parse_confirm_request(payload: &str) -> Option<(u64, String)> {
    let value: serde_json::Value = serde_json::from_str(payload).ok()?;
    Some((
        value.get("id")?.as_u64()?,
        value.get("prompt")?.as_str()?.to_string(),
    ))
}

/// Parse the `{"id":<u64>}` frame that closes a confirmation request.
pub(crate) fn parse_confirm_id(payload: &str) -> Option<u64> {
    serde_json::from_str::<serde_json::Value>(payload)
        .ok()?
        .get("id")?
        .as_u64()
}

/// The session's live confirmation channel, if a turn with the channel
/// enabled is running.
pub(crate) fn confirm_slot(
    state: &ServeState,
    id: &str,
) -> Option<Arc<std::sync::Mutex<ConfirmSlot>>> {
    state.confirms.lock().ok()?.get(id).map(Arc::clone)
}

/// Unblock a turn that is parked on a confirmation question.
///
/// The child is blocked reading its own stdin, and neither a delivered SIGINT
/// nor its own `close(STDIN_FILENO)` wakes that read: what ends it is the write
/// end going away, because a pipe with no writer reads as EOF. Dropping the
/// answer pipe therefore makes the child's reader return `None`, which its
/// gates already report as "canceled" — the same outcome as Ctrl+C at the
/// local prompt. Clearing the question on the way out is also what lets a
/// client stop showing it.
pub(crate) fn dismiss_pending_confirm(
    confirms: &std::sync::Mutex<HashMap<String, Arc<std::sync::Mutex<ConfirmSlot>>>>,
    session_id: &str,
) {
    let Some(slot) = confirms
        .lock()
        .ok()
        .and_then(|m| m.get(session_id).cloned())
    else {
        return;
    };
    let Some(mut slot) = slot.lock().ok() else {
        return;
    };
    // Only a question in flight needs unblocking: dropping the pipe on a turn
    // that is merely streaming would also cancel the *next* question it asks.
    if slot.pending.take().is_some() {
        slot.answers = None;
    }
}

pub(crate) fn conflict(msg: String) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::CONFLICT,
        Json(serde_json::json!({"error": msg})),
    )
}

/// `GET /sessions/{id}/confirm` (authed): the question this session's turn is
/// waiting on, so a client that missed the `confirm_request` event (page
/// reloaded, phone woke up) can still show and answer it. `{"pending": null}`
/// means there is nothing to answer right now. `running` travels with it
/// because clients already poll this endpoint: a page that never saw the
/// stream can still offer to stop a turn that is running here. `turn` is the
/// active child pid (0 when idle): a page that saw the previous turn's
/// terminal event uses it to tell that turn's child reap lag apart from a
/// newly started turn. `remote` is the diagnostic owner string for work held
/// by another process, or `true` when its lease has no readable owner marker.
/// Such work has no local event log, so the page reports activity and refreshes
/// history when it ends.
pub(crate) async fn get_confirm(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let pending = confirm_slot(&state, &id).and_then(|slot| slot.lock().ok()?.pending.clone());
    let local_turn = state
        .active_turns
        .lock()
        .ok()
        .and_then(|turns| turns.get(&id).copied());
    let adopted = state
        .adopted_turns
        .lock()
        .ok()
        .is_some_and(|turns| turns.contains(&id));
    // An adopted child belongs to a previous daemon: this process has neither
    // its event stream nor its confirmation pipe, so it must stay on the
    // remote path even though `/interrupt` can still signal its pid.
    let running = local_turn.is_some() && !adopted;
    let turn = if running { local_turn.unwrap_or(0) } else { 0 };
    // Probe the cross-process lease only when this daemon owns no turn. A web
    // turn child holds that lease too, and its pid is already in `active_turns`,
    // so this keeps the probe off the normal served-turn path.
    let remote = if adopted {
        let pid = local_turn
            .map(|pid| serde_json::Value::String(pid.to_string()))
            .or_else(|| {
                let store = SessionStore::new(state.history_file.as_path());
                let history = store.session_history_file(&id);
                aios_kernel::flock::session_work_lease_owner(&history)
                    .or_else(|| aios_kernel::flock::turn_lease_owner(&history))
                    .map(serde_json::Value::String)
            })
            .unwrap_or(serde_json::Value::Bool(true));
        Some(pid)
    } else if running {
        None
    } else {
        let store = SessionStore::new(state.history_file.as_path());
        if session_activity(&state, &store, &id) == SessionActivity::Running {
            // The shared lease verdict proves activity; a PID is only diagnostic data.
            Some(
                aios_kernel::flock::session_work_lease_owner(&store.session_history_file(&id))
                    .or_else(|| {
                        aios_kernel::flock::turn_lease_owner(&store.session_history_file(&id))
                    })
                    .map(serde_json::Value::String)
                    .unwrap_or(serde_json::Value::Bool(true)),
            )
        } else {
            None
        }
    };
    let body = match pending {
        Some(p) => {
            serde_json::json!({
                "pending": {
                    "id": p.id,
                    "prompt": p.prompt,
                    "token": p.token,
                    "input": p.kind == ConfirmKind::Input,
                },
                "running": running,
                "turn": turn,
                "remote": remote,
                "adopted": adopted,
            })
        }
        None => serde_json::json!({
            "pending": null,
            "running": running,
            "turn": turn,
            "remote": remote,
            "adopted": adopted,
        }),
    };
    (StatusCode::OK, Json(body)).into_response()
}

/// `GET /sessions/{id}/events?after=N`: reattach to a running turn's stream.
#[derive(Debug, Deserialize)]
pub(crate) struct EventsQuery {
    #[serde(default)]
    pub(crate) after: u64,
    /// Replay only the most recent `tail` records instead of the whole
    /// retained log. Reattaching to a long-running turn otherwise rebuilds
    /// every progress step the page already left behind.
    #[serde(default)]
    pub(crate) tail: Option<usize>,
    /// Accepted for client compatibility; event streams do not claim the
    /// browser open slot.
    #[serde(default)]
    #[allow(dead_code)]
    pub(crate) client: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ClientQuery {
    pub(crate) client: String,
}

struct AttachState {
    log: Arc<SessionEventLog>,
    /// Subscribed before the backlog snapshot, so a change landing between
    /// the snapshot and a wait is reported instead of lost.
    changes: tokio::sync::watch::Receiver<u64>,
    pending: std::collections::VecDeque<EventRecord>,
    next_seq: u64,
    done: bool,
    emitted_done: bool,
}

pub(crate) async fn stream_session_events(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<EventsQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    // Any authenticated client may follow the read-only event stream.
    // Browser open claims are managed separately by `open_session`,
    // `heartbeat_session`, and `release_session`.
    let Some((mut backlog, running, log, changes)) = state.events.snapshot(&id, query.after) else {
        // Nothing to attach to: this session has no event log because no turn
        // ever ran, or the log was retired. Close the stream with the same
        // terminal marker the turn stream uses, so a client can tell "no live
        // turn" from a dropped connection. A plain 404 is indistinguishable
        // from a lost stream, which made clients re-attach in a loop.
        let done = stream::once(async {
            Ok::<_, std::convert::Infallible>(ServeSse::new("done", "").into_event())
        });
        return Sse::new(done)
            .keep_alive(axum::response::sse::KeepAlive::default())
            .into_response();
    };
    // Keep the cursor at the newest retained record when shortening the
    // backlog; otherwise the live tail would replay the same records again.
    let next_seq = match query.tail {
        Some(limit) => {
            let latest = backlog
                .last()
                .map(|record| record.seq)
                .unwrap_or(query.after);
            if backlog.len() > limit {
                backlog.drain(..backlog.len() - limit);
            }
            latest
        }
        None => query.after,
    };
    let replay_user_message_id = log
        .user_message_id()
        .filter(|_| running || !backlog.is_empty());
    let replay_proxy_backend = log
        .proxy_backend()
        .filter(|_| running || !backlog.is_empty());
    let stream = stream::unfold(
        AttachState {
            log,
            changes,
            pending: backlog.into(),
            next_seq,
            done: !running,
            emitted_done: false,
        },
        |mut state| async move {
            loop {
                if let Some(record) = state.pending.pop_front() {
                    state.next_seq = record.seq;
                    return Some((
                        Ok::<_, std::convert::Infallible>(record.into_event()),
                        state,
                    ));
                }
                if state.done {
                    if state.emitted_done {
                        return None;
                    }
                    // The turn ended. Close the stream with the terminal marker
                    // the turn stream uses: without it a reconnecting client
                    // cannot distinguish a finished turn from a lost stream and
                    // re-attaches forever, tearing down its progress view on
                    // every attempt.
                    state.emitted_done = true;
                    return Some((
                        Ok::<_, std::convert::Infallible>(ServeSse::new("done", "").into_event()),
                        state,
                    ));
                }
                SessionEventLog::changed(&mut state.changes).await;
                let (events, running) = state.log.since(state.next_seq);
                state.pending.extend(events);
                state.done = !running && state.pending.is_empty();
            }
        },
    );
    let mut response = Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response();
    if let Some(id) = replay_user_message_id {
        response
            .headers_mut()
            .insert("x-replay-user-message-id", HeaderValue::from(id));
    }
    if let Some(backend) = replay_proxy_backend {
        response.headers_mut().insert(
            "x-replay-proxy-backend",
            HeaderValue::from_static(backend.as_str()),
        );
    }
    response
}

pub(crate) async fn open_session(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<ClientQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    match claim_web_session(&state, &id, &query.client) {
        Ok(()) => axum::http::StatusCode::NO_CONTENT.into_response(),
        Err(message) => (axum::http::StatusCode::CONFLICT, message).into_response(),
    }
}

pub(crate) async fn heartbeat_session(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<ClientQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    match heartbeat_web_session(&state, &id, &query.client) {
        Ok(()) => axum::http::StatusCode::NO_CONTENT.into_response(),
        Err(message) => (axum::http::StatusCode::CONFLICT, message).into_response(),
    }
}

pub(crate) async fn release_session(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<ClientQuery>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    release_web_session(&state, &id, &query.client);
    axum::http::StatusCode::NO_CONTENT.into_response()
}

/// Answer body for [`post_confirm`].
#[derive(Debug, Deserialize)]
pub(crate) struct ConfirmAnswerReq {
    pub(crate) id: u64,
    /// Echo of the token the question was shown with.
    pub(crate) token: u64,
    pub(crate) allow: bool,
    /// Free-text answer for an `Input` question; ignored for `Confirm` kinds.
    #[serde(default)]
    pub(crate) text: Option<String>,
}

/// `POST /sessions/{id}/confirm` (authed): answer the pending confirmation
/// or text-input question over the child's stdin. `409` reports a stale
/// question, an invalid input answer, or an unavailable answer channel.
pub(crate) async fn post_confirm(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<ConfirmAnswerReq>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let Some(slot) = confirm_slot(&state, &id) else {
        return conflict("no confirmation is pending for this session".to_string()).into_response();
    };
    // One lock for the whole answer: two clients answering the same question
    // must not both write a line into the child's stdin.
    let mut slot = match slot.lock() {
        Ok(slot) => slot,
        Err(_) => {
            return conflict("confirmation state is unavailable".to_string()).into_response();
        }
    };
    let Some(pending) = slot.pending.as_ref().map(|p| (p.id, p.token)) else {
        return conflict("no confirmation is pending for this session".to_string()).into_response();
    };
    if pending != (req.id, req.token) {
        // The answer names a question that is already gone, or one shown by a
        // dialog that outlived it; a newer question stays published for the
        // client to re-read instead of being decided by stale text.
        return conflict("no such confirmation is pending".to_string()).into_response();
    }
    let answer = match slot.pending.as_ref() {
        Some(p) if p.kind == ConfirmKind::Input && req.allow => {
            let text = req.text.as_deref().unwrap_or("").trim();
            if text.is_empty() {
                return conflict("empty answer for an input question".to_string()).into_response();
            }
            if text.contains('\n') || text.contains('\r') {
                return conflict("answer must be a single line".to_string()).into_response();
            }
            Some(text.to_string())
        }
        Some(p) if p.kind == ConfirmKind::Input => None,
        _ => Some(if req.allow { "yes" } else { "no" }.to_string()),
    };
    // A reply can race the child's timeout. Include the child request id so
    // a line already in the pipe cannot decide a subsequent question.
    let reply = crate::ai::serve_confirm::ServeAnswer { id: req.id, answer };
    let mut line = serde_json::to_string(&reply).expect("serializable confirmation answer");
    line.push('\n');
    let write = match slot.answers.as_mut() {
        Some(stdin) => {
            use std::io::Write;
            stdin
                .write_all(line.as_bytes())
                .and_then(|()| stdin.flush())
        }
        None => Err(std::io::Error::new(
            std::io::ErrorKind::NotConnected,
            "confirmation channel is closed",
        )),
    };
    if let Err(err) = write {
        // A broken pipe means the question can never be answered (the child is
        // gone), so drop it instead of leaving the client to retry forever.
        slot.pending = None;
        return conflict(format!("confirmation channel closed: {err}")).into_response();
    }
    // Cleared only once the answer reached the child; the child's own
    // `confirm_done` frame is then a no-op.
    slot.pending = None;
    (StatusCode::OK, Json(serde_json::json!({"ok": true}))).into_response()
}

/// Send-side millisecond clock for the per-turn diagnostic line at the end
/// of [`stream_child_turn`]. Shared by the stdout loop and the FIFO pump
/// thread; every stamp is first-writer-wins so concurrent forwards cannot
/// skew the spans.
#[derive(Clone, Default)]
pub(crate) struct TurnSendTiming {
    pub(crate) first_ms: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(crate) done_ms: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl TurnSendTiming {
    pub(crate) fn stamp_ms(target: &std::sync::atomic::AtomicU64, t0: std::time::Instant) {
        let ms = t0.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        let _ = target.compare_exchange(
            0,
            ms,
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
        );
    }

    pub(crate) fn stamp_first(&self, t0: std::time::Instant) {
        Self::stamp_ms(&self.first_ms, t0);
    }

    pub(crate) fn stamp_done(&self, t0: std::time::Instant) {
        Self::stamp_ms(&self.done_ms, t0);
    }
}
