//! History routes: rewind and read.

use std::collections::VecDeque;

use super::*;
use crate::ai::history::{
    Message, StoredMessage, is_proxy_transcript_message, proxy_side_note_author,
    read_proxy_delivery_prefix_id, read_stored_messages_by_ids_sqlite,
};

/// Server-side cap for history preview counts. The `questions` navigator
/// view is exempt so it can request older committed questions.
pub(super) const SERVE_HISTORY_VIEW_COUNT_CAP: usize = 100;

/// Upper bound for one bare `limit` tail request. The browser grows its
/// mounted transcript window with `?limit=` as the reader scrolls toward older
/// history; clamping keeps a mistyped or hostile request from reading and
/// serializing the whole session payload in a single response.
pub(super) const SERVE_HISTORY_TAIL_LIMIT_CAP: usize = 10_000;
// Leave room for the decorated input ID and the terminal event in the replay log.
const PROXY_REPLAY_COMMIT_BYTES: usize = types::MAX_EVENT_BYTES - 4 * 1024;

fn bounded_history_tail_limit(limit: usize) -> usize {
    limit.min(SERVE_HISTORY_TAIL_LIMIT_CAP)
}

fn is_serve_assistant_conclusion(message: &Message) -> bool {
    crate::ai::history::reply_reference::assistant_body(message).is_some()
}

/// Request body for `POST /sessions/{id}/rewind`: the canonical (0-based)
/// index into the session's full message list of the user message to rewind
/// to. The transcript derives tail indices from `X-History-Total` and
/// reads the index of an out-of-window prompt from its `canonical_index`.
#[derive(Debug, Deserialize)]
pub(crate) struct RewindReq {
    pub(crate) message_index: usize,
}

/// Rewind session `{id}` to just before the anchored user message, mirroring
/// the local `/history rewind u<N>`: the anchored user message and everything
/// after it is removed, while titles and other metadata are untouched. The
/// anchor must be a real user turn boundary: assistant/tool messages and
/// runtime-injected user messages are rejected with 400, because rewinding to
/// those would split a turn in the middle. The session lock is shared with
/// turns, so a rewind tapped during an active turn stops that turn first (its
/// input and output are part of what the rewind deletes) and then truncates;
/// without the stop the request would wait invisibly behind the whole turn.
/// Like the local rewind, the stale-patch ledger is rebuilt
/// from the surviving messages (keeping pre-rewind entries would let the next
/// patch bypass the fresh-read gate) and the context cache is invalidated.
pub(crate) async fn rewind_history(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<RewindReq>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let store = SessionStore::new(state.history_file.as_path());
    let session_file = store.session_history_file(&id);
    // Reject invalid anchors before interrupting a turn or claiming a lease.
    if let Err(response) = read_rewind_messages(&store, &id, req.message_index) {
        return response;
    }
    // Serialize with turns (see `post_turn_sse`): the anchored index points
    // into the message prefix, which a running turn only appends to, so the
    // truncate below lands on a quiescent file. A running turn belongs to the
    // range being deleted, so signal it (the same SIGINT `/interrupt` sends)
    // instead of queueing invisibly behind a whole model turn. A turn parked
    // on a confirmation is unblocked by closing its answer pipe, like the
    // interrupt route does. The turn task takes the lock before its child is
    // registered, so retry briefly while that registration lands.
    let lock = session_lock(&state, &id).await;
    let mut registration_tries = 0u16;
    let mut interrupted = false;
    let _guard = loop {
        match lock.try_lock() {
            Ok(guard) => break guard,
            Err(_) => {
                // Signal at most once: the child reads a second SIGINT as a
                // forced-exit request, which would abort its turn finalization.
                if !interrupted && interrupt_active_turn(&state.active_turns, &id) {
                    interrupted = true;
                    dismiss_pending_confirm(&state.confirms, &id);
                }
                if interrupted || registration_tries >= 100 {
                    break lock.lock().await;
                }
                registration_tries += 1;
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        }
    };
    // A child adopted after a daemon restart may still own the durable
    // lease without holding this daemon's in-process session lock.
    let _turn_lease = match aios_kernel::flock::TurnLease::acquire_for_history(&session_file, &id) {
        Ok(lease) => lease,
        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
            return conflict(err.to_string()).into_response();
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": err.to_string()})),
            )
                .into_response();
        }
    };
    // The history may have advanced or changed while waiting for the locks.
    let messages = match read_rewind_messages(&store, &id, req.message_index) {
        Ok(messages) => messages,
        Err(response) => return response,
    };
    let removed = messages.len() - req.message_index;
    if let Err(err) = truncate_history_messages(&session_file, req.message_index) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response();
    }
    let targets = stale_patch_targets_from_messages(&messages[..req.message_index]);
    if let Err(err) = write_stale_patch_targets_sqlite(&session_file, &targets) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response();
    }
    invalidate_context_history_cache_for(&session_file);
    (
        StatusCode::OK,
        Json(serde_json::json!({"removed": removed, "kept": req.message_index})),
    )
        .into_response()
}

fn read_rewind_messages(
    store: &SessionStore,
    id: &str,
    message_index: usize,
) -> Result<Vec<Message>, Response> {
    let messages = match store.read_all_messages(id) {
        Ok(messages) => messages,
        Err(err) => {
            return Err((
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": err.to_string()})),
            )
                .into_response());
        }
    };
    let Some(anchor) = messages.get(message_index) else {
        return Err(bad_request(format!(
            "message_index {message_index} out of range (session has {} messages)",
            messages.len()
        ))
        .into_response());
    };
    if anchor.role != "user" {
        return Err(bad_request(format!(
            "message {message_index} is '{}', not a user message: rewind anchors on a user input bubble",
            anchor.role
        ))
        .into_response());
    };
    if is_runtime_synthetic_user_message(anchor) {
        return Err(bad_request(format!(
            "message {message_index} is runtime-injected, not a real user input: pick a user input bubble"
        ))
        .into_response());
    }
    Ok(messages)
}

pub(crate) async fn read_history(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<HistoryQuery>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let store = SessionStore::new(state.history_file.as_path());
    // The limited transcript decodes a tail window and can include one
    // preceding real prompt. Views with role filters or ordinals scan the
    // canonical list in order.
    if let Some(limit) = q.limit
        && q.meta.as_deref() != Some("roles")
        && q.conclusion.is_none()
        && q.user_conclusion.is_none()
        && q.role.is_none()
        && q.count.is_none()
    {
        return serve_history_tail(&store, &id, limit, q.meta.as_deref() == Some("transcript"));
    }
    let mut messages = match store.read_stored_messages(&id, 0) {
        Ok(v) => v,
        Err(err) => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": err.to_string()})),
            )
                .into_response();
        }
    };
    // `?meta=roles`: bare array indexed by canonical position, so serve-chat
    // can resolve `u<N>` rewind ordinals without shipping the session payload.
    // Runtime-synthetic users use a distinct sentinel because they are not
    // real turn boundaries. `limit` is ignored
    // on purpose: a tail cut would renumber the rows and invalidate rewind
    // anchors, and the whole point of this shape is exactness at tiny size.
    if q.meta.as_deref() == Some("roles") {
        let roles: Vec<String> = messages
            .iter()
            .map(|stored| {
                let message = &stored.message;
                if is_runtime_synthetic_user_message(message) {
                    "runtime_synthetic_user".to_string()
                } else {
                    message.role.clone()
                }
            })
            .collect();
        let total = roles.len();
        let mut resp = (StatusCode::OK, Json(roles)).into_response();
        resp.headers_mut().insert(
            "x-history-total",
            axum::http::HeaderValue::from_str(&total.to_string())
                .unwrap_or(axum::http::HeaderValue::from_static("0")),
        );
        return resp;
    }
    // `?conclusion=N`: the N-th-most-recent assistant conclusion (1 =
    // latest), mirroring the serve-chat `/history last [N]` scan: assistant
    // rows with no tool calls and non-empty searchable text. The client
    // renders the one-row body like the local command; not found returns 400
    // carrying the exact local error wording.
    if let Some(nth) = q.conclusion {
        if nth == 0 {
            return bad_request(
                "invalid /history last argument: 0. try: /history last [N]".to_string(),
            )
            .into_response();
        }
        let mut seen = 0usize;
        let mut found: Option<&StoredMessage> = None;
        for message in messages.iter().rev() {
            if !is_serve_assistant_conclusion(&message.message) {
                continue;
            }
            seen += 1;
            if seen == nth {
                found = Some(message);
                break;
            }
        }
        let Some(message) = found else {
            let detail = if seen == 0 {
                "[history] No assistant messages yet.".to_string()
            } else {
                format!("[history] Only {seen} assistant message(s) in history.")
            };
            return bad_request(detail).into_response();
        };
        let mut message = message.clone();
        redact_inline_image_data(&mut message.message.content);
        return (
            StatusCode::OK,
            Json(vec![
                serve_stored_history_message(&message)
                    .expect("serializing canonical history cannot fail"),
            ]),
        )
            .into_response();
    }
    // `?user_conclusion=N`: the final assistant conclusion after user row uN
    // and before the next user row. User ordinals match the `user_ordinal`
    // values attached to role-filtered `/history user` responses.
    if let Some(target_ordinal) = q.user_conclusion {
        if target_ordinal == 0 {
            return bad_request("user ordinal must be >= 1".to_string()).into_response();
        }
        let mut user_ordinal = 0usize;
        let mut target_found = false;
        let mut found: Option<&StoredMessage> = None;
        for stored in &messages {
            let message = &stored.message;
            if message.role == "user" && !is_runtime_synthetic_user_message(message) {
                if target_found {
                    break;
                }
                user_ordinal += 1;
                target_found = user_ordinal == target_ordinal;
                continue;
            }
            if target_found && is_serve_assistant_conclusion(message) {
                found = Some(stored);
            }
        }
        let Some(message) = found else {
            let detail = if target_found {
                format!(
                    "[history] No assistant conclusion found for user message u{target_ordinal}."
                )
            } else {
                format!("[history] User message u{target_ordinal} was not found.")
            };
            return bad_request(detail).into_response();
        };
        let mut message = message.clone();
        redact_inline_image_data(&mut message.message.content);
        return (
            StatusCode::OK,
            Json(vec![
                serve_stored_history_message(&message)
                    .expect("serializing canonical history cannot fail"),
            ]),
        )
            .into_response();
    }
    // Filter before applying the optional count tail cut. Real user rows carry
    // their global `user_ordinal` so `u<N>` stays exact in partial responses;
    // requests without either view parameter take the unfiltered path below.
    if q.role.is_some() || q.count.is_some() {
        // The navigator grows its tail to reach every committed question.
        // Preview consumers keep their existing bounded count contract.
        let keep = q.count.map(|count| {
            if q.role.as_deref() == Some("questions") {
                count
            } else {
                count.min(SERVE_HISTORY_VIEW_COUNT_CAP)
            }
        });
        let mut user_ordinal = 0usize;
        // Bounded window of matching rows: the oldest row leaves before the
        // newest enters, so rows outside the tail are never projected.
        let mut kept: VecDeque<(usize, Option<usize>, &StoredMessage)> = VecDeque::new();
        for (canonical_index, stored) in messages.iter().enumerate() {
            let message = &stored.message;
            let is_real_user =
                message.role == "user" && !is_runtime_synthetic_user_message(message);
            let is_side_note = crate::ai::history::is_side_note_message(message);
            if is_real_user {
                user_ordinal += 1;
            }
            let role_matches = match q.role.as_deref() {
                None => true,
                Some("user") => is_real_user,
                // Question navigator: real turns plus committed side notes, in
                // canonical order. Other synthetic users stay plumbing.
                Some("questions") => is_real_user || is_side_note,
                Some("assistant") => message.role == "assistant",
                Some("tool") => message.role == "tool",
                // Same rule as the client system filter (system + internal notes).
                Some("system") => message.role == "system" || message.role == "internal_note",
                Some(other) => {
                    return bad_request(format!("invalid history role filter: {other}"))
                        .into_response();
                }
            };
            if !role_matches {
                continue;
            }
            if let Some(keep) = keep {
                if keep == 0 {
                    continue;
                }
                if kept.len() == keep {
                    kept.pop_front();
                }
            }
            kept.push_back((
                canonical_index,
                is_real_user.then_some(user_ordinal),
                stored,
            ));
        }
        let rows = kept
            .into_iter()
            .map(|(canonical_index, user_ordinal, stored)| {
                let mut value = serve_stored_history_message(stored)?;
                if let Some(user_ordinal) = user_ordinal {
                    value["user_ordinal"] = serde_json::json!(user_ordinal);
                }
                // Position in the full canonical history (before any tail cut), so
                // the navigator can order mixed rows and jump straight to a row.
                value["canonical_index"] = serde_json::json!(canonical_index);
                if let Some(content) = value.get_mut("content") {
                    redact_inline_image_data(content);
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>, serde_json::Error>>();
        let rows = match rows {
            Ok(rows) => rows,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": err.to_string()})),
                )
                    .into_response();
            }
        };
        let mut resp = (StatusCode::OK, Json(rows)).into_response();
        resp.headers_mut().insert(
            "x-history-total",
            axum::http::HeaderValue::from_str(&messages.len().to_string())
                .unwrap_or(axum::http::HeaderValue::from_static("0")),
        );
        return resp;
    }
    // History is transferred over HTTP and the client renders text fields
    // only, so inline `data:` image payloads would ship megabytes of base64
    // for nothing. Redact the payload in place (keeping the block shape, the
    // media type, and every message index/role, so rewind anchors and role
    // filters stay valid) before the response is serialized.
    for message in &mut messages {
        redact_inline_image_data(&mut message.message.content);
    }
    // `limit` requests returned above, so this is the whole history; the
    // header keeps the body shape (a bare message array) unchanged.
    let total = messages.len();
    let rows = messages
        .iter()
        .map(serve_stored_history_message)
        .collect::<Result<Vec<_>, _>>();
    let mut resp = (
        StatusCode::OK,
        Json(rows.expect("serializing canonical history cannot fail")),
    )
        .into_response();
    resp.headers_mut().insert(
        "x-history-total",
        axum::http::HeaderValue::from_str(&total.to_string())
            .unwrap_or(axum::http::HeaderValue::from_static("0")),
    );
    resp
}

/// Serve the last `limit` rows with the full canonical count. With
/// `meta=transcript`, an out-of-window latest prompt is prepended with its
/// explicit canonical index so the remaining rows still form a contiguous tail.
fn serve_history_tail(
    store: &SessionStore,
    id: &str,
    limit: usize,
    include_prompt: bool,
) -> axum::response::Response {
    let limit = bounded_history_tail_limit(limit);
    let path = store.session_history_file(id);
    let tail = if path.exists() {
        match crate::ai::history::read_stored_messages_tail_sqlite(&path, limit, include_prompt) {
            Ok(tail) => tail,
            Err(err) => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({"error": err.to_string()})),
                )
                    .into_response();
            }
        }
    } else {
        Default::default()
    };
    let mut messages = tail.messages;
    let prompt_index = tail.preceding_prompt.map(|(index, prompt)| {
        messages.insert(0, prompt);
        index
    });
    // Same redaction as the full read, applied only to the served rows.
    for message in &mut messages {
        redact_inline_image_data(&mut message.message.content);
    }
    let mut rows = messages
        .iter()
        .map(serve_stored_history_message)
        .collect::<Result<Vec<_>, _>>()
        .expect("serializing canonical history cannot fail");
    if let Some(index) = prompt_index {
        rows[0]["canonical_index"] = serde_json::json!(index);
    }
    let mut resp = (StatusCode::OK, Json(rows)).into_response();
    resp.headers_mut().insert(
        "x-history-total",
        axum::http::HeaderValue::from_str(&tail.total.to_string())
            .unwrap_or(axum::http::HeaderValue::from_static("0")),
    );
    resp
}

pub(super) fn serve_stored_history_message(
    message: &StoredMessage,
) -> Result<serde_json::Value, serde_json::Error> {
    let mut value = serve_history_message(&message.message)?;
    value["message_id"] = serde_json::json!(message.message_id);
    if let Some(created_at) = message.created_at {
        value["created_at"] = serde_json::json!(created_at);
    }
    if let Some(input_id) = message.proxy_input_message_id {
        value["proxy_input_message_id"] = serde_json::json!(input_id);
    }
    add_proxy_activity_fields(&mut value, message);
    Ok(value)
}

fn add_proxy_activity_fields(value: &mut serde_json::Value, message: &StoredMessage) {
    if !message.proxy_activity.is_empty() {
        value["proxy_activity"] = serde_json::json!(message.proxy_activity);
        if let Some(offsets) = &message.proxy_activity_offsets {
            value["proxy_activity_offsets"] = serde_json::json!(offsets);
        }
    }
}

#[derive(Clone)]
pub(super) struct ServeTurnMetadata {
    store: SessionStore,
    session_id: String,
    watermark: Option<i64>,
    proxy_replayed_through: Option<i64>,
    proxy_input_message_id: Option<i64>,
    proxy_explicit_input_seen: bool,
    pending_proxy_reply: Option<i64>,
    committed_answer: Option<String>,
    input_reported: bool,
}

impl ServeTurnMetadata {
    pub(super) fn new(store: SessionStore, session_id: String) -> Self {
        // The caller holds the session turn lock and has not spawned its child.
        let watermark = store.read_message_watermark(&session_id).ok();
        let pending_proxy_reply =
            read_proxy_delivery_prefix_id(&store.session_history_file(&session_id))
                .ok()
                .flatten();
        Self {
            store,
            session_id,
            watermark,
            proxy_replayed_through: None,
            proxy_input_message_id: None,
            proxy_explicit_input_seen: false,
            pending_proxy_reply,
            committed_answer: None,
            input_reported: false,
        }
    }

    pub(super) fn record_committed_answer(&mut self, payload: &str) {
        self.committed_answer = serde_json::from_str::<serde_json::Value>(payload)
            .ok()
            .and_then(|value| {
                value
                    .get("text")
                    .and_then(|text| text.as_str())
                    .map(str::to_owned)
            });
    }

    pub(super) fn decorate_input_event(&mut self, event: &mut ServeSse) {
        if self.input_reported {
            return;
        }
        // These frames consume typed fields or ignore their payload entirely;
        // raw tool/subagent text must retain its original wire bytes.
        if !matches!(
            event.kind.as_str(),
            "thinking_start"
                | "thinking"
                | "thinking_done"
                | "delta"
                | "replace"
                | "proxy_backend"
                | "proxy_side_note"
                | "answer_pending"
                | "input_committed"
        ) {
            return;
        }
        let Some(watermark) = self.watermark else {
            return;
        };
        let Ok(messages) = self.store.read_stored_messages(&self.session_id, watermark) else {
            return;
        };
        let metadata = serve_done_metadata(&messages, None);
        let Some(input) = metadata.get("user_message") else {
            return;
        };
        let mut payload = if event.data.is_empty() {
            serde_json::json!({})
        } else {
            let Ok(payload) = serde_json::from_str::<serde_json::Value>(&event.data) else {
                return;
            };
            payload
        };
        let Some(object) = payload.as_object_mut() else {
            return;
        };
        // The first persisted input decorates an existing frame before model
        // completion; missing storage metadata is retried on a later frame.
        object.insert("user_message".into(), input.clone());
        event.data = payload.to_string();
        event.user_message_id = input["message_id"].as_i64();
        self.input_reported = true;
    }

    pub(super) fn done_event(&self) -> ServeSse {
        // Read on OutputComplete while this child still owns its turn, before
        // enqueueing the event. Deferred event fanout cannot race the next turn.
        let Some(watermark) = self.watermark else {
            return super::done_event();
        };
        let Ok(messages) = self.store.read_stored_messages(&self.session_id, watermark) else {
            return super::done_event();
        };
        done_with_metadata(serve_done_metadata(
            &messages,
            self.committed_answer.as_deref(),
        ))
    }

    /// Finish any streamed answer before announcing the next proxy side note.
    /// At child exit, recover all remaining rows, including when the FIFO was lost.
    pub(super) fn proxy_transcript_events(&mut self, through: Option<i64>) -> Vec<ServeSse> {
        let Some(after) = self.proxy_replayed_through.or(self.watermark) else {
            return Vec::new();
        };
        let Ok(messages) = self.store.read_stored_messages(&self.session_id, after) else {
            return Vec::new();
        };
        let mut events = Vec::new();
        if let Some(mut event) = self.recovered_proxy_reply() {
            self.decorate_input_event(&mut event);
            events.push(event);
        }
        for stored in &messages {
            if let Some(id) = through
                && stored.message_id > id
                && (self.proxy_explicit_input_seen || stored.proxy_input_message_id != Some(id))
            {
                break;
            }
            let message = &stored.message;
            if !is_proxy_transcript_message(message) {
                continue;
            }
            self.proxy_replayed_through = Some(stored.message_id);
            if message.role == "user" {
                self.proxy_input_message_id = Some(stored.message_id);
                self.proxy_explicit_input_seen |= !is_runtime_synthetic_user_message(message);
            }
            let event = if message.role == "assistant" {
                let before_input = !self.proxy_explicit_input_seen;
                if !before_input && let Some(text) = message.content.as_str() {
                    self.committed_answer = Some(text.to_string());
                }
                proxy_replace_event(stored, self.proxy_input_message_id, before_input)
            } else if proxy_side_note_author(message).is_some() {
                self.committed_answer = None;
                serve_stored_history_message(stored).ok().map(|mut row| {
                    // Recovery can commit an earlier note before this request's prompt.
                    if !self.proxy_explicit_input_seen {
                        row["proxy_before_input"] = serde_json::json!(true);
                    }
                    ServeSse::new("proxy_side_note", row.to_string())
                })
            } else {
                None
            };
            if let Some(mut event) = event {
                self.decorate_input_event(&mut event);
                events.push(event);
            }
        }
        events
    }

    fn recovered_proxy_reply(&mut self) -> Option<ServeSse> {
        let id = self.pending_proxy_reply?;
        let path = self.store.session_history_file(&self.session_id);
        if read_proxy_delivery_prefix_id(&path).ok()? == Some(id) {
            return None;
        }
        let rows = read_stored_messages_by_ids_sqlite(&path, &[id]).ok()?;
        self.pending_proxy_reply = None;
        proxy_replace_event(rows.first()?, None, true)
    }

    pub(super) fn proxy_done_event(&self) -> Option<ServeSse> {
        self.proxy_replayed_through.map(|_| self.done_event())
    }
}

fn proxy_replace_event(
    stored: &StoredMessage,
    input_id: Option<i64>,
    before_input: bool,
) -> Option<ServeSse> {
    let mut payload = serde_json::json!({
        "text": stored.message.content.as_str()?,
        "message_id": stored.message_id,
        "created_at": stored.created_at,
    });
    if let Some(input_id) = stored.proxy_input_message_id.or(input_id) {
        payload["proxy_input_message_id"] = serde_json::json!(input_id);
    }
    if before_input {
        payload["proxy_before_input"] = serde_json::json!(true);
    }
    if !stored.proxy_activity.is_empty() {
        add_proxy_activity_fields(&mut payload, stored);
        let data = payload.to_string();
        if data.len() <= PROXY_REPLAY_COMMIT_BYTES {
            return Some(ServeSse::new("replace", data));
        }
        // Keep a large activity list from evicting the reply itself from replay.
        let object = payload.as_object_mut().unwrap();
        object.remove("proxy_activity");
        object.remove("proxy_activity_offsets");
        payload["proxy_activity_in_history"] = serde_json::json!(true);
    }
    Some(ServeSse::new("replace", payload.to_string()))
}

fn done_with_metadata(metadata: serde_json::Value) -> ServeSse {
    if metadata
        .as_object()
        .is_some_and(|object| !object.is_empty())
    {
        let mut event = ServeSse::new("done", metadata.to_string());
        event.user_message_id = metadata["user_message"]["message_id"].as_i64();
        event
    } else {
        super::done_event()
    }
}

/// Only timestamps from this turn's canonical rows may decorate its live output.
/// A committed body must match the display projection of the latest conclusion.
pub(super) fn serve_done_metadata(
    messages: &[StoredMessage],
    committed_answer: Option<&str>,
) -> serde_json::Value {
    let mut value = serde_json::json!({});
    let real_user = |stored: &&StoredMessage| {
        stored.message.role == "user" && !is_runtime_synthetic_user_message(&stored.message)
    };
    if let Some(user) = messages.iter().find(real_user) {
        value["user_message"] = serde_json::json!({
            "message_id": user.message_id,
        });
        if let Some(created_at) = user.created_at {
            value["user_message"]["created_at"] = serde_json::json!(created_at);
        }
    }
    let conclusion = messages
        .iter()
        .rev()
        .take_while(|stored| !real_user(stored))
        .find(|stored| {
            is_serve_assistant_conclusion(&stored.message) || !stored.proxy_activity.is_empty()
        });
    if let (Some(message), Some(committed_answer)) = (conclusion, committed_answer)
        && let Some(content) = message.message.content.as_str()
    {
        let matches = if is_proxy_transcript_message(&message.message) {
            committed_answer == content
        } else {
            let base = content
                .split_once("\n\n[Runtime warning]")
                .map_or(content, |(body, _)| body);
            let base = crate::ai::stream::project_visible_body(base.trim());
            let base = base.trim();
            !base.is_empty()
                && (committed_answer == base
                    || committed_answer
                        .strip_prefix(base)
                        .is_some_and(|suffix| suffix.starts_with("\n\n")))
        };
        if matches {
            value["message_id"] = serde_json::json!(message.message_id);
            if let Some(created_at) = message.created_at {
                value["created_at"] = serde_json::json!(created_at);
            }
        }
    }
    value
}

/// Canonical tool content stays verbatim; its runtime sidecar becomes an explicit UI field.
pub(super) fn serve_history_message(
    message: &Message,
) -> Result<serde_json::Value, serde_json::Error> {
    let mut value = serde_json::to_value(message)?;
    if is_proxy_transcript_message(message) {
        value["reasoning_content"] = serde_json::Value::Null;
        if let Some(images) = crate::ai::history::proxy_input_images(message) {
            value["proxy_input_images"] = serde_json::to_value(images)?;
        }
        if let Some(author) = proxy_side_note_author(message) {
            value["proxy_side_note_from"] = serde_json::json!(author);
        }
        return Ok(value);
    }
    // The transcript is a display projection: image digests and a bare
    // `context_checkpoint` memo are model-owned content, and the live committed
    // body already strips them before the WebUI sees it. Replaying canonical
    // history must strip them too instead of printing the raw blocks as
    // assistant prose. Canonical storage keeps the original bytes.
    if message.role == "assistant"
        && let Some(content) = value.get("content").and_then(serde_json::Value::as_str)
    {
        let visible = crate::ai::stream::strip_context_checkpoint_blocks(
            &crate::ai::request::strip_digest_blocks(content),
        );
        if visible != content {
            value["content"] = serde_json::Value::String(visible);
        }
    }
    if let Some(report) = crate::ai::tools::task_tools::TaskReport::from_message(message) {
        value["task_report"] = serde_json::to_value(report)?;
    }
    if crate::ai::tools::task_tools::TaskReport::is_message_metadata(message) {
        value
            .as_object_mut()
            .expect("serialized message is an object")
            .remove("reasoning_content");
    }
    if let Some(detail) = crate::ai::history::request_error_detail(message) {
        value["request_error"] = serde_json::json!(detail);
        value
            .as_object_mut()
            .expect("serialized message is an object")
            .remove("reasoning_content");
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_tail_limit_is_bounded() {
        assert_eq!(bounded_history_tail_limit(0), 0);
        assert_eq!(bounded_history_tail_limit(801), 801);
        assert_eq!(
            bounded_history_tail_limit(SERVE_HISTORY_TAIL_LIMIT_CAP + 1),
            SERVE_HISTORY_TAIL_LIMIT_CAP
        );
        assert_eq!(
            bounded_history_tail_limit(usize::MAX),
            SERVE_HISTORY_TAIL_LIMIT_CAP
        );
    }
}
