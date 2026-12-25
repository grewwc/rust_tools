//! Session lifecycle routes: list/create/fork/delete, title, mark, config.

use super::*;
use crate::ai::driver::commands::use_backend::{
    agent_team_sticky, apply_subagent_preference, apply_subagent_use, effective_subagent_backend,
    format_use_state, reset_subagent_config,
};
use crate::ai::history::{MarkMessageUpdate, SessionServeProxy, with_sessions_lifecycle_lock};
use crate::ai::tools::task_tools::BackendId;

pub(super) const MAX_SESSION_ACTIVITY_IDS: usize = 256;
pub(super) const MAX_SESSION_ACTIVITY_REQUEST_BYTES: usize = 64 * 1024;

/// Sample whether the session has a live foreground turn or parked work.
///
/// A foreground loop releases its turn lease when it yields to wait for
/// subagent results, but it keeps a work lease until it resumes or exits. Both
/// leases mean the session is still owned by live work; only their absence
/// means idle.
pub(super) fn session_activity(
    state: &ServeState,
    store: &SessionStore,
    id: &str,
) -> SessionActivity {
    use aios_kernel::flock::{TurnLeaseProbe, probe_session_work_lease, probe_turn_lease};

    let local = state
        .active_turns
        .lock()
        .map(|turns| turns.contains_key(id));
    if matches!(local, Ok(true)) {
        return SessionActivity::Running;
    }
    let history = store.session_history_file(id);
    match (
        probe_turn_lease(&history),
        probe_session_work_lease(&history),
    ) {
        (TurnLeaseProbe::Held, _) | (_, TurnLeaseProbe::Held) => SessionActivity::Running,
        (TurnLeaseProbe::Free, TurnLeaseProbe::Free) if local.is_ok() => SessionActivity::Idle,
        _ => SessionActivity::Unknown,
    }
}

/// Cap for the published question text: enough to recognize the gate in a
/// tooltip, short enough to keep a full-page activity poll small.
const MAX_WAITING_PROMPT_CHARS: usize = 160;

/// The question a session's turn child is parked on, sampled from the live
/// confirm slot the answer path writes to. `None` while the turn merely runs:
/// only an unanswered question is a call for the user.
pub(super) fn session_waiting(state: &ServeState, id: &str) -> Option<(SessionWaiting, String)> {
    let slot = state.confirms.lock().ok()?.get(id).cloned()?;
    let pending = slot.lock().ok()?.pending.clone()?;
    let kind = match pending.kind {
        ConfirmKind::Confirm => SessionWaiting::Confirm,
        ConfirmKind::Input => SessionWaiting::Input,
    };
    // A gate prompt can be a multi-line block; the sidebar only has room for
    // its first line.
    let prompt = pending
        .prompt
        .lines()
        .next()
        .unwrap_or_default()
        .chars()
        .take(MAX_WAITING_PROMPT_CHARS)
        .collect();
    Some((kind, prompt))
}

/// Run blocking filesystem work off the async worker without changing how a
/// failure surfaces. A panic inside `work` is re-raised on the caller's task
/// with its original payload, exactly as if the code had run inline (the
/// connection drops instead of receiving a 500); only a cancelled blocking
/// task, which happens solely at runtime shutdown, is reported as an error.
async fn blocking_or_unwind<T, F>(work: F) -> Result<T, tokio::task::JoinError>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    match tokio::task::spawn_blocking(work).await {
        Ok(value) => Ok(value),
        Err(err) => match err.try_into_panic() {
            Ok(payload) => std::panic::resume_unwind(payload),
            Err(err) => Err(err),
        },
    }
}

/// Bulk, uncached turn samples for loaded IDs. This route deliberately does
/// not enumerate SQLite files, read metadata, or compute session totals.
pub(crate) async fn list_session_activity(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Json(req): Json<SessionActivityReq>,
) -> Response {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if req.ids.len() > MAX_SESSION_ACTIVITY_IDS {
        return bad_request(format!(
            "at most {MAX_SESSION_ACTIVITY_IDS} session ids are allowed"
        ))
        .into_response();
    }
    for id in &req.ids {
        if SessionStore::validate_session_id(id).is_err() {
            return bad_request(format!("invalid session id: {id}")).into_response();
        }
    }
    // Lease probes take file locks and the confirm slots are std mutexes, so
    // the whole per-id loop runs off the async worker.
    let items = match tokio::task::spawn_blocking(move || {
        let store = SessionStore::new(state.history_file.as_path());
        req.ids
            .into_iter()
            .map(|id| {
                let waiting = session_waiting(&state, &id);
                SessionActivityItem {
                    activity: session_activity(&state, &store, &id),
                    id,
                    waiting: waiting.as_ref().map(|(kind, _)| *kind),
                    waiting_prompt: waiting.map(|(_, prompt)| prompt),
                }
            })
            .collect::<Vec<SessionActivityItem>>()
    })
    .await
    {
        Ok(items) => items,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": err.to_string()})),
            )
                .into_response();
        }
    };
    let mut response = Json(items).into_response();
    response
        .headers_mut()
        .insert("cache-control", HeaderValue::from_static("no-store"));
    response
}

/// Render the config response. `subagent_backend` carries an explicitly stored
/// canonical choice verbatim. Without one, an agent-team session reports the
/// TraeCLI default its picker uses (and that the runtime applies), while an
/// ordinary session reports empty so each client keeps its own initial picker
/// selection (the mobile sheet defaults to TraeCLI) and the runtime stays on
/// the kernel backend.
fn session_config_response(config: &SessionServeConfig) -> serde_json::Value {
    let kernel_model = config.model.clone().unwrap_or_else(default_turn_model);
    let subagent_backend = match BackendId::canonical_stored(config.subagent_backend.as_deref()) {
        Some(backend) => backend.as_str(),
        None if agent_team_sticky(config) => effective_subagent_backend(config).as_str(),
        None => "",
    };
    serde_json::json!({
        "model": config.model.as_deref().unwrap_or_default(),
        "agent": config.agent.as_deref().unwrap_or_default(),
        "reasoning_effort": config.reasoning_effort.as_deref().unwrap_or_default(),
        "subagent_backend": subagent_backend,
        "subagent_model": config.worker_model(BackendId::TRAECLI).unwrap_or_default(),
        "subagent_worker_models": config.subagent_worker_models,
        "subagent_kernel_model": config.subagent_kernel_model.as_deref().unwrap_or_default(),
        "subagent_backends": info::subagent_backend_options(),
        "default_skills": config.default_skills,
        "output": format_use_state(config, &kernel_model),
    })
}

pub(super) fn active_proxy_backend(
    proxy: &SessionServeProxy,
    cwd: &std::path::Path,
    config: &SessionServeConfig,
) -> Option<BackendId> {
    proxy.active_backend(cwd, effective_subagent_backend(config))
}

fn session_config_response_with_proxy(
    state: &ServeState,
    store: &SessionStore,
    id: &str,
    config: &SessionServeConfig,
) -> serde_json::Value {
    let mut body = session_config_response(config);
    if let Ok(Some(proxy)) = store.read_session_serve_proxy(id)
        && let Some(backend) = active_proxy_backend(&proxy, &session_cwd(state, id), config)
    {
        let model = proxy.target.worker_model(config.worker_model(backend));
        body["proxy"] = serde_json::json!({"backend": backend.as_str(), "model": model});
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Isolate route tests from real session history with a unique temporary
    /// root and no authentication requirement.
    #[cfg(unix)]
    fn sessions_test_state() -> ServeState {
        let root = std::env::temp_dir().join(format!(
            "a-serve-sessions-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        ServeState {
            history_file: root.join("history.sqlite"),
            token: String::new(),
            default_add_dirs: Default::default(),
            cwds: Default::default(),
            groups: Default::default(),
            locks: Default::default(),
            open_sessions: Default::default(),
            active_turns: Default::default(),
            active_turns_file: None,
            adopted_turns: Default::default(),
            confirms: Default::default(),
            events: Default::default(),
        }
    }

    #[cfg(unix)]
    fn sessions_query() -> SessionsQuery {
        SessionsQuery {
            archived: None,
            group: None,
            limit: None,
            offset: None,
            query: None,
            marked: false,
            newest: false,
            include: None,
        }
    }

    #[cfg(unix)]
    type ResponseParts = (StatusCode, HeaderMap, Vec<u8>);

    #[cfg(unix)]
    async fn response_parts(response: Response) -> ResponseParts {
        let (parts, body) = response.into_parts();
        let bytes = axum::body::to_bytes(body, 1 << 20)
            .await
            .expect("response body");
        (parts.status, parts.headers, bytes.to_vec())
    }

    #[cfg(unix)]
    fn listed_ids(body: &[u8]) -> Vec<String> {
        let items: Vec<serde_json::Value> = serde_json::from_slice(body).expect("list json");
        items
            .iter()
            .map(|item| item["id"].as_str().expect("row id").to_string())
            .collect()
    }

    /// Call the route and build the same page inline; the caller compares.
    #[cfg(unix)]
    async fn route_and_inline(
        state: &ServeState,
        edit: impl Fn(&mut SessionsQuery),
    ) -> (ResponseParts, ResponseParts) {
        let build = || {
            let mut q = sessions_query();
            edit(&mut q);
            q
        };
        let route = response_parts(
            list_sessions(State(state.clone()), HeaderMap::new(), Query(build()))
                .await
                .into_response(),
        )
        .await;
        let inline = response_parts(sessions_page(state, &build())).await;
        (route, inline)
    }

    #[test]
    fn session_config_reports_stored_choice_and_mode_aware_defaults() {
        for (stored, expected_wire) in [
            (None, ""),
            (Some(""), ""),
            (Some("kernel"), "kernel"),
            (Some("traecli"), "traecli"),
            (Some("unknown-backend"), ""),
            (Some("trae-cli"), ""),
        ] {
            let config = SessionServeConfig {
                subagent_backend: stored.map(str::to_string),
                ..Default::default()
            };
            let runtime_backend = BackendId::from_stored(stored);
            let response = session_config_response(&config);
            // Unset or unrecognized backends leave the wire field empty;
            // canonical stored choices are reported verbatim.
            assert_eq!(response["subagent_backend"], expected_wire);
            assert!(response["output"].as_str().unwrap().starts_with(&format!(
                "Session default subagent backend: {}\n",
                runtime_backend.as_str()
            )));
        }

        // An agent-team session without an explicit pick keeps the TraeCLI
        // default the mobile picker shows; resetting clears the team and the
        // session returns to the kernel default.
        let mut team = SessionServeConfig {
            default_skills: vec!["AGENT-TEAM".to_string()],
            ..Default::default()
        };
        let response = session_config_response(&team);
        assert_eq!(response["subagent_backend"], "traecli");
        assert!(
            response["output"]
                .as_str()
                .unwrap()
                .starts_with("Session default subagent backend: traecli\n")
        );
        reset_subagent_config(&mut team);
        let response = session_config_response(&team);
        assert_eq!(response["subagent_backend"], "");
        assert!(
            response["output"]
                .as_str()
                .unwrap()
                .starts_with("Session default subagent backend: kernel\n")
        );
    }

    /// Off the async worker, the listing keeps the store's order through
    /// paging, explicit ordering, and inclusion, pairs each row's activity and
    /// waiting sample with that same row, and emits the same bytes as the page
    /// built inline.
    #[cfg(unix)]
    #[tokio::test]
    async fn list_sessions_off_thread_keeps_order_shape_and_per_row_probes() {
        let state = sessions_test_state();
        let store = SessionStore::new(state.history_file.as_path());
        for id in ["alpha", "bravo", "charlie", "delta"] {
            store
                .write_session_title_with_origin(id, id, SessionTitleOrigin::User)
                .expect("persist session");
        }
        // One row is owned by a local turn, one by a remote lease, and one is
        // parked on a question; the fourth is idle with nothing waiting.
        state
            .active_turns
            .lock()
            .expect("active turns")
            .insert("alpha".into(), 123);
        let lease =
            aios_kernel::flock::TurnLease::acquire(&store.session_history_file("bravo"), "bravo")
                .expect("remote lease");
        let slot = std::sync::Arc::new(std::sync::Mutex::new(ConfirmSlot {
            pending: Some(PendingConfirm {
                id: 3,
                prompt: "Run the deploy script?\nNot the summary.".to_string(),
                kind: ConfirmKind::Confirm,
                token: 21,
            }),
            answers: None,
        }));
        state
            .confirms
            .lock()
            .expect("confirms")
            .insert("charlie".to_string(), std::sync::Arc::clone(&slot));
        // The route never sorts: rows keep the store's order, and the store's
        // timestamps are not deterministic here.
        let stored: Vec<String> = store
            .list_sessions()
            .expect("stored sessions")
            .into_iter()
            .map(|info| info.id)
            .collect();
        assert_eq!(stored.len(), 4);
        let mut reversed = stored.clone();
        reversed.reverse();

        let (route, inline) = route_and_inline(&state, |_| {}).await;
        assert_eq!(route, inline);
        assert_eq!(route.0, StatusCode::OK);
        assert_eq!(route.1["x-sessions-total"], "4");
        assert_eq!(route.1["x-sessions-page-size"], "4");
        assert_eq!(route.1["cache-control"], "no-store");
        assert_eq!(listed_ids(&route.2), stored);
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&route.2).expect("list json");
        let row = |id: &str| {
            rows.iter()
                .find(|item| item["id"] == id)
                .unwrap_or_else(|| panic!("listed {id}"))
        };
        let sorted_keys = |id: &str| {
            let mut keys: Vec<&str> = row(id)
                .as_object()
                .expect("row object")
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            keys
        };
        // Stored metadata and the daemon cwd ride along unchanged.
        let daemon_cwd = std::env::current_dir()
            .expect("daemon cwd")
            .display()
            .to_string();
        for id in ["alpha", "bravo", "charlie", "delta"] {
            assert_eq!(row(id)["summary"].as_str(), Some(id));
            assert!(row(id)["first_user_prompt"].is_null());
            assert_eq!(row(id)["marked"].as_bool(), Some(false));
            assert_eq!(row(id)["archived"].as_bool(), Some(false));
            assert!(row(id)["group_id"].is_null());
            assert_eq!(row(id)["size_bytes"].as_u64(), Some(0));
            assert_eq!(row(id)["cwd"].as_str(), Some(daemon_cwd.as_str()));
        }
        // The two optional keys appear only on a row that is waiting.
        assert_eq!(
            sorted_keys("alpha"),
            [
                "activity",
                "archived",
                "cwd",
                "first_user_prompt",
                "group_id",
                "id",
                "marked",
                "size_bytes",
                "summary",
            ]
        );
        assert_eq!(
            sorted_keys("charlie"),
            [
                "activity",
                "archived",
                "cwd",
                "first_user_prompt",
                "group_id",
                "id",
                "marked",
                "size_bytes",
                "summary",
                "waiting",
                "waiting_prompt",
            ]
        );
        // Activity and waiting are sampled per row, in page order.
        assert_eq!(row("alpha")["activity"].as_str(), Some("running"));
        assert_eq!(row("bravo")["activity"].as_str(), Some("running"));
        assert_eq!(row("charlie")["activity"].as_str(), Some("idle"));
        assert_eq!(row("delta")["activity"].as_str(), Some("idle"));
        assert_eq!(row("charlie")["waiting"].as_str(), Some("confirm"));
        assert_eq!(
            row("charlie")["waiting_prompt"].as_str(),
            Some("Run the deploy script?")
        );

        // Paging, explicit ordering, and inclusion keep the same row order.
        let (route, inline) = route_and_inline(&state, |q| {
            q.offset = Some(1);
            q.limit = Some(1);
        })
        .await;
        assert_eq!(route, inline);
        assert_eq!(route.1["x-sessions-page-size"], "1");
        assert_eq!(listed_ids(&route.2), stored[1..2]);

        let (route, inline) = route_and_inline(&state, |q| q.newest = true).await;
        assert_eq!(route, inline);
        assert_eq!(listed_ids(&route.2), reversed);

        // An included row outside the page is appended without a page slot.
        let (route, inline) = route_and_inline(&state, |q| {
            q.newest = true;
            q.limit = Some(2);
            q.include = Some(stored[0].clone());
        })
        .await;
        assert_eq!(route, inline);
        assert_eq!(route.1["x-sessions-total"], "4");
        assert_eq!(route.1["x-sessions-page-size"], "2");
        let mut expected = reversed[..2].to_vec();
        expected.push(stored[0].clone());
        assert_eq!(listed_ids(&route.2), expected);

        drop(lease);
        drop(slot);
        std::fs::remove_dir_all(state.history_file.parent().unwrap()).expect("remove test root");
    }

    /// A group-scoped page is the unfiltered page reduced to that group's
    /// rows: same rows, order, and total for a named group, the unassigned
    /// bucket, and an unknown group, with paging and inclusion kept inside
    /// the group. The catalog scan applies the same filter, so a damaged
    /// database outside the group cannot alter the group's page.
    #[cfg(unix)]
    #[tokio::test]
    async fn list_sessions_group_page_matches_the_filtered_catalog() {
        let state = sessions_test_state();
        let store = SessionStore::new(state.history_file.as_path());
        for id in ["alpha", "bravo", "charlie", "delta"] {
            store
                .write_session_title_with_origin(id, id, SessionTitleOrigin::User)
                .expect("persist session");
        }
        let req: CreateGroupReq =
            serde_json::from_str(r#"{"name":"Topic"}"#).expect("group request");
        let created = response_parts(
            create_session_group(State(state.clone()), HeaderMap::new(), Json(req))
                .await
                .into_response(),
        )
        .await;
        assert_eq!(created.0, StatusCode::OK);
        let topic =
            serde_json::from_slice::<serde_json::Value>(&created.2).expect("group json")["id"]
                .as_str()
                .expect("group id")
                .to_string();
        for id in ["alpha", "bravo"] {
            assert!(
                assign_session_group(&state, id, Some(&topic)).is_ok(),
                "assign group"
            );
        }

        let unfiltered = response_parts(sessions_page(&state, &sessions_query())).await;
        assert_eq!(unfiltered.0, StatusCode::OK);
        let all = listed_ids(&unfiltered.2);
        assert_eq!(all.len(), 4);
        let in_group = |group: &str| {
            all.iter()
                .filter(|id| {
                    let member = matches!(id.as_str(), "alpha" | "bravo");
                    member == (group != "unassigned")
                })
                .cloned()
                .collect::<Vec<_>>()
        };
        let group_page = |group: &str| {
            let mut q = sessions_query();
            q.group = Some(group.to_string());
            q
        };
        for (group, expected) in [
            (topic.as_str(), in_group(&topic)),
            ("unassigned", in_group("unassigned")),
            ("missing-group", Vec::new()),
        ] {
            let (route, inline) = route_and_inline(&state, |q| *q = group_page(group)).await;
            assert_eq!(route, inline, "group {group}");
            assert_eq!(route.0, StatusCode::OK, "group {group}");
            assert_eq!(listed_ids(&route.2), expected, "group {group}");
            assert_eq!(route.1["x-sessions-total"], expected.len().to_string());
            assert_eq!(route.1["x-sessions-page-size"], expected.len().to_string());
            let rows: Vec<serde_json::Value> = serde_json::from_slice(&route.2).expect("list json");
            let want = (group != "unassigned").then_some(topic.as_str());
            for row in &rows {
                assert_eq!(row["group_id"].as_str(), want, "group {group}");
                assert_eq!(row["summary"].as_str(), row["id"].as_str(), "group {group}");
            }
        }

        // Paging and inclusion stay inside the group: an included session
        // from outside it is not appended.
        let topic_members = in_group(&topic);
        let mut reversed = topic_members.clone();
        reversed.reverse();
        let (route, _) = route_and_inline(&state, |q| {
            *q = group_page(&topic);
            q.newest = true;
            q.offset = Some(1);
            q.limit = Some(1);
        })
        .await;
        assert_eq!(listed_ids(&route.2), reversed[1..2]);
        let (route, _) = route_and_inline(&state, |q| {
            *q = group_page(&topic);
            q.limit = Some(1);
            q.include = Some(in_group("unassigned")[0].clone());
        })
        .await;
        assert_eq!(listed_ids(&route.2), topic_members[..1]);
        assert_eq!(route.1["x-sessions-total"], "2");

        // A damaged database outside the group leaves the group's page intact.
        // Its committed pages go too: a pooled writer leaves them in the WAL.
        let charlie = store.session_history_file("charlie");
        std::fs::write(&charlie, b"not a database").expect("damage non-member");
        for suffix in ["-wal", "-shm", "-journal"] {
            let _ = std::fs::remove_file(std::path::PathBuf::from(format!(
                "{}{}",
                charlie.display(),
                suffix
            )));
        }
        let (route, _) = route_and_inline(&state, |q| *q = group_page(&topic)).await;
        assert_eq!(route.0, StatusCode::OK);
        assert_eq!(listed_ids(&route.2), topic_members);
        let unfiltered = response_parts(sessions_page(&state, &sessions_query())).await;
        assert_eq!(listed_ids(&unfiltered.2).len(), 4);

        std::fs::remove_dir_all(state.history_file.parent().unwrap()).expect("remove test root");
    }

    /// A panic inside the off-thread work is re-raised on the caller's task
    /// with its original payload instead of becoming a 500 response.
    #[tokio::test]
    async fn blocking_or_unwind_reraises_a_panic_with_its_original_payload() {
        assert_eq!(blocking_or_unwind(|| 7).await.ok(), Some(7));

        let joined =
            tokio::spawn(async { blocking_or_unwind(|| -> () { panic!("probe exploded") }).await })
                .await;
        let err = joined.expect_err("a panic must not return a value");
        assert!(err.is_panic(), "{err}");
        let payload = err.into_panic();
        let Ok(message) = payload.downcast::<&str>() else {
            panic!("str payload");
        };
        assert_eq!(*message, "probe exploded");
    }
}

pub(crate) async fn list_sessions(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Query(q): Query<SessionsQuery>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    // The directory scan, the per-session cwd stat, and the lease probes all
    // block on the filesystem, so the whole listing runs off the async worker.
    match blocking_or_unwind(move || sessions_page(&state, &q)).await {
        Ok(response) => response,
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}

/// Build the `GET /sessions` response: filter the stored metadata, page it,
/// then probe only the returned page. Synchronous by design; the route keeps
/// it off the async worker.
fn sessions_page(state: &ServeState, q: &SessionsQuery) -> Response {
    let store = SessionStore::new(state.history_file.as_path());
    // Snapshot organization once, then release its lock before reading cwd
    // or live state. All returned rows use the same grouping snapshot.
    let groups = groups_snapshot(state);
    // The group filter depends on the session id alone, so it is applied
    // before the catalog scan opens a database: a group page reads its
    // members' databases only, instead of every session's on each refresh.
    let items =
        match store.list_sessions_matching(|id| groups.matches_group(id, q.group.as_deref())) {
            Ok(v) => v,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": err.to_string()})),
                )
                    .into_response();
            }
        };
    let query = q.query.as_deref().unwrap_or_default().trim().to_lowercase();
    let keywords: Vec<&str> = query.split_whitespace().collect();
    let mut all: Vec<SessionItem> = items
        .into_iter()
        .filter(|s| match q.archived.as_deref() {
            Some("exclude") => !s.archived,
            Some("only") => s.archived,
            _ => true,
        })
        .filter(|s| !q.marked || s.marked)
        .filter(|s| {
            if keywords.is_empty() {
                return true;
            }
            // Keep the same title precedence and placeholder as the WebUI.
            let title = s
                .summary
                .as_deref()
                .filter(|title| !title.is_empty())
                .or_else(|| {
                    s.first_user_prompt
                        .as_deref()
                        .filter(|prompt| !prompt.is_empty())
                })
                .map(str::to_owned)
                .unwrap_or_else(|| format!("new session · {}", &s.id[..s.id.len().min(8)]));
            let text = format!("{title} {}", s.id).to_lowercase();
            keywords.iter().all(|keyword| text.contains(keyword))
        })
        .map(|s| {
            // Resolve before moving `s.id`: the value is the session's live
            // `/cd` entry, then the cwd read with the rest of this row's
            // metadata, then the daemon cwd exactly like the turn child will.
            let cwd = session_cwd_with_recorded(state, &s.id, s.cwd.as_deref())
                .display()
                .to_string();
            let group_id = groups.group_id(&s.id);
            SessionItem {
                id: s.id,
                size_bytes: s.size_bytes,
                summary: s.summary,
                first_user_prompt: s.first_user_prompt,
                marked: s.marked,
                archived: s.archived,
                group_id,
                cwd,
                activity: SessionActivity::Unknown,
                waiting: None,
                waiting_prompt: None,
            }
        })
        .collect();
    // The total describes the complete matching set, before paging or include.
    let total = all.len();
    if q.newest {
        all.reverse();
    }
    let included = q
        .include
        .as_deref()
        .and_then(|id| all.iter().find(|item| item.id == id).cloned());
    // Page the selected order after filtering. An explicitly included session
    // is appended only on the first page, without consuming a page slot.
    let offset = q.offset.unwrap_or(0).min(all.len());
    all.drain(..offset);
    if let Some(limit) = q.limit {
        all.truncate(limit);
    }
    let page_len = all.len();
    if offset == 0
        && let Some(item) = included
        && !all.iter().any(|shown| shown.id == item.id)
    {
        all.push(item);
    }
    // Probe only the returned page, including an explicitly selected older ID.
    for item in &mut all {
        item.activity = session_activity(state, &store, &item.id);
        let waiting = session_waiting(state, &item.id);
        item.waiting = waiting.as_ref().map(|(kind, _)| *kind);
        item.waiting_prompt = waiting.map(|(_, prompt)| prompt);
    }
    let mut response = (StatusCode::OK, Json(serde_json::json!(all))).into_response();
    response
        .headers_mut()
        .insert("cache-control", HeaderValue::from_static("no-store"));
    response.headers_mut().insert(
        "x-sessions-total",
        axum::http::HeaderValue::from_str(&total.to_string()).unwrap(),
    );
    response.headers_mut().insert(
        "x-sessions-page-size",
        axum::http::HeaderValue::from_str(&page_len.to_string()).unwrap(),
    );
    response
}

pub(crate) async fn create_session(
    State(state): State<ServeState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    let req: SetSessionGroupReq = if body.is_empty() {
        SetSessionGroupReq::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(req) => req,
            Err(err) => return bad_request(err.to_string()).into_response(),
        }
    };
    let store = SessionStore::new(state.history_file.as_path());
    if let Err(err) = store.ensure_root_dir() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response();
    }
    let id = uuid::Uuid::new_v4().to_string();
    // Allocate the id without creating its session history. A turn, title
    // update, or config update can materialize it; until then GET history returns 404.
    debug_assert!(SessionStore::validate_session_id(&id).is_ok());
    if let Some(group_id) = &req.group_id
        && let Err(err) = assign_session_group(&state, &id, Some(group_id))
    {
        return err;
    }
    let cwd = session_cwd(&state, &id).display().to_string();
    (
        StatusCode::OK,
        Json(CreateSessionResp {
            id,
            cwd,
            group_id: req.group_id,
        }),
    )
        .into_response()
}

/// Fork session `{id}` into a new branch, mirroring the local `/fork`:
/// wholesale copy (messages, assets, checkpoints) plus a depth-tagged fork
/// marker title, then the client switches to the new id. Refuses a missing
/// source with 404; a failed title write warns but never fails the fork.
pub(crate) async fn fork_session(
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
    let store = SessionStore::new(state.history_file.as_path());
    let dst = uuid::Uuid::new_v4().to_string();
    match store.fork_session(&id, &dst) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": err.to_string()})),
            )
                .into_response();
        }
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": err.to_string()})),
            )
                .into_response();
        }
    }
    if let Err(err) = crate::ai::driver::commands::session::apply_fork_title(&store, &id, &dst) {
        eprintln!("[serve] fork title for session {dst}: {err}");
    }
    // The branch keeps working where its parent was; otherwise the fork would
    // silently revert to the daemon cwd on its first turn.
    copy_session_cwd(&state, &id, &dst);
    let group_id = copy_session_group(&state, &id, &dst);
    let cwd = session_cwd(&state, &dst).display().to_string();
    (
        StatusCode::OK,
        Json(CreateSessionResp {
            id: dst,
            cwd,
            group_id,
        }),
    )
        .into_response()
}

/// Delete session `{id}`, mirroring the local `/close` (minus the local
/// suspended-binding cleanup and process exit, which stay client-side).
/// Idempotent: deleting a missing session still succeeds so client retries
/// after a dropped connection stay safe.
pub(crate) async fn delete_session(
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
    let store = SessionStore::new(state.history_file.as_path());
    match store.delete_session(&id) {
        Ok(deleted) => {
            // The session's virtual cwd dies with it; a later recreated
            // session of the same id starts from the daemon cwd again.
            drop_session_cwd(&state, &id);
            drop_session_group(&state, &id);
            (
                StatusCode::OK,
                Json(serde_json::json!({"deleted": deleted})),
            )
                .into_response()
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}

/// Set an existing session's important mark. Marking preserves its optional
/// mark message; unmarking clears it, mirroring local `/mark` and `/unmark`.
pub(crate) async fn set_session_mark(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<SetSessionMarkReq>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let store = SessionStore::new(state.history_file.as_path());
    let result = with_sessions_lifecycle_lock(store.sessions_root(), || {
        // The writer creates missing databases. Serialize this existence
        // check with deletion so marking cannot recreate a deleted session.
        if !store.session_exists(&id)? {
            return Ok(None);
        }
        let message = if req.marked {
            MarkMessageUpdate::Keep
        } else {
            MarkMessageUpdate::Clear
        };
        store.write_session_mark(&id, req.marked, message)?;
        store.read_session_marked(&id).map(Some)
    });
    match result {
        Ok(Some(marked)) => {
            (StatusCode::OK, Json(serde_json::json!({"marked": marked}))).into_response()
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("session not found: {id}")})),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
pub(crate) struct SetSessionArchiveReq {
    pub(crate) archived: bool,
}

/// Reuse formal archive metadata without changing titles or important marks.
pub(crate) async fn set_session_archive(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<SetSessionArchiveReq>,
) -> Response {
    if let Err(err) = check_auth(&state, &headers) {
        return err.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let store = SessionStore::new(&state.history_file);
    let result = with_sessions_lifecycle_lock(store.sessions_root(), || {
        if !store.session_exists(&id)? {
            return Ok(false);
        }
        store.write_session_archived(&id, req.archived)?;
        Ok(true)
    });
    match result {
        Ok(true) => Json(serde_json::json!({"id": id, "archived": req.archived})).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": format!("session not found: {id}")})),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}

/// Cap for a user-supplied session title (`POST /sessions/{id}/title`). The
/// local `/title` command accepts anything, but the network API caps input so
/// one bad request cannot stuff megabytes into session metadata.
pub(crate) const MAX_SESSION_TITLE_CHARS: usize = 200;

#[derive(Debug, Deserialize)]
pub(crate) struct SetTitleReq {
    #[serde(default)]
    pub(crate) title: String,
}

/// Rename session `{id}`, mirroring the local `/title <text>`: the title is
/// persisted with the `User` origin, so background auto-generation never
/// overwrites it. Like `/title`, renaming a not-yet-materialized (lazy)
/// session creates its store entry.
pub(crate) async fn set_session_title(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<SetTitleReq>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let title = req.title.trim().to_string();
    if title.is_empty() {
        return bad_request("title must not be empty".to_string()).into_response();
    }
    if title.chars().count() > MAX_SESSION_TITLE_CHARS {
        return bad_request(format!("title exceeds {MAX_SESSION_TITLE_CHARS} chars"))
            .into_response();
    }
    let store = SessionStore::new(state.history_file.as_path());
    match store.write_session_title_with_origin(&id, &title, SessionTitleOrigin::User) {
        Ok(()) => (StatusCode::OK, Json(serde_json::json!({"title": title}))).into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}

/// Read the session's persisted serve-mode config (`GET /sessions/{id}/config`):
/// the model/agent/reasoning-effort picks and subagent defaults for this session.
/// Empty model/agent/effort fields mean no session override; an unmaterialized
/// session reads as defaults. `session_model` labels the model recorded by the
/// session's newest message when no model override is stored, so a session
/// started outside serve still shows the model it actually used.
/// `output` mirrors the local `/use` state text. `proxy` reports a valid
/// saved proxy backend and its explicit model, if any.
pub(crate) async fn get_session_config(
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
    let store = SessionStore::new(state.history_file.as_path());
    match store.read_session_serve_config(&id) {
        Ok(config) => {
            let mut body = session_config_response_with_proxy(&state, &store, &id, &config);
            if config.model.is_none()
                && let Some(model) = store.read_session_last_model(&id).unwrap_or_default()
            {
                body["session_model"] = serde_json::Value::String(model);
            }
            (StatusCode::OK, Json(body)).into_response()
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}

fn sanitize_worker_model(model: Option<String>) -> Result<Option<String>, String> {
    let model = sanitize_session_config_name(model, "model")?.flatten();
    if model
        .as_deref()
        .is_some_and(|model| model.chars().any(char::is_control))
    {
        return Err("model override must not contain control characters".to_owned());
    }
    Ok(model)
}

/// Update the session's persisted serve-mode config (`POST /sessions/{id}/config`):
/// a field absent from the body keeps its stored value, a blank field clears
/// it, and a non-blank field is validated like a per-turn override before it
/// is stored. Subagent defaults use the local `/use` and `/reset` rules. All
/// keys are written in one transaction, so a crash cannot leave a half-updated
/// session config. Writing to a session that does not
/// exist yet materializes it (same as `POST /sessions/{id}/title`).
pub(crate) async fn set_session_config(
    State(state): State<ServeState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(req): Json<SessionConfigReq>,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }
    if SessionStore::validate_session_id(&id).is_err() {
        return bad_request(format!("invalid session id: {id}")).into_response();
    }
    let model = match sanitize_session_config_name(req.model, "model") {
        Ok(update) => update,
        Err(e) => return bad_request(e).into_response(),
    };
    let agent = match sanitize_session_config_name(req.agent, "agent") {
        Ok(update) => update,
        Err(e) => return bad_request(e).into_response(),
    };
    let reasoning_effort = match sanitize_session_config_effort(req.reasoning_effort) {
        Ok(update) => update,
        Err(e) => return bad_request(e).into_response(),
    };
    // A turn child persists its runtime snapshot before exiting. Hold the same
    // session lock across this read and write so that snapshot cannot undo a patch.
    let lock = session_lock(&state, &id).await;
    let _guard = lock.lock().await;
    if let Some(response) = super::adopted_turn_conflict(&state, &id) {
        return response;
    }
    let store = SessionStore::new(state.history_file.as_path());
    let mut config = match store.read_session_serve_config(&id) {
        Ok(config) => config,
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error": err.to_string()})),
            )
                .into_response();
        }
    };
    if let Some(value) = model {
        config.model = value;
    }
    if let Some(value) = agent {
        config.agent = value;
    }
    if let Some(value) = reasoning_effort {
        config.reasoning_effort = value;
    }
    if let Some(subagents) = req.subagents {
        let model = match sanitize_worker_model(subagents.model) {
            Ok(model) => model,
            Err(error) => return bad_request(error).into_response(),
        };
        match subagents.action.as_str() {
            "use" => {
                let Some(backend) = subagents.backend.as_deref() else {
                    return bad_request("backend is required for subagents use".to_string())
                        .into_response();
                };
                if let Err(err) = apply_subagent_use(&mut config, backend, model.as_deref()) {
                    return bad_request(err).into_response();
                }
            }
            // `/subagent` shares the config channel but must not touch sticky
            // skills: it writes the same backend/model keys without the
            // agent-team rule, so the runtime mode stays as it was.
            "subagent" => {
                let Some(backend) = subagents.backend.as_deref() else {
                    return bad_request("backend is required for subagents subagent".to_string())
                        .into_response();
                };
                if let Err(err) = apply_subagent_preference(&mut config, backend, model.as_deref())
                {
                    return bad_request(err).into_response();
                }
            }
            "reset" => reset_subagent_config(&mut config),
            _ => {
                return bad_request("subagents action must be use|subagent|reset".to_string())
                    .into_response();
            }
        }
    }
    match store.write_session_serve_config(&id, &config) {
        Ok(()) => (
            StatusCode::OK,
            Json(session_config_response_with_proxy(
                &state, &store, &id, &config,
            )),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}
