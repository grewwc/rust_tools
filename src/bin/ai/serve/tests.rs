//! Serve-mode integration tests.

use super::*;

#[cfg(unix)]
use super::pump_live_fifo;
use super::{MAX_TURN_ERROR_CHARS, truncate_turn_error};
use super::{MAX_TURN_IMAGES, clean_sse_line};
use super::{ServeFrameDecoder, ServeImageUpload, ServeLiveEvent, setup_live_fifo};
use super::{TurnReq, turn_overrides, turn_term_cols};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use uuid::Uuid;

/// The failed-turn text is the child's stderr, which routinely carries
/// multi-byte characters. Truncating it by byte offset could land inside a
/// character and panic while reporting the failure.
#[test]
fn truncate_turn_error_cuts_on_character_boundaries() {
    let short = "turn failed: 小".to_string();
    assert_eq!(truncate_turn_error(&short), short);

    let long = format!("turn failed: {}", "小".repeat(MAX_TURN_ERROR_CHARS));
    let trimmed = truncate_turn_error(&long);
    let prefix = "...[truncated]...";
    assert!(trimmed.starts_with(prefix), "{trimmed}");
    let kept = trimmed.strip_prefix(prefix).expect("truncation prefix");
    assert!(
        kept.chars().all(|c| c == '小'),
        "unexpected char in kept tail"
    );
    assert_eq!(kept.chars().count(), MAX_TURN_ERROR_CHARS, "{kept}");
}

/// A failed request's real provider/transport message must reach the Web UI
/// even though the child exits successfully and canonical history keeps only
/// the generic retry placeholder.
#[test]
fn request_error_live_frame_preserves_original_detail() {
    use crate::ai::background::{ServeLiveKind, serve_json_frames};

    for detail in [
        "request failed: 502 Bad Gateway: upstream connection reset".to_string(),
        format!(
            "request failed: 400 invalid request body: {}",
            "界".repeat(3000)
        ),
    ] {
        let frames = serve_json_frames(ServeLiveKind::RequestError, &detail);
        let wire = frames
            .iter()
            .flat_map(|(kind, payload)| test_frame(*kind, payload.as_bytes()))
            .collect::<Vec<_>>();
        let mut decoder = ServeFrameDecoder::default();
        let events = wire
            .chunks(83)
            .flat_map(|chunk| decoder.push(chunk))
            .collect::<Vec<_>>();
        assert_eq!(
            events,
            vec![ServeLiveEvent::RequestError(detail.clone())],
            "one assembled diagnostic regardless of frame size"
        );
        assert!(decoder.finish().is_empty());

        let sse = live_event(ServeLiveEvent::RequestError(detail.clone()))
            .expect("request errors have a Web UI event");
        assert_eq!(sse.kind, "request_error");
        let payload: serde_json::Value = serde_json::from_str(&sse.data).unwrap();
        assert_eq!(payload["error"].as_str(), Some(detail.as_str()));
    }
}

#[test]
fn command_output_live_frames_preserve_multiline_utf8_text() {
    use crate::ai::background::{ServeLiveKind, serve_json_frames};

    for text in [
        "/task status\n房间: alpha\n状态: 完成".to_string(),
        format!("第一行\n{}\n末行🙂", "界🙂".repeat(1500)),
    ] {
        assert!(text.contains('\n'));
        let frames = serve_json_frames(ServeLiveKind::CommandOutput, &text);
        let wire = frames
            .iter()
            .flat_map(|(kind, payload)| test_frame(*kind, payload.as_bytes()))
            .collect::<Vec<_>>();
        let mut decoder = ServeFrameDecoder::default();
        let events = wire
            .chunks(83)
            .flat_map(|chunk| decoder.push(chunk))
            .collect::<Vec<_>>();
        assert_eq!(events, vec![ServeLiveEvent::CommandOutput(text.clone())]);
        assert!(decoder.finish().is_empty());

        let sse = live_event(ServeLiveEvent::CommandOutput(text.clone()))
            .expect("local command output has a Web UI event");
        assert_eq!(sse.kind, "command_output");
        let payload: serde_json::Value = serde_json::from_str(&sse.data).unwrap();
        assert_eq!(payload["text"].as_str(), Some(text.as_str()));
    }
}

#[tokio::test]
async fn request_error_history_recovers_display_detail_without_changing_body() {
    let state = lifecycle_test_state();
    let root = state.history_file.parent().unwrap().to_path_buf();
    let store = SessionStore::new(&state.history_file);
    let placeholder = "[Request failed this round; please retry or rephrase]";
    let detail = "request failed: 502 Bad Gateway upstream reset";
    let message = crate::ai::history::request_error_message(placeholder, detail);
    crate::ai::history::append_history_messages(
        &store.session_history_file("request-error-history"),
        std::slice::from_ref(&message),
    )
    .unwrap();
    for query in [
        serde_json::json!({}),
        serde_json::json!({"limit": 1}),
        serde_json::json!({"role": "assistant"}),
        serde_json::json!({"conclusion": 1}),
    ] {
        let response = super::read_history(
            State(state.clone()),
            HeaderMap::new(),
            Path("request-error-history".into()),
            Query(serde_json::from_value(query).unwrap()),
        )
        .await
        .into_response();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let rows: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(rows[0]["content"], placeholder);
        assert_eq!(rows[0]["request_error"], detail);
        assert!(rows[0].get("reasoning_content").is_none());
    }
    assert_eq!(
        store.read_all_messages("request-error-history").unwrap(),
        vec![message]
    );
    std::fs::remove_dir_all(root).unwrap();
}

/// Isolate handler tests from real session history with a unique temporary
/// root and no authentication requirement.
fn lifecycle_test_state() -> super::ServeState {
    let root = std::env::temp_dir().join(format!(
        "a-serve-lifecycle-{}-{}",
        std::process::id(),
        Uuid::new_v4()
    ));
    super::ServeState {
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

#[tokio::test]
async fn session_title_notification_requires_a_successful_write() {
    let events = SessionEventBus::default();
    let mut receiver = events.subscribe_session_metadata();
    super::turn::publish_session_title_result(&events, "not-written", false);
    assert!(receiver.try_recv().is_err());

    super::turn::publish_session_title_result(&events, "written", true);
    assert_eq!(receiver.recv().await.unwrap(), "written");
    assert!(receiver.try_recv().is_err());
}

#[tokio::test]
async fn session_title_metadata_stream_is_independent_of_turn_events() {
    let mut state = lifecycle_test_state();
    state.token = "metadata-test".into();
    let root = state.history_file.parent().unwrap().to_path_buf();
    let app = Router::new()
        .route("/session-metadata/events", get(stream_session_metadata))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listen");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
    let client = reqwest::Client::new();
    let denied = client
        .get(format!("{base}/session-metadata/events"))
        .send()
        .await
        .expect("unauthenticated request");
    assert_eq!(denied.status(), reqwest::StatusCode::UNAUTHORIZED);

    let mut response = client
        .get(format!("{base}/session-metadata/events"))
        .bearer_auth("metadata-test")
        .send()
        .await
        .expect("metadata stream");
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    // No turn log or done event exists: this is the post-done title timing.
    state.events.publish_session_title("title-after-done");
    let chunk = tokio::time::timeout(std::time::Duration::from_secs(2), response.chunk())
        .await
        .expect("metadata event deadline")
        .expect("metadata chunk")
        .expect("metadata bytes");
    let text = String::from_utf8_lossy(&chunk);
    assert!(text.contains("event: session_title"), "{text}");
    assert!(
        text.contains(r#"{"session_id":"title-after-done"}"#),
        "{text}"
    );

    server.abort();
    let _ = std::fs::remove_dir_all(root);
}

async fn session_groups_response_json(response: Response) -> serde_json::Value {
    let bytes = axum::body::to_bytes(response.into_body(), 65536)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[cfg(unix)]
#[tokio::test]
async fn session_groups_activity_samples_all_hidden_assignments_without_paging() {
    use aios_kernel::flock::TurnLease;

    let state = lifecycle_test_state();
    let store = SessionStore::new(&state.history_file);
    *state.groups.lock().unwrap() = serde_json::from_value(serde_json::json!({
        "groups": [
            {"id": "hidden", "name": "Hidden", "order": 1, "hidden": true, "pinned": true},
            {"id": "empty", "name": "Empty", "order": 2, "hidden": true, "pinned": false},
            {"id": "visible", "name": "Visible", "order": 3, "hidden": false, "pinned": false}
        ],
        "assignments": {"page-a": "hidden", "page-b": "hidden", "archived-running": "hidden"}
    }))
    .unwrap();
    for id in ["page-a", "page-b", "archived-running"] {
        store
            .write_session_title_with_origin(id, id, SessionTitleOrigin::User)
            .unwrap();
    }
    store
        .write_session_archived("archived-running", true)
        .unwrap();
    let page = list_sessions(
        State(state.clone()),
        HeaderMap::new(),
        Query(
            serde_json::from_value(serde_json::json!({"archived": "exclude", "limit": 1})).unwrap(),
        ),
    )
    .await
    .into_response();
    assert_eq!(page.headers()["x-sessions-total"], "2");
    let page = session_groups_response_json(page).await;
    let outside = if page[0]["id"] == "page-a" {
        "page-b"
    } else {
        "page-a"
    };
    {
        let mut groups = state.groups.lock().unwrap();
        let mut turns = state.active_turns.lock().unwrap();
        for n in 0..260 {
            let id = format!("local-{n:03}");
            groups.assignments.insert(id.clone(), "hidden".into());
            turns.insert(id, 123);
        }
        for id in [
            outside,
            "archived-running",
            "confirm",
            "visible-running",
            "deleted-group",
            "../invalid",
        ] {
            turns.insert(id.into(), 123);
        }
        for id in [
            "leased",
            "confirm",
            "input",
            "unknown",
            "unknown-waiting",
            "lazy",
            "dead",
            "../invalid",
        ] {
            groups.assignments.insert(id.into(), "hidden".into());
        }
        groups
            .assignments
            .insert("visible-running".into(), "visible".into());
        groups
            .assignments
            .insert("deleted-group".into(), "deleted".into());
    }
    // An unreadable history body must not matter to an assignment-only poll.
    std::fs::write(
        store.session_history_file("leased"),
        b"not a SQLite database",
    )
    .unwrap();
    let lease = TurnLease::acquire(&store.session_history_file("leased"), "leased").unwrap();
    std::fs::write(
        store
            .session_history_file("dead")
            .with_extension("turn.lock"),
        "99999999",
    )
    .unwrap();
    for id in ["unknown", "unknown-waiting"] {
        std::fs::create_dir(store.session_history_file(id).with_extension("turn.lock")).unwrap();
    }
    for (id, kind, prompt) in [
        (
            "confirm",
            ConfirmKind::Confirm,
            "Allow deployment?\nDetails".to_string(),
        ),
        (
            "input",
            ConfirmKind::Input,
            format!("{}\nDetails", "小".repeat(200)),
        ),
        (
            "unknown-waiting",
            ConfirmKind::Confirm,
            "Retry?".to_string(),
        ),
    ] {
        state.confirms.lock().unwrap().insert(
            id.into(),
            Arc::new(std::sync::Mutex::new(ConfirmSlot {
                pending: Some(PendingConfirm {
                    id: 1,
                    prompt,
                    kind,
                    token: 1,
                }),
                answers: None,
            })),
        );
    }
    let response = list_session_group_activity(State(state.clone()), HeaderMap::new()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["cache-control"], "no-store");
    let response = session_groups_response_json(response).await;
    let groups = response["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 2, "visible and deleted groups must stay out");
    assert_eq!(
        groups[1],
        serde_json::json!({"group_id": "empty", "running": 0, "waiting": 0, "unknown": 0, "active": []})
    );
    let hidden = &groups[0];
    assert_eq!(hidden["group_id"], "hidden");
    assert_eq!(
        hidden["running"], 263,
        "260 local, out-of-page, archived and leased turns"
    );
    assert_eq!(
        hidden["waiting"], 3,
        "waiting takes priority over running and unknown"
    );
    assert_eq!(hidden["unknown"], 1);
    let active = hidden["active"].as_array().unwrap();
    assert_eq!(active.len(), 266);
    let ids: crate::commonw::FastSet<_> = active
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids.len(), active.len());
    for id in [outside, "archived-running", "leased", "local-259"] {
        let item = active.iter().find(|item| item["id"] == id).unwrap();
        assert_eq!(
            item,
            &serde_json::json!({"id": id, "activity": "running", "waiting": null, "waiting_prompt": null})
        );
    }
    for (id, activity, waiting, prompt) in [
        (
            "confirm",
            "running",
            "confirm",
            "Allow deployment?".to_string(),
        ),
        ("input", "idle", "input", "小".repeat(160)),
        (
            "unknown-waiting",
            "unknown",
            "confirm",
            "Retry?".to_string(),
        ),
    ] {
        assert_eq!(
            active.iter().find(|item| item["id"] == id).unwrap(),
            &serde_json::json!({
                "id": id, "activity": activity, "waiting": waiting, "waiting_prompt": prompt
            })
        );
    }
    for id in [
        "unknown",
        "lazy",
        "dead",
        "visible-running",
        "deleted-group",
        "../invalid",
    ] {
        assert!(
            !ids.contains(id),
            "{id} must not publish fake active events"
        );
    }
    for id in ["local-259", "lazy", "dead"] {
        assert!(
            !store.session_history_file(id).exists(),
            "polls must not materialize history"
        );
    }
    assert!(
        !store
            .session_history_file("lazy")
            .with_extension("turn.lock")
            .exists()
    );
    drop(lease);
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).unwrap();
}

#[tokio::test]
async fn session_groups_activity_endpoint_auth_no_store_and_no_hidden_groups() {
    let mut state = lifecycle_test_state();
    state.token = "group-activity-test".into();
    *state.groups.lock().unwrap() = serde_json::from_value(serde_json::json!({
        "groups": [{"id": "visible", "name": "Visible", "order": 1, "hidden": false, "pinned": true}],
        "assignments": {"local": "visible"}
    })).unwrap();
    state
        .active_turns
        .lock()
        .unwrap()
        .insert("local".into(), 123);
    let app = Router::new()
        .route("/session-group-activity", get(list_session_group_activity))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();
    for token in [None, Some("wrong")] {
        let mut request = client.get(format!("{base}/session-group-activity"));
        if let Some(token) = token {
            request = request.bearer_auth(token);
        }
        assert_eq!(
            request.send().await.unwrap().status(),
            reqwest::StatusCode::UNAUTHORIZED
        );
    }
    for empty in [false, true] {
        if empty {
            *state.groups.lock().unwrap() = Default::default();
        }
        let response = client
            .get(format!("{base}/session-group-activity"))
            .bearer_auth("group-activity-test")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        assert_eq!(response.headers()["cache-control"], "no-store");
        assert_eq!(
            response.json::<serde_json::Value>().await.unwrap(),
            serde_json::json!({"groups": []})
        );
    }
    assert!(
        !state.history_file.parent().unwrap().exists(),
        "polls must not create storage"
    );
    server.abort();
}

#[tokio::test]
async fn session_groups_query_intersection_paging_and_include_contract() {
    async fn fetch(
        state: &ServeState,
        query: serde_json::Value,
        total: usize,
        page_size: usize,
    ) -> serde_json::Value {
        let response = list_sessions(
            State(state.clone()),
            HeaderMap::new(),
            Query(serde_json::from_value(query).unwrap()),
        )
        .await
        .into_response();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-sessions-total"], total.to_string());
        assert_eq!(
            response.headers()["x-sessions-page-size"],
            page_size.to_string()
        );
        session_groups_response_json(response).await
    }
    let state = lifecycle_test_state();
    let store = SessionStore::new(&state.history_file);
    *state.groups.lock().unwrap() = serde_json::from_value(serde_json::json!({
        "groups": [
            {"id": "topic", "name": "Topic", "order": 1, "hidden": false, "pinned": false},
            {"id": "other", "name": "Other", "order": 2, "hidden": true, "pinned": true}
        ],
        "assignments": {"match-a": "topic", "match-b": "topic", "not-marked": "topic", "wrong-title": "topic", "not-archived": "topic", "other-group": "other", "stale": "deleted"}
    })).unwrap();
    for (id, title, marked, archived) in [
        ("match-a", "Shared topic", true, true),
        ("match-b", "Shared topic", true, true),
        ("not-marked", "Shared topic", false, true),
        ("wrong-title", "Unrelated", true, true),
        ("not-archived", "Shared topic", true, false),
        ("other-group", "Shared topic", true, true),
        ("unassigned", "Shared topic", true, true),
        ("stale", "Shared topic", true, true),
    ] {
        store
            .write_session_title_with_origin(id, title, SessionTitleOrigin::User)
            .unwrap();
        store
            .write_session_mark(id, marked, crate::ai::history::MarkMessageUpdate::Keep)
            .unwrap();
        store.write_session_archived(id, archived).unwrap();
    }
    let base = serde_json::json!({"group": "topic", "archived": "only", "marked": true, "query": " SHARED topic ", "newest": true});
    let expected = fetch(&state, base.clone(), 2, 2).await;
    let expected = expected.as_array().unwrap();
    assert!(
        expected
            .iter()
            .all(|item| item["id"] == "match-a" || item["id"] == "match-b")
    );
    for (hidden, pinned) in [(false, false), (true, false), (true, true), (false, true)] {
        assert_eq!(
            update_session_group(
                State(state.clone()),
                HeaderMap::new(),
                Path("topic".into()),
                Json(
                    serde_json::from_value(serde_json::json!({"hidden": hidden, "pinned": pinned}))
                        .unwrap()
                )
            )
            .await
            .status(),
            StatusCode::OK
        );
        let mut query = base.clone();
        query["limit"] = serde_json::json!(1);
        for include in [
            "other-group",
            "unassigned",
            "stale",
            "not-marked",
            "wrong-title",
            "not-archived",
        ] {
            query["include"] = serde_json::json!(include);
            assert_eq!(
                fetch(&state, query.clone(), 2, 1).await,
                serde_json::json!([expected[0]])
            );
        }
        query["include"] = expected[1]["id"].clone();
        assert_eq!(
            fetch(&state, query.clone(), 2, 1).await,
            serde_json::json!(expected)
        );
        query["include"] = expected[0]["id"].clone();
        assert_eq!(
            fetch(&state, query.clone(), 2, 1).await,
            serde_json::json!([expected[0]])
        );
        query["offset"] = serde_json::json!(1);
        assert_eq!(
            fetch(&state, query.clone(), 2, 1).await,
            serde_json::json!([expected[1]])
        );
        query["limit"] = serde_json::json!(0);
        assert_eq!(
            fetch(&state, query.clone(), 2, 0).await,
            serde_json::json!([])
        );
        query["offset"] = serde_json::json!(0);
        assert_eq!(
            fetch(&state, query.clone(), 2, 0).await,
            serde_json::json!([expected[0]])
        );
        query["include"] = serde_json::Value::Null;
        assert_eq!(fetch(&state, query, 2, 0).await, serde_json::json!([]));
    }
    let mut query = base.clone();
    query["newest"] = serde_json::json!(false);
    assert_eq!(
        fetch(&state, query, 2, 2).await,
        serde_json::json!([expected[1], expected[0]])
    );
    let mut query = base.clone();
    query["group"] = serde_json::json!("missing");
    query["include"] = expected[0]["id"].clone();
    assert_eq!(fetch(&state, query, 0, 0).await, serde_json::json!([]));
    let mut query = base;
    query["group"] = serde_json::json!("unassigned");
    query["include"] = expected[0]["id"].clone();
    let unassigned = fetch(&state, query, 2, 2).await;
    let items = unassigned.as_array().unwrap();
    assert!(items.iter().all(|item| item["group_id"].is_null()));
    assert!(items.iter().any(|item| item["id"] == "stale"));
    assert!(items.iter().any(|item| item["id"] == "unassigned"));
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).unwrap();
}

#[tokio::test]
async fn session_groups_archive_filter_before_paging() {
    let state = lifecycle_test_state();
    let store = SessionStore::new(&state.history_file);
    for id in ["archived", "active", "unassigned"] {
        store
            .write_session_title_with_origin(id, "Shared topic", SessionTitleOrigin::User)
            .unwrap();
    }
    store
        .write_session_mark(
            "archived",
            true,
            crate::ai::history::MarkMessageUpdate::Keep,
        )
        .unwrap();
    let group = session_groups_response_json(
        create_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Json(serde_json::from_value(serde_json::json!({"name": "Topic"})).unwrap()),
        )
        .await,
    )
    .await;
    let group_id = group["id"].as_str().unwrap();
    for id in ["archived", "active"] {
        assign_session_group(&state, id, Some(group_id)).unwrap();
    }
    let response = set_session_archive(
        State(state.clone()),
        HeaderMap::new(),
        Path("archived".into()),
        Json(SetSessionArchiveReq { archived: true }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        session_groups_response_json(response).await,
        serde_json::json!({"id": "archived", "archived": true})
    );
    assert!(store.read_session_marked("archived").unwrap());
    assert_eq!(
        store.read_session_title("archived").unwrap().as_deref(),
        Some("Shared topic")
    );
    for hidden in [false, true] {
        let response = update_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path(group_id.to_string()),
            Json(serde_json::from_value(serde_json::json!({"hidden": hidden})).unwrap()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            session_groups_response_json(response).await["hidden"],
            hidden
        );
        for (archive, group_filter, marked, expected) in [
            ("exclude", Some(group_id), false, 1),
            ("only", Some(group_id), false, 1),
            ("include", None, false, 3),
            ("unknown-value", None, false, 3),
            ("include", Some("unassigned"), false, 1),
            ("include", Some("missing-group"), false, 0),
            ("include", None, true, 1),
            ("include", Some(group_id), true, 1),
        ] {
            let query = serde_json::from_value(serde_json::json!({
                "archived": archive, "group": group_filter, "query": "shared topic",
                "marked": marked, "limit": 1, "offset": 1, "include": "archived",
            }))
            .unwrap();
            let response = list_sessions(State(state.clone()), HeaderMap::new(), Query(query))
                .await
                .into_response();
            assert_eq!(response.headers()["x-sessions-total"], expected.to_string());
            let items = session_groups_response_json(response).await;
            assert_eq!(
                items.as_array().unwrap().len(),
                if expected > 1 { 1 } else { 0 }
            );
            for item in items.as_array().unwrap() {
                assert!(
                    item.get("group_id").is_some(),
                    "null group_id must be explicit"
                );
            }
        }
    }
    let query = serde_json::from_value(serde_json::json!({"archived": "exclude", "group": group_id, "limit": 1, "include": "archived"})).unwrap();
    let response = list_sessions(State(state.clone()), HeaderMap::new(), Query(query))
        .await
        .into_response();
    let items = session_groups_response_json(response).await;
    assert_eq!(items.as_array().unwrap().len(), 1);
    assert_eq!(items[0]["id"], "active");
    assert_eq!(items[0]["group_id"], group_id);
    for (id, status) in [
        ("../invalid", StatusCode::BAD_REQUEST),
        ("missing", StatusCode::NOT_FOUND),
    ] {
        assert_eq!(
            set_session_archive(
                State(state.clone()),
                HeaderMap::new(),
                Path(id.into()),
                Json(SetSessionArchiveReq { archived: true })
            )
            .await
            .status(),
            status
        );
    }
    assert!(!store.session_exists("missing").unwrap());
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).unwrap();
}

#[tokio::test]
async fn session_groups_hidden_patch_persists_and_get_returns_all() {
    let state = lifecycle_test_state();
    let mut group_ids = Vec::new();
    for name in ["Topic", "Visible"] {
        let response = create_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Json(serde_json::from_value(serde_json::json!({"name": name})).unwrap()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let group = session_groups_response_json(response).await;
        assert_eq!(group["hidden"], false);
        group_ids.push(group["id"].as_str().unwrap().to_string());
    }
    let group_id = &group_ids[0];
    assign_session_group(&state, "lazy-session", Some(group_id)).unwrap();
    for (patch, hidden, name, pinned, order) in [
        (
            serde_json::json!({"hidden": true}),
            true,
            "Topic",
            false,
            1.0,
        ),
        (
            serde_json::json!({"name": "Renamed", "pinned": true, "order": 3.5}),
            true,
            "Renamed",
            true,
            3.5,
        ),
        (
            serde_json::json!({"hidden": false, "pinned": false}),
            false,
            "Renamed",
            false,
            3.5,
        ),
    ] {
        let response = update_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path(group_id.clone()),
            Json(serde_json::from_value(patch).unwrap()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let updated = session_groups_response_json(response).await;
        assert_eq!(updated["hidden"], hidden);
        assert_eq!(updated["name"], name);
        assert_eq!(updated["pinned"], pinned);
        assert_eq!(updated["order"], order);

        let persisted = load_groups(&state.history_file);
        assert_eq!(persisted, groups_snapshot(&state));
        assert_eq!(
            persisted.group_id("lazy-session").as_deref(),
            Some(group_id.as_str())
        );
        let mut reloaded = state.clone();
        reloaded.groups = Arc::new(std::sync::Mutex::new(persisted));
        let response = list_session_groups(State(reloaded), HeaderMap::new()).await;
        assert_eq!(response.status(), StatusCode::OK);
        let listed = session_groups_response_json(response).await;
        let groups = listed["groups"].as_array().unwrap();
        assert_eq!(groups.len(), 2, "GET must retain hidden and visible groups");
        assert_eq!(groups[0]["id"], group_ids[0]);
        assert_eq!(groups[0]["hidden"], hidden);
        assert_eq!(groups[1]["id"], group_ids[1]);
        assert_eq!(groups[1]["hidden"], false);
        assert_eq!(listed["assignments"]["lazy-session"], group_ids[0]);
    }
    assert_eq!(
        update_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path("unassigned".into()),
            Json(serde_json::from_value(serde_json::json!({"hidden": true})).unwrap()),
        )
        .await
        .status(),
        StatusCode::NOT_FOUND,
    );
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).unwrap();
}

#[tokio::test]
async fn session_groups_api_lifecycle_contract() {
    let state = lifecycle_test_state();
    let group = session_groups_response_json(
        create_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Json(serde_json::from_value(serde_json::json!({"name": "  话题  "})).unwrap()),
        )
        .await,
    )
    .await;
    let group_id = group["id"].as_str().unwrap().to_string();
    assert_eq!(group["name"], "话题");
    assert_eq!(group["pinned"], false);
    let updated = update_session_group(
        State(state.clone()),
        HeaderMap::new(),
        Path(group_id.clone()),
        Json(serde_json::from_value(serde_json::json!({"pinned": true, "order": 3.5})).unwrap()),
    )
    .await;
    let updated = session_groups_response_json(updated).await;
    assert_eq!(updated["pinned"], true);
    assert_eq!(updated["order"], 3.5);
    assert_eq!(updated["name"], "话题");
    for name in [" ".to_string(), "界".repeat(41)] {
        assert_eq!(
            create_session_group(
                State(state.clone()),
                HeaderMap::new(),
                Json(serde_json::from_value(serde_json::json!({"name": name})).unwrap())
            )
            .await
            .status(),
            StatusCode::BAD_REQUEST
        );
    }
    let legacy = create_session(
        State(state.clone()),
        HeaderMap::new(),
        axum::body::Bytes::new(),
    )
    .await
    .into_response();
    assert_eq!(legacy.status(), StatusCode::OK);
    assert!(session_groups_response_json(legacy).await["group_id"].is_null());
    let created = create_session(
        State(state.clone()),
        HeaderMap::new(),
        axum::body::Bytes::from(
            serde_json::to_vec(&serde_json::json!({"group_id": group_id})).unwrap(),
        ),
    )
    .await
    .into_response();
    assert_eq!(created.status(), StatusCode::OK);
    let created = session_groups_response_json(created).await;
    let id = created["id"].as_str().unwrap().to_string();
    assert_eq!(created["group_id"], group_id);
    let store = SessionStore::new(&state.history_file);
    assert!(
        !store.session_exists(&id).unwrap(),
        "grouping must preserve lazy creation"
    );
    store
        .write_session_title_with_origin(&id, "Fork source", SessionTitleOrigin::User)
        .unwrap();
    let forked = fork_session(State(state.clone()), HeaderMap::new(), Path(id.clone()))
        .await
        .into_response();
    assert_eq!(forked.status(), StatusCode::OK);
    let forked = session_groups_response_json(forked).await;
    assert_eq!(forked["group_id"], group_id);
    assert_eq!(
        groups_snapshot(&state)
            .group_id(forked["id"].as_str().unwrap())
            .as_deref(),
        Some(group_id.as_str())
    );
    assert_eq!(
        delete_session(State(state.clone()), HeaderMap::new(), Path(id.clone()))
            .await
            .into_response()
            .status(),
        StatusCode::OK
    );
    assert!(groups_snapshot(&state).group_id(&id).is_none());
    assert_eq!(
        set_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path("lazy".into()),
            Json(serde_json::from_value(serde_json::json!({"group_id": group_id})).unwrap())
        )
        .await
        .status(),
        StatusCode::OK
    );
    assert!(!store.session_exists("lazy").unwrap());
    assert_eq!(
        set_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path("lazy".into()),
            Json(serde_json::from_value(serde_json::json!({"group_id": null})).unwrap())
        )
        .await
        .status(),
        StatusCode::OK
    );
    assert!(groups_snapshot(&state).group_id("lazy").is_none());
    assert_eq!(
        create_session(
            State(state.clone()),
            HeaderMap::new(),
            axum::body::Bytes::from_static(b"{\"group_id\":\"unknown\"}")
        )
        .await
        .into_response()
        .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        set_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path("lazy".into()),
            Json(serde_json::from_value(serde_json::json!({"group_id": "unknown"})).unwrap())
        )
        .await
        .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        set_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path("../bad".into()),
            Json(serde_json::from_value(serde_json::json!({"group_id": null})).unwrap())
        )
        .await
        .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        delete_session_group(
            State(state.clone()),
            HeaderMap::new(),
            Path(group_id.clone())
        )
        .await
        .status(),
        StatusCode::OK
    );
    let snapshot = groups_snapshot(&state);
    assert!(snapshot.groups.is_empty());
    assert!(snapshot.assignments.is_empty());
    assert_eq!(load_groups(&state.history_file), snapshot);
    assert!(
        store
            .session_exists(forked["id"].as_str().unwrap())
            .unwrap(),
        "deleting a group must retain sessions"
    );
    assert_eq!(
        delete_session_group(State(state.clone()), HeaderMap::new(), Path(group_id))
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).unwrap();
}

#[test]
fn web_open_slot_allows_owner_reattach_and_rejects_a_second_client() {
    let root = std::env::temp_dir().join(format!(
        "a-open-slot-{}-{}",
        std::process::id(),
        Uuid::new_v4()
    ));
    std::fs::create_dir_all(&root).expect("create temp root");
    let state = ServeState {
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
    };
    claim_web_session(&state, "session-a", "tab-a").expect("first open");
    claim_web_session(&state, "session-a", "tab-a").expect("owner renew");
    let err = claim_web_session(&state, "session-a", "tab-b").expect_err("second tab");
    assert!(err.contains("already open"), "{err}");
    release_web_session(&state, "session-a", "tab-a");
    claim_web_session(&state, "session-a", "tab-b").expect("after release");
}

/// Preview-path resolution is the security-bearing piece of
/// `GET /sessions/{id}/file`: both roots accept media, and everything
/// else (traversal, foreign paths, non-media, directories, oversized
/// files) is refused with a distinguishable reason.
#[test]
fn resolve_preview_accepts_media_inside_the_roots_only() {
    use super::{MAX_PREVIEW_BYTES, PreviewReject, resolve_preview};
    let base = std::env::temp_dir().join(format!(
        "a-serve-preview-{}-{}",
        std::process::id(),
        Uuid::new_v4()
    ));
    let workspace = base.join("workspace");
    let assets = base.join("s1.assets");
    std::fs::create_dir_all(&workspace).expect("workspace");
    std::fs::create_dir_all(&assets).expect("assets");
    std::fs::write(workspace.join("chart.svg"), b"<svg/>").expect("chart");
    std::fs::write(workspace.join("shot.PNG"), b"png").expect("shot");
    std::fs::write(workspace.join("notes.txt"), b"nope").expect("notes");
    std::fs::write(assets.join("paste-1.webp"), b"webp").expect("paste");
    std::fs::write(assets.join("speech-1.mp3"), b"audio").expect("speech");
    std::fs::write(base.join("outside.png"), b"outside").expect("outside");
    let roots = vec![workspace.clone(), assets.clone()];

    let got = resolve_preview("chart.svg", &roots).expect("relative workspace path");
    assert_eq!(got.content_type, "image/svg+xml");
    assert_eq!(
        got.path,
        workspace.join("chart.svg").canonicalize().expect("canon")
    );
    assert_eq!(
        resolve_preview("shot.PNG", &roots)
            .expect("uppercase ext")
            .content_type,
        "image/png",
        "the allowlist is case-insensitive"
    );
    // Absolute paths are checked against the same roots, so a file that
    // only lives in the session assets dir is still servable.
    let abs = assets.join("paste-1.webp");
    assert_eq!(
        resolve_preview(abs.to_str().expect("utf8"), &roots)
            .expect("assets path")
            .content_type,
        "image/webp"
    );
    assert_eq!(
        resolve_preview("speech-1.mp3", &roots)
            .expect("relative session audio")
            .content_type,
        "audio/mpeg",
        "bare generated media names fall back to the session assets root"
    );

    assert_eq!(
        resolve_preview("", &roots).unwrap_err(),
        PreviewReject::BadRequest
    );
    assert_eq!(
        resolve_preview("notes.txt", &roots).unwrap_err(),
        PreviewReject::BadRequest,
        "non-media extensions stay invisible even inside the root"
    );
    assert_eq!(
        resolve_preview("missing.png", &roots).unwrap_err(),
        PreviewReject::Missing
    );
    assert_eq!(
        resolve_preview("../outside.png", &roots).unwrap_err(),
        PreviewReject::Outside,
        "a traversal out of the root must not resolve"
    );
    assert_eq!(
        resolve_preview(base.join("outside.png").to_str().expect("utf8"), &roots).unwrap_err(),
        PreviewReject::Outside,
        "an absolute path outside both roots is refused"
    );
    std::fs::create_dir_all(workspace.join("dir.png")).expect("dir");
    assert_eq!(
        resolve_preview("dir.png", &roots).unwrap_err(),
        PreviewReject::Missing,
        "a directory is not a previewable file"
    );
    let big = workspace.join("big.png");
    std::fs::File::create(&big)
        .expect("big")
        .set_len(MAX_PREVIEW_BYTES + 1)
        .expect("len");
    assert_eq!(
        resolve_preview("big.png", &roots).unwrap_err(),
        PreviewReject::TooLarge
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(base.join("outside.png"), workspace.join("link.png"))
            .expect("symlink");
        assert_eq!(
            resolve_preview("link.png", &roots).unwrap_err(),
            PreviewReject::Outside,
            "a symlink out of the root is refused like a traversal"
        );
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The preview route end to end: bearer auth, the bytes and content type
/// the page needs, SVG hardening, and every request-level refusal.
#[tokio::test]
async fn file_route_serves_images_and_guards_access() {
    use axum::{http::StatusCode, response::IntoResponse as _};

    use super::SessionStore;

    async fn call(state: super::ServeState, auth: bool, path: &str) -> super::Response {
        use axum::response::IntoResponse as _;
        let mut headers = axum::http::HeaderMap::new();
        if auth {
            headers.insert(
                axum::http::header::AUTHORIZATION,
                axum::http::HeaderValue::from_static("Bearer t"),
            );
        }
        super::get_session_file(
            axum::extract::State(state),
            headers,
            axum::extract::Path("s1".to_string()),
            axum::extract::Query(super::FileQuery {
                path: path.to_string(),
                asset: false,
            }),
        )
        .await
        .into_response()
    }
    let base = std::env::temp_dir().join(format!(
        "a-serve-file-route-{}-{}",
        std::process::id(),
        Uuid::new_v4()
    ));
    std::fs::create_dir_all(&base).expect("base");
    // This session has no virtual cwd, so its preview root falls back to
    // the process cwd. Keep `base` outside that root so outside-path assertions
    // retain their meaning. Unique filenames avoid collisions between tests
    // sharing the cwd.
    let unique = format!(
        "a-serve-file-route-{}-{}",
        std::process::id(),
        Uuid::new_v4()
    );
    let cwd_root = std::env::current_dir().unwrap_or_else(|_| std::env::temp_dir());
    let chart = cwd_root.join(format!("{unique}.svg"));
    let notes = cwd_root.join(format!("{unique}.txt"));
    std::fs::write(&chart, b"<svg/>").expect("svg");
    std::fs::write(&notes, b"nope").expect("notes");
    std::fs::write(base.join("outside.png"), b"outside").expect("outside");
    let history_file = base.join("history.sqlite");
    let assets = SessionStore::new(&history_file).session_assets_dir("s1");
    std::fs::create_dir_all(&assets).expect("assets");
    std::fs::write(assets.join("pasted.png"), b"png-bytes").expect("pasted");
    let state = super::ServeState {
        history_file,
        token: "t".to_string(),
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
    };

    let chart_name = format!("{unique}.svg");
    let notes_name = format!("{unique}.txt");
    let resp = call(state.clone(), false, &chart_name).await;
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    let resp = call(state.clone(), true, &chart_name).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/svg+xml")
    );
    assert_eq!(
        resp.headers()
            .get(axum::http::header::CONTENT_SECURITY_POLICY)
            .and_then(|v| v.to_str().ok()),
        Some("default-src 'none'; style-src 'unsafe-inline'; sandbox"),
        "an SVG preview must not be able to script this origin"
    );
    assert_eq!(
        resp.headers()
            .get(axum::http::header::X_CONTENT_TYPE_OPTIONS)
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    let body = axum::body::to_bytes(resp.into_body(), 1024)
        .await
        .expect("body");
    assert_eq!(&body[..], b"<svg/>");

    let pasted = assets.join("pasted.png");
    let resp = call(state.clone(), true, pasted.to_str().expect("utf8")).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/png"),
        "session assets are the second allowed root"
    );
    assert!(
        resp.headers()
            .get(axum::http::header::CONTENT_SECURITY_POLICY)
            .is_none(),
        "only SVG carries the sandbox header"
    );

    let resp = call(state.clone(), true, &notes_name).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let resp = call(state.clone(), true, "missing.png").await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let resp = call(
        state.clone(),
        true,
        base.join("outside.png").to_str().expect("utf8"),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    let mut bad_id_state = state.clone();
    bad_id_state.token = String::new();
    let resp = super::get_session_file(
        axum::extract::State(bad_id_state),
        axum::http::HeaderMap::new(),
        axum::extract::Path("bad id".to_string()),
        axum::extract::Query(super::FileQuery {
            path: chart_name.clone(),
            asset: false,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let _ = std::fs::remove_file(&chart);
    let _ = std::fs::remove_file(&notes);
    let _ = std::fs::remove_dir_all(&base);
}

/// Confirmation frames must survive the decoder like any other kind, with
/// their JSON payload relayed verbatim (the client parses it as JSON).
#[test]
fn decoder_passes_confirmation_frames_through() {
    use crate::ai::background::ServeLiveKind;
    let wire = [
        test_frame(
            ServeLiveKind::ConfirmRequest,
            br#"{"id":7,"prompt":"proceed?"}"#,
        ),
        test_frame(ServeLiveKind::ConfirmDone, br#"{"id":7}"#),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    assert_eq!(
        decoder.push(&wire),
        vec![
            ServeLiveEvent::ConfirmRequest(r#"{"id":7,"prompt":"proceed?"}"#.to_string()),
            ServeLiveEvent::ConfirmDone(r#"{"id":7}"#.to_string()),
        ]
    );
}

#[test]
fn decoder_passes_subagent_progress_through() {
    use crate::ai::background::ServeLiveKind;
    let mut decoder = ServeFrameDecoder::default();
    assert_eq!(
        decoder.push(&test_frame(
            ServeLiveKind::SubagentProgress,
            b"[subagents] running: 2 | done: 1",
        )),
        vec![ServeLiveEvent::SubagentProgress(
            "[subagents] running: 2 | done: 1".to_string(),
        )]
    );
}

#[tokio::test]
async fn task_report_json_frames_reassemble_and_replay_complete_tool_and_progress_events() {
    use crate::ai::background::{ServeLiveKind, serve_json_frames, serve_tool_result_payload};
    use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
    let first_body = format!(
        "  exact bytes  \n{}\n[task_id=forged]\n",
        "界🙂\\\"\n".repeat(5000)
    );
    let mut report = TaskReport::for_task(TaskReportTask {
        task_id: Some("task-first".into()),
        description: "line one\n  line two  ".into(),
        agent: "build".into(),
        model: "Model with spaces".into(),
        status: "completed".into(),
        output: Some(first_body.clone()),
        ..TaskReportTask::default()
    });
    report.tasks.push(TaskReportTask {
        task_id: Some("task-second".into()),
        description: "Second task".into(),
        agent: "review".into(),
        model: "second model".into(),
        status: "waiting".into(),
        active: true,
        ..TaskReportTask::default()
    });
    let call = crate::ai::types::ToolCall {
        id: "call".into(),
        tool_type: "function".into(),
        function: crate::ai::types::FunctionCall {
            name: "task_wait".into(),
            arguments: "{}".into(),
        },
    };
    let result = crate::ai::types::ToolResult {
        tool_call_id: "call".into(),
        content: first_body.clone(),
        task_report: Some(report.clone()),
    };
    let tool = serve_tool_result_payload(&call, &result, true, false, true).unwrap();
    let progress =
        serde_json::json!({"text":"unchanged terminal status", "task_report":report}).to_string();
    let frames = serve_json_frames(ServeLiveKind::Tool, &tool);
    assert!(frames.len() > 2);
    for (_, payload) in &frames {
        assert!(payload.len() <= crate::ai::background::MAX_SERVE_FRAME_BYTES);
    }
    let wire = frames
        .iter()
        .chain(serve_json_frames(ServeLiveKind::SubagentProgress, &progress).iter())
        .flat_map(|(kind, payload)| test_frame(*kind, payload.as_bytes()))
        .collect::<Vec<_>>();
    let mut decoder = ServeFrameDecoder::default();
    let events = wire
        .chunks(137)
        .flat_map(|chunk| decoder.push(chunk))
        .collect::<Vec<_>>();
    assert_eq!(
        events,
        vec![
            ServeLiveEvent::Tool(tool.clone()),
            ServeLiveEvent::SubagentProgress(progress.clone())
        ]
    );
    assert!(decoder.finish().is_empty());
    let bus = SessionEventBus::default();
    let log = bus.begin("task-report-test");
    for event in events {
        let sse = live_event(event).unwrap();
        log.publish(&sse.kind, &sse.data);
        let response = Sse::new(stream::iter([Ok::<_, std::convert::Infallible>(
            sse.clone().into_event(),
        )]))
        .into_response();
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains(&format!("event: {}", sse.kind)));
        assert!(text.contains(&sse.data));
    }
    let (replay, _, _, _) = bus.snapshot("task-report-test", 0).unwrap();
    assert_eq!(replay.len(), 2);
    assert_eq!(replay[0].data, tool);
    assert_eq!(replay[1].data, progress);
    let restored: serde_json::Value = serde_json::from_str(&replay[0].data).unwrap();
    assert_eq!(restored["task_report"]["tasks"][0]["output"], first_body);

    let mut truncated = ServeFrameDecoder::default();
    for (index, (kind, payload)) in frames.iter().enumerate() {
        if index == 1 {
            continue;
        }
        assert!(
            truncated
                .push(&test_frame(*kind, payload.as_bytes()))
                .is_empty()
        );
    }
    assert!(
        truncated.finish().is_empty(),
        "a dropped chunk must never become a corrupted authoritative report"
    );
}

#[tokio::test]
async fn task_report_cold_and_filtered_history_expose_complete_metadata_beside_verbatim_content() {
    use crate::ai::history::Message;
    use crate::ai::tools::task_tools::{TaskReport, TaskReportTask};
    let state = lifecycle_test_state();
    let root = state.history_file.parent().unwrap().to_path_buf();
    let store = SessionStore::new(&state.history_file);
    let body = format!(
        "  full body  \n{}\n[task_id=literal]\n",
        "evidence ".repeat(4000)
    );
    let report = TaskReport::for_task(TaskReportTask {
        task_id: Some("task-history".into()),
        description: "Description\n  second line  ".into(),
        agent: "build".into(),
        model: "Model with spaces".into(),
        status: "completed".into(),
        output: Some(body.clone()),
        ..TaskReportTask::default()
    });
    let message = Message {
        role: "tool".into(),
        content: serde_json::json!(&body),
        tool_call_id: Some("call".into()),
        tool_calls: None,
        reasoning_content: TaskReport::message_metadata(Some(&report)),
    };
    crate::ai::history::append_history_messages(
        &store.session_history_file("task-report-history"),
        std::slice::from_ref(&message),
    )
    .unwrap();
    for query in [
        serde_json::json!({}),
        serde_json::json!({"role":"tool"}),
        serde_json::json!({"limit":1}),
    ] {
        let response = super::read_history(
            State(state.clone()),
            HeaderMap::new(),
            Path("task-report-history".into()),
            Query(serde_json::from_value(query).unwrap()),
        )
        .await
        .into_response();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let rows: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(rows[0]["content"], body);
        assert_eq!(
            rows[0]["task_report"],
            serde_json::to_value(&report).unwrap()
        );
        assert!(rows[0].get("reasoning_content").is_none());
    }
    let restored = store.read_all_messages("task-report-history").unwrap();
    assert_eq!(restored[0], message);
    assert_eq!(TaskReport::from_message(&restored[0]), Some(report));
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn serve_tool_lifecycle_decoder_and_sse_preserve_order() {
    use crate::ai::background::{
        ServeLiveKind, serve_tool_finished_payload, serve_tool_started_payload,
    };
    use axum::response::IntoResponse;
    let call = crate::ai::types::ToolCall {
        id: "tool-id".into(),
        tool_type: "function".into(),
        function: crate::ai::types::FunctionCall {
            name: "read_file".into(),
            arguments: r#"{"file_path":"源.txt"}"#.into(),
        },
    };
    let started = serve_tool_started_payload(&call).unwrap();
    let finished = serve_tool_finished_payload(&call, "read failed", false, false, true).unwrap();
    let wire = [
        test_frame(ServeLiveKind::Tool, started.as_bytes()),
        test_frame(ServeLiveKind::Tool, finished.as_bytes()),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    let events: Vec<_> = wire
        .iter()
        .flat_map(|byte| decoder.push(&[*byte]))
        .collect();
    assert_eq!(
        events,
        vec![
            ServeLiveEvent::Tool(started.clone()),
            ServeLiveEvent::Tool(finished.clone())
        ]
    );
    assert!(decoder.finish().is_empty());
    let response = Sse::new(stream::iter(events.into_iter().map(|event| {
        Ok::<_, std::convert::Infallible>(live_event(event).unwrap().into_event())
    })))
    .into_response();
    let bytes = axum::body::to_bytes(response.into_body(), 16384)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(text.matches("event: tool").count(), 2, "{text}");
    assert!(text.contains(&started), "{text}");
    assert!(text.contains(&finished), "{text}");
}

/// Input-request frames (the serve-client text channel) survive the
/// decoder like confirmation frames, payload relayed verbatim.
#[test]
fn decoder_passes_input_frames_through() {
    use crate::ai::background::ServeLiveKind;
    let wire = [
        test_frame(
            ServeLiveKind::InputRequest,
            br#"{"id":9,"prompt":"paste the code:"}"#,
        ),
        test_frame(ServeLiveKind::InputDone, br#"{"id":9}"#),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    assert_eq!(
        decoder.push(&wire),
        vec![
            ServeLiveEvent::InputRequest(r#"{"id":9,"prompt":"paste the code:"}"#.to_string()),
            ServeLiveEvent::InputDone(r#"{"id":9}"#.to_string()),
        ]
    );
}

/// Read-only followers can tail an owned session without claiming its
/// write slot.
#[tokio::test]
async fn session_events_stream_allows_a_read_only_follower() {
    use super::EventsQuery;
    use axum::body::to_bytes;
    use axum::extract::{Path, Query, State};

    let state = lifecycle_test_state();
    let log = state.events.begin("s-shared");
    log.publish("thinking", r#"{"text":"hi"}"#);
    log.finish();
    claim_web_session(&state, "s-shared", "owner").expect("claim owner");

    // A phone or a second tab tails the same log without claiming the session.
    let response = stream_session_events(
        State(state.clone()),
        HeaderMap::new(),
        Path("s-shared".to_string()),
        Query(EventsQuery {
            after: 0,
            tail: None,
            client: "follower".to_string(),
        }),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "a follower must be able to tail the log"
    );
    let bytes = to_bytes(response.into_body(), 16384).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains("event: thinking"), "{text}");

    // Mutation keeps one owner: the follower cannot claim the session.
    assert!(
        claim_web_session(&state, "s-shared", "follower").is_err(),
        "a second client must not take over a session for writing"
    );
}

/// A change published after the attach snapshot but before the follower
/// waits must still wake it: the change signal is versioned and subscribed
/// before the snapshot, so the first event is not delayed to the backstop.
#[tokio::test]
async fn session_events_stream_sees_a_change_published_after_the_snapshot() {
    use super::EventsQuery;
    use axum::body::BodyDataStream;
    use axum::extract::{Path, Query, State};
    use futures_util::StreamExt;

    /// Read the next event frame, skipping keep-alive comments.
    async fn next_event(body: &mut BodyDataStream) -> String {
        tokio::time::timeout(CHANGE_BACKSTOP / 2, async {
            while let Some(frame) = body.next().await {
                let frame = frame.expect("frame");
                let text = String::from_utf8(frame.to_vec()).expect("utf-8");
                if !text.starts_with(':') {
                    return text;
                }
            }
            panic!("the stream ended before the event arrived");
        })
        .await
        .expect("the event must arrive well before the change backstop")
    }

    let state = lifecycle_test_state();
    let log = state.events.begin("s-raced");
    // The handler snapshots the (empty) backlog before it returns. The body is
    // first polled below, so this change lands between the snapshot and the
    // wait: a signal raised only for waiters registered by then is lost here.
    let response = stream_session_events(
        State(state),
        HeaderMap::new(),
        Path("s-raced".to_string()),
        Query(EventsQuery {
            after: 0,
            tail: None,
            client: "test".to_string(),
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    log.publish("delta", "raced");

    let mut body = response.into_body().into_data_stream();
    let first = next_event(&mut body).await;
    assert!(first.contains("event: delta"), "{first}");
    assert!(first.contains("data: raced"), "{first}");
    // The follower is live again: the next change arrives at once and the
    // raced one is not delivered a second time.
    log.publish("delta", "next");
    let second = next_event(&mut body).await;
    assert!(second.contains("data: next"), "{second}");
    assert!(!second.contains("data: raced"), "{second}");
    // The turn ends: the terminal marker follows without waiting.
    log.finish();
    let done = next_event(&mut body).await;
    assert!(done.contains("event: done"), "{done}");
}

/// A reattach can cap the replay to the newest records without replaying the
/// same backlog again from the live cursor.
#[tokio::test]
async fn session_events_stream_honors_a_tail_cap() {
    use super::EventsQuery;
    use axum::body::to_bytes;
    use axum::extract::{Path, Query, State};

    let state = lifecycle_test_state();
    let log = state.events.begin("s-tail");
    for text in ["one", "two", "three", "four"] {
        log.publish("delta", text);
    }
    log.finish();
    let response = stream_session_events(
        State(state),
        HeaderMap::new(),
        Path("s-tail".to_string()),
        Query(EventsQuery {
            after: 0,
            tail: Some(2),
            client: "test".to_string(),
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 16384).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(!text.contains("data: one"), "{text}");
    assert!(!text.contains("data: two"), "{text}");
    assert!(text.contains("data: three"), "{text}");
    assert!(text.contains("data: four"), "{text}");
    assert_eq!(
        text.matches("event: delta").count(),
        2,
        "the tail must not replay the dropped records from the live cursor: {text}"
    );
}

#[tokio::test]
async fn session_events_stream_reports_replay_user_message_id() {
    use axum::body::to_bytes;

    const HEADER: &str = "x-replay-user-message-id";
    let state = lifecycle_test_state();
    let id = "s-replay-owner";
    seed_rewind_session(&state, id, &["user", "assistant"]);
    let attach = |after, tail| {
        stream_session_events(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.to_string()),
            Query(EventsQuery {
                after,
                tail,
                client: "test".to_string(),
            }),
        )
    };
    assert!(!attach(0, None).await.headers().contains_key(HEADER));

    let store = SessionStore::new(&state.history_file);
    let mut metadata = history::ServeTurnMetadata::new(store, id.into());
    let log = state.events.begin(id);
    let (client, _live) = mpsc::channel(8);
    let tx = TurnEventSink::new(Arc::clone(&log), client);
    tx.send(ServeSse::new("", "starting"));
    assert!(!attach(0, None).await.headers().contains_key(HEADER));

    seed_rewind_session(&state, id, &["user"]);
    forward_live_event(
        ServeLiveEvent::ThinkingStart,
        &AtomicBool::new(false),
        &tx,
        &TurnSendTiming::default(),
        std::time::Instant::now(),
        None,
        Some(&mut metadata),
    );
    let tool = r#"{"id":"read-1","name":"read_file","phase":"finished","output":"result"}"#;
    tx.send(ServeSse::new("tool", tool));
    let capped = attach(0, Some(1)).await;
    assert_eq!(capped.headers()[HEADER], "3");

    // Evict the decorated frame and leave a single metadata-free replay record.
    tx.send(ServeSse::new("delta", "x".repeat(types::MAX_EVENT_BYTES)));
    tx.send(ServeSse::new("tool", tool));
    drop(tx);
    let (backlog, _) = log.since(0);
    assert_eq!(backlog.len(), 1);
    assert_eq!(backlog[0].data, tool);

    // Canonical history may already contain a newer prompt when replay starts.
    seed_rewind_session(&state, id, &["assistant", "user"]);
    let response = attach(0, None).await;
    assert_eq!(response.headers()[HEADER], "3");
    let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.contains("event: tool"), "{text}");
    assert!(!text.contains("user_message"), "{text}");
    assert!(
        !attach(backlog[0].seq, None)
            .await
            .headers()
            .contains_key(HEADER)
    );

    let next = state.events.begin(id);
    next.publish("delta", "another turn");
    next.finish();
    assert!(!attach(0, None).await.headers().contains_key(HEADER));

    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[tokio::test]
async fn serve_proxy_backend_survives_replay_tail_and_log_eviction() {
    use crate::ai::background::ServeLiveKind;

    const HEADER: &str = "x-replay-proxy-backend";
    let state = lifecycle_test_state();
    let id = "proxy-replay";
    let attach = |tail| {
        stream_session_events(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.to_owned()),
            Query(EventsQuery {
                after: 0,
                tail,
                client: String::new(),
            }),
        )
    };
    seed_rewind_session(&state, id, &["user", "assistant"]);
    let store = SessionStore::new(&state.history_file);
    let mut metadata = history::ServeTurnMetadata::new(store, id.to_owned());
    seed_rewind_session(&state, id, &["user"]);
    let log = state.events.begin(id);
    let (client, mut live) = mpsc::channel(8);
    let tx = TurnEventSink::new(Arc::clone(&log), client);
    assert!(!attach(None).await.headers().contains_key(HEADER));

    let wire = [
        test_frame(ServeLiveKind::ProxyBackend, b"unknown"),
        test_frame(ServeLiveKind::ProxyBackend, b"traecli"),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    let events = decoder.push(&wire);
    assert_eq!(events, [ServeLiveEvent::ProxyBackend(BackendId::TRAECLI)]);
    for event in events {
        forward_live_event(
            event,
            &AtomicBool::new(false),
            &tx,
            &TurnSendTiming::default(),
            std::time::Instant::now(),
            None,
            Some(&mut metadata),
        );
    }
    let live_event = live.try_recv().unwrap().unwrap();
    assert_eq!(live_event.kind, "proxy_backend");
    let payload: serde_json::Value = serde_json::from_str(&live_event.data).unwrap();
    assert_eq!(payload["backend"], "traecli");
    assert_eq!(payload["user_message"]["message_id"], 3);

    tx.send(delta_event("recent".into()));
    assert_eq!(attach(Some(1)).await.headers()[HEADER], "traecli");
    tx.send(delta_event("x".repeat(types::MAX_EVENT_BYTES)));
    tx.send(delta_event("tail".into()));
    drop(tx);
    let (backlog, _) = log.since(0);
    assert_eq!(backlog.len(), 1);
    assert_eq!(backlog[0].event, "delta");
    assert_eq!(attach(None).await.headers()[HEADER], "traecli");

    let next = state.events.begin(id);
    next.publish("thinking_start", "");
    next.finish();
    assert!(!attach(None).await.headers().contains_key(HEADER));
    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

/// Reattach streams close with the turn stream's terminal marker so clients
/// can distinguish completion from a dropped connection and avoid repeatedly
/// rebuilding their progress view.
#[tokio::test]
async fn session_events_stream_ends_with_the_terminal_marker() {
    use super::EventsQuery;
    use axum::body::to_bytes;
    use axum::extract::{Path, Query, State};

    let state = lifecycle_test_state();
    // A session whose turn already finished: the backlog replays, then the
    // stream closes with the terminal marker.
    let log = state.events.begin("s-finished");
    log.publish("thinking", r#"{"text":"hi"}"#);
    log.finish();
    claim_web_session(&state, "s-finished", "test").expect("claim finished");
    let response = stream_session_events(
        State(state.clone()),
        HeaderMap::new(),
        Path("s-finished".to_string()),
        Query(EventsQuery {
            after: 0,
            tail: None,
            client: "test".to_string(),
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 16384).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains("event: thinking"), "{text}");
    assert!(text.contains("event: done"), "{text}");
    assert!(
        text.rfind("event: done") > text.rfind("event: thinking"),
        "the terminal marker must come last: {text}"
    );

    // A session with no event log still returns a terminal marker so
    // clients can distinguish completion from a lost stream.
    claim_web_session(&state, "s-missing", "test").expect("claim missing");
    let response = stream_session_events(
        State(state),
        HeaderMap::new(),
        Path("s-missing".to_string()),
        Query(EventsQuery {
            after: 0,
            tail: None,
            client: "test".to_string(),
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 16384).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains("event: done"), "{text}");
}

/// A sibling test's `Command::spawn` that forked while a lease was open holds
/// the inherited open file description until its `exec` closes the CLOEXEC
/// descriptor, so a dropped lease stays observable as held for that window.
/// Both helpers poll the released state instead of sampling it once; the
/// callers keep asserting the released state afterwards.
#[cfg(unix)]
fn wait_for_released_lease(mut released: impl FnMut() -> bool) {
    for _ in 0..500 {
        if released() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(unix)]
async fn wait_for_released_confirm(state: &super::ServeState, id: &str) {
    use axum::extract::{Path, State};
    use axum::http::HeaderMap;
    use axum::response::IntoResponse;

    for _ in 0..500 {
        let read = super::get_confirm(State(state.clone()), HeaderMap::new(), Path(id.to_string()))
            .await
            .into_response();
        let body = axum::body::to_bytes(read.into_body(), 4096)
            .await
            .expect("body");
        let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
        let remote = &view["remote"];
        if remote.is_null() {
            return;
        }
        // Only this process's inherited description may still hold the lease:
        // the owner is our pid, or `true` when the lock file was cleared.
        assert!(
            remote == &serde_json::json!(std::process::id().to_string())
                || remote == &serde_json::Value::Bool(true),
            "foreign lease owner while waiting for release: {remote}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

/// A terminal or `/bg` turn holds the cross-process turn lease but never
/// appears in the daemon's `active_turns`. `/confirm` must report its owner so
/// the page can follow history instead of treating the session as idle.
#[cfg(unix)]
#[tokio::test]
async fn confirm_reports_a_remote_turn_owner_from_the_turn_lease() {
    use axum::{
        extract::{Path, State},
        http::HeaderMap,
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let store = SessionStore::new(state.history_file.as_path());
    let history = store.session_history_file("sid");
    if let Some(parent) = history.parent() {
        std::fs::create_dir_all(parent).expect("create history root");
    }
    std::fs::write(&history, b"").expect("create history file");
    let lease =
        aios_kernel::flock::TurnLease::acquire(&history, "sid").expect("terminal turn lease");

    let read = super::get_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    let body = axum::body::to_bytes(read.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["running"], false);
    assert_eq!(view["remote"], std::process::id().to_string());

    drop(lease);
    wait_for_released_confirm(&state, "sid").await;
    let read = super::get_confirm(State(state), HeaderMap::new(), Path("sid".to_string()))
        .await
        .into_response();
    let body = axum::body::to_bytes(read.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["remote"], serde_json::Value::Null);
}

/// A foreground loop parked on background work holds only the work lease.
/// `/confirm` must still report its owner so the page can show progress.
#[cfg(unix)]
#[tokio::test]
async fn confirm_reports_a_remote_turn_owner_from_the_work_lease() {
    use axum::{
        extract::{Path, State},
        http::HeaderMap,
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let store = SessionStore::new(state.history_file.as_path());
    let history = store.session_history_file("sid");
    if let Some(parent) = history.parent() {
        std::fs::create_dir_all(parent).expect("create history root");
    }
    std::fs::write(&history, b"").expect("create history file");
    let lease =
        aios_kernel::flock::SessionWorkLease::acquire(&history, "sid").expect("parked work lease");

    let read = super::get_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    let body = axum::body::to_bytes(read.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["running"], false);
    assert_eq!(view["remote"], std::process::id().to_string());
    assert_eq!(view["adopted"], false);

    drop(lease);
}

/// A child inherited from a previous daemon has no local stream or confirm
/// pipe, but its pid is still interruptible. The page needs both facts.
#[cfg(unix)]
#[tokio::test]
async fn confirm_reports_an_adopted_turn_as_remote_with_its_pid() {
    use axum::{
        extract::{Path, State},
        http::HeaderMap,
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    state
        .active_turns
        .lock()
        .expect("turns")
        .insert("sid".to_string(), 4242);
    state
        .adopted_turns
        .lock()
        .expect("adopted")
        .insert("sid".to_string());

    let read = super::get_confirm(State(state), HeaderMap::new(), Path("sid".to_string()))
        .await
        .into_response();
    let body = axum::body::to_bytes(read.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["running"], false);
    assert_eq!(view["turn"], 0);
    assert_eq!(view["remote"], "4242");
    assert_eq!(view["adopted"], true);
}

/// An SSE submission must leave an adopted child reachable by Stop.
#[cfg(unix)]
#[tokio::test]
async fn adopted_turn_rejects_new_sse_and_preserves_stop_target() {
    use std::os::unix::process::ExitStatusExt;

    let mut state = lifecycle_test_state();
    let root = state.history_file.parent().unwrap().to_path_buf();
    let path = root.join("active-turns.json");
    state.active_turns_file = Some(path.clone());
    let mut child = std::process::Command::new("/bin/sleep")
        .arg("5")
        .spawn()
        .expect("synthetic adopted child");
    let pid = child.id();
    let id = "adopted-session";
    state.active_turns.lock().unwrap().insert(id.into(), pid);
    state.adopted_turns.lock().unwrap().insert(id.into());
    super::turn::persist_active_turn_map(Some(&path), &state.active_turns);

    let req = serde_json::from_value(serde_json::json!({
        "prompt": "new submission",
        "title_seed": ""
    }))
    .unwrap();
    let reply = super::post_turn_sse(
        State(state.clone()),
        HeaderMap::new(),
        Path(id.into()),
        Json(req),
    )
    .await
    .into_response();
    assert_eq!(reply.status(), StatusCode::CONFLICT);
    assert_eq!(state.active_turns.lock().unwrap().get(id), Some(&pid));
    assert_eq!(super::turn::load_active_turns(&path).get(id), Some(&pid));

    let cd = |command| {
        super::post_session_cd(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.into()),
            Json(super::CdCommandRequest { command }),
        )
    };
    assert_eq!(
        cd(format!("/cd {}", root.display())).await.status(),
        StatusCode::CONFLICT,
    );
    assert_eq!(cd("/pwd".to_owned()).await.status(), StatusCode::OK);
    let req = serde_json::from_value(serde_json::json!({
        "subagents": { "action": "reset" }
    }))
    .unwrap();
    let change_backend = super::set_session_config(
        State(state.clone()),
        HeaderMap::new(),
        Path(id.into()),
        Json(req),
    )
    .await;
    assert_eq!(change_backend.into_response().status(), StatusCode::CONFLICT);

    let reply = super::post_interrupt(State(state), HeaderMap::new(), Path(id.into()))
        .await
        .into_response();
    let body = axum::body::to_bytes(reply.into_body(), 1024).await.unwrap();
    let reply: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let status = child.wait().unwrap();
    assert_eq!(reply["interrupted"], true);
    assert_eq!(status.signal(), Some(libc::SIGINT));
    std::fs::remove_dir_all(root).unwrap();
}

/// The durable map is only a recovery hint: a pid is adopted only while it
/// still owns the session's turn or work lease.
#[cfg(unix)]
#[test]
fn active_turns_persist_and_restore_only_a_lease_owner() {
    let state = lifecycle_test_state();
    let store = SessionStore::new(state.history_file.as_path());
    let history = store.session_history_file("sid");
    if let Some(parent) = history.parent() {
        std::fs::create_dir_all(parent).expect("create history root");
    }
    std::fs::write(&history, b"").expect("create history file");
    let path = state
        .history_file
        .parent()
        .expect("root")
        .join("active-turns.json");
    let pid = std::process::id();
    let lease = aios_kernel::flock::TurnLease::acquire(&history, "sid").expect("turn lease");
    let mut persisted = std::collections::HashMap::new();
    persisted.insert("sid".to_string(), pid);
    super::turn::persist_active_turns(&path, &persisted);

    let (turns, adopted) = super::restore_active_turns(&state.history_file, Some(&path));
    assert_eq!(turns.get("sid"), Some(&pid));
    assert!(adopted.contains("sid"));

    drop(lease);
    wait_for_released_lease(|| {
        super::restore_active_turns(&state.history_file, Some(&path))
            .0
            .is_empty()
    });
    let (turns, adopted) = super::restore_active_turns(&state.history_file, Some(&path));
    assert!(turns.is_empty());
    assert!(adopted.is_empty());
    assert!(!path.exists(), "stale entries must not survive a restart");
}

/// A guard writes its pid while the child runs and removes it on reap.
#[cfg(unix)]
#[test]
fn active_turn_guard_mirrors_its_registry_to_disk() {
    let state = lifecycle_test_state();
    let path = state
        .history_file
        .parent()
        .expect("root")
        .join("guard.json");
    {
        let _guard = super::ActiveTurnGuard::register(&state.active_turns, "s1", 4242, Some(&path));
        let persisted = super::turn::load_active_turns(&path);
        assert_eq!(persisted.get("s1"), Some(&4242));
    }
    assert!(super::turn::load_active_turns(&path).is_empty());
}

/// Shutdown signal delivery targets adopted children too, and the drain waits
/// only while their lease can still be observed.
#[cfg(unix)]
#[tokio::test]
async fn drain_interrupts_and_reaps_an_adopted_turn() {
    let state = lifecycle_test_state();
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("synthetic turn child");
    let pid = child.id();
    let waiter = std::thread::spawn(move || {
        let _ = child.wait();
    });
    state
        .active_turns
        .lock()
        .expect("turns")
        .insert("sid".to_string(), pid);
    state
        .adopted_turns
        .lock()
        .expect("adopted")
        .insert("sid".to_string());

    super::drain_active_turns(&state).await;
    assert!(
        state.active_turns.lock().expect("turns").is_empty(),
        "a drained adopted child must leave the registry"
    );
    let _ = waiter.join();
}

#[cfg(unix)]
#[test]
fn session_activity_mapping_prefers_active_turns_and_preserves_unknown() {
    use super::sessions::session_activity;
    use aios_kernel::flock::{SessionWorkLease, TurnLease};

    let state = lifecycle_test_state();
    let store = SessionStore::new(state.history_file.as_path());
    let history = store.session_history_file("samehead-a");
    let lock = history.with_extension("turn.lock");
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Idle
    );
    let lease = TurnLease::acquire(&history, "samehead-a").expect("remote lease");
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Running
    );
    assert_eq!(
        session_activity(&state, &store, "samehead-b"),
        SessionActivity::Idle
    );
    std::fs::write(&lock, "").expect("clear held owner");
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Running
    );
    state
        .active_turns
        .lock()
        .unwrap()
        .insert("samehead-a".into(), 123);
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Running
    );
    state.active_turns.lock().unwrap().clear();
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Running
    );
    drop(lease);
    wait_for_released_lease(|| {
        session_activity(&state, &store, "samehead-a") == SessionActivity::Idle
    });
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Idle
    );
    let work = SessionWorkLease::acquire(&history, "samehead-a").expect("parked work lease");
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Running
    );
    drop(work);
    wait_for_released_lease(|| {
        session_activity(&state, &store, "samehead-a") == SessionActivity::Idle
    });
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Idle
    );
    std::fs::remove_file(&lock).expect("remove free lock");
    std::fs::create_dir(&lock).expect("unprobeable lock");
    assert_eq!(
        session_activity(&state, &store, "samehead-a"),
        SessionActivity::Unknown
    );
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).expect("remove test root");
}

#[cfg(unix)]
#[tokio::test]
async fn session_activity_confirm_and_list_agree_for_held_lease_without_owner() {
    use aios_kernel::flock::TurnLease;

    let state = lifecycle_test_state();
    let store = SessionStore::new(&state.history_file);
    let id = "terminal-without-owner";
    store
        .write_session_title_with_origin(id, id, SessionTitleOrigin::User)
        .expect("persist terminal session");
    let history = store.session_history_file(id);
    let lock = history.with_extension("turn.lock");
    let mut lease = Some(TurnLease::acquire(&history, id).expect("terminal lease"));

    for (scenario, expected_remote, expected_activity) in [
        (
            "held with owner",
            serde_json::json!(std::process::id().to_string()),
            "running",
        ),
        ("held without owner", serde_json::json!(true), "running"),
        ("released with stale owner", serde_json::Value::Null, "idle"),
    ] {
        match scenario {
            "held without owner" => std::fs::write(&lock, "").expect("clear held owner"),
            "released with stale owner" => {
                drop(lease.take());
                // The stale owner must be the only thing left in the lock
                // file, so the scenario exercises that path and not the
                // fork-to-exec window of an inherited description.
                wait_for_released_confirm(&state, id).await;
                std::fs::write(&lock, std::process::id().to_string()).expect("write stale owner");
            }
            _ => {}
        }
        let list = list_sessions(
            State(state.clone()),
            HeaderMap::new(),
            Query(SessionsQuery {
                archived: None,
                group: None,
                limit: None,
                offset: None,
                query: None,
                marked: false,
                newest: false,
                include: None,
            }),
        )
        .await
        .into_response();
        assert_eq!(list.status(), StatusCode::OK, "{scenario}");
        let items = session_groups_response_json(list).await;
        let item = items
            .as_array()
            .expect("list array")
            .iter()
            .find(|item| item["id"] == id)
            .expect("listed terminal session");
        assert_eq!(item["activity"], expected_activity, "{scenario}");

        let confirm = get_confirm(State(state.clone()), HeaderMap::new(), Path(id.to_string()))
            .await
            .into_response();
        assert_eq!(confirm.status(), StatusCode::OK, "{scenario}");
        let view = session_groups_response_json(confirm).await;
        assert_eq!(view["running"], false, "no local child: {scenario}");
        assert_eq!(view["turn"], 0, "{scenario}");
        assert_eq!(view["remote"], expected_remote, "{scenario}");
        assert_eq!(
            view["running"] == true || !view["remote"].is_null(),
            item["activity"] == "running",
            "confirm and list must publish the same lease verdict: {scenario}"
        );
    }
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).expect("remove test root");
}

#[test]
fn session_waiting_publishes_only_an_unanswered_question() {
    use super::sessions::session_waiting;

    let state = lifecycle_test_state();
    assert_eq!(session_waiting(&state, "parked"), None);

    let slot = Arc::new(std::sync::Mutex::new(super::ConfirmSlot {
        pending: Some(super::PendingConfirm {
            id: 3,
            prompt: "Run the deploy script?\nThis second line is not the summary.".to_string(),
            kind: super::ConfirmKind::Confirm,
            token: 21,
        }),
        answers: None,
    }));
    state
        .confirms
        .lock()
        .expect("confirms")
        .insert("parked".to_string(), Arc::clone(&slot));
    assert_eq!(
        session_waiting(&state, "parked"),
        Some((
            super::SessionWaiting::Confirm,
            "Run the deploy script?".to_string()
        ))
    );
    // A slot for one session must never flag another session's row.
    assert_eq!(session_waiting(&state, "elsewhere"), None);

    slot.lock().expect("slot").pending = Some(super::PendingConfirm {
        id: 4,
        prompt: format!("paste the token: {}", "x".repeat(400)),
        kind: super::ConfirmKind::Input,
        token: 22,
    });
    let (kind, prompt) = session_waiting(&state, "parked").expect("input question");
    assert_eq!(kind, super::SessionWaiting::Input);
    assert_eq!(prompt.chars().count(), 160);

    // Answering or dismissing the question drops the hint.
    slot.lock().expect("slot").pending = None;
    assert_eq!(session_waiting(&state, "parked"), None);
}

#[tokio::test]
async fn session_activity_endpoint_bounds_validates_and_avoids_history_reads() {
    let state = lifecycle_test_state();
    let store = SessionStore::new(state.history_file.as_path());
    store.ensure_root_dir().expect("session root");
    let history = store.session_history_file("activity");
    std::fs::write(&history, b"deliberately not a SQLite database").expect("invalid history");
    state
        .active_turns
        .lock()
        .unwrap()
        .insert("samehead-a".into(), 123);
    let mut authed = state.clone();
    authed.token = "activity-test".into();
    let app = Router::new()
        .route(
            "/session-activity",
            post(list_session_activity)
                .layer(DefaultBodyLimit::max(MAX_SESSION_ACTIVITY_REQUEST_BYTES)),
        )
        .route("/sessions/{id}/confirm", get(get_confirm))
        .with_state(authed);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listen");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
    let client = reqwest::Client::new();

    let denied = client
        .post(format!("{base}/session-activity"))
        .json(&serde_json::json!({"ids": ["activity"]}))
        .send()
        .await
        .expect("unauthenticated request");
    assert_eq!(denied.status(), reqwest::StatusCode::UNAUTHORIZED);
    let valid = client
        .post(format!("{base}/session-activity"))
        .bearer_auth("activity-test")
        .json(&serde_json::json!({"ids": ["samehead-a", "samehead-b", "activity"]}))
        .send()
        .await
        .expect("valid activity request");
    assert_eq!(valid.status(), reqwest::StatusCode::OK);
    assert_eq!(valid.headers()["cache-control"], "no-store");
    assert_eq!(
        valid
            .json::<serde_json::Value>()
            .await
            .expect("activity json"),
        serde_json::json!([
            {"id": "samehead-a", "activity": "running"},
            {"id": "samehead-b", "activity": "idle"},
            {"id": "activity", "activity": "idle"},
        ])
    );
    for ids in [
        vec!["".to_string()],
        vec!["../activity".to_string()],
        vec!["a".repeat(129)],
        vec!["activity".to_string(); MAX_SESSION_ACTIVITY_IDS + 1],
    ] {
        let bad = client
            .post(format!("{base}/session-activity"))
            .bearer_auth("activity-test")
            .json(&serde_json::json!({"ids": ids}))
            .send()
            .await
            .expect("invalid activity request");
        assert_eq!(bad.status(), reqwest::StatusCode::BAD_REQUEST);
    }
    let empty = client
        .post(format!("{base}/session-activity"))
        .bearer_auth("activity-test")
        .json(&serde_json::json!({"ids": []}))
        .send()
        .await
        .expect("empty batch");
    assert_eq!(
        empty.json::<serde_json::Value>().await.expect("empty json"),
        serde_json::json!([])
    );
    let oversized = client
        .post(format!("{base}/session-activity"))
        .bearer_auth("activity-test")
        .header("content-type", "application/json")
        .body(" ".repeat(MAX_SESSION_ACTIVITY_REQUEST_BYTES + 1))
        .send()
        .await
        .expect("oversized activity request");
    assert_eq!(oversized.status(), reqwest::StatusCode::PAYLOAD_TOO_LARGE);
    let confirm = client
        .get(format!("{base}/sessions/activity/confirm"))
        .bearer_auth("activity-test")
        .send()
        .await
        .expect("session named activity still routes");
    assert_eq!(confirm.status(), reqwest::StatusCode::OK);
    assert!(
        !store.session_history_file("samehead-b").exists(),
        "status sampling must not materialize sessions"
    );
    server.abort();
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).expect("remove test root");
}

#[cfg(unix)]
#[test]
fn session_activity_daemon_and_driver_resolve_the_same_persona_lock_root() {
    use crate::ai::persona::{history_file_for_persona, session_client_history_file};
    use aios_kernel::flock::TurnLease;
    let mut state = lifecycle_test_state();
    let base = state.history_file.clone();
    let driver_history = history_file_for_persona(&base, "persona-a");
    let driver_store = SessionStore::new(&driver_history);
    let history = driver_store.session_history_file("persona-session");
    let lease = TurnLease::acquire(&history, "persona-session").expect("driver persona lease");
    state.history_file =
        resolve_serve_history_file(&base, "persona-a").expect("serve history root");
    let daemon_store = SessionStore::new(&state.history_file);
    assert_eq!(
        super::sessions::session_activity(&state, &daemon_store, "persona-session"),
        SessionActivity::Running,
        "the daemon must probe the lock the driver acquired in the persona root"
    );
    assert_eq!(
        daemon_store.session_history_file("persona-session"),
        history
    );
    let mut cmd = std::process::Command::new("a");
    apply_session_history_env(&mut cmd, &state.history_file);
    let forwarded = cmd
        .get_envs()
        .find_map(|(key, value)| {
            (key == crate::ai::persona::SERVE_SESSION_HISTORY_ENV)
                .then(|| value.map(PathBuf::from))
                .flatten()
        })
        .expect("forwarded history root");
    let child_history = session_client_history_file(
        &base.with_file_name("changed-history.sqlite"),
        "persona-b",
        Some(&forwarded),
    );
    assert_eq!(
        SessionStore::new(&child_history).session_history_file("persona-session"),
        history,
        "a serve child must retain its daemon's resolved root after configuration changes"
    );
    drop(lease);
    std::fs::remove_dir_all(base.parent().unwrap()).expect("remove test root");
}

#[test]
fn session_activity_relative_history_root_stays_fixed_across_child_cwds() {
    use crate::ai::persona::{
        DEFAULT_PERSONA_ID, history_file_for_persona, session_client_history_file,
    };

    let daemon_cwd = std::env::current_dir().expect("daemon cwd");
    let child_cwd = daemon_cwd.join("different-session-cwd");
    let relative = std::path::Path::new("data/history.sqlite");
    for persona in [DEFAULT_PERSONA_ID, "persona-a"] {
        let resolved = resolve_serve_history_file(relative, persona).expect("relative serve root");
        assert!(
            resolved.is_absolute(),
            "serve must anchor the relative root before forwarding it: {resolved:?}"
        );
        assert_eq!(
            resolved,
            history_file_for_persona(&daemon_cwd.join(relative), persona)
        );
        let mut cmd = std::process::Command::new("a");
        cmd.current_dir(&child_cwd);
        apply_session_history_env(&mut cmd, &resolved);
        assert_eq!(cmd.get_current_dir(), Some(child_cwd.as_path()));
        let forwarded = cmd
            .get_envs()
            .find_map(|(key, value)| {
                (key == crate::ai::persona::SERVE_SESSION_HISTORY_ENV)
                    .then(|| value.map(PathBuf::from))
                    .flatten()
            })
            .expect("forwarded history root");
        let child_history = session_client_history_file(relative, persona, Some(&forwarded));
        let parent_lock = SessionStore::new(&resolved)
            .session_history_file("relative-session")
            .with_extension("turn.lock");
        let child_lock = child_cwd
            .join(SessionStore::new(&child_history).session_history_file("relative-session"))
            .with_extension("turn.lock");
        assert_eq!(
            parent_lock, child_lock,
            "a different session cwd must not redirect the turn lease"
        );
        let absolute = daemon_cwd.join("absolute/history.sqlite");
        assert_eq!(
            resolve_serve_history_file(&absolute, persona).expect("absolute serve root"),
            history_file_for_persona(&absolute, persona)
        );
        assert!(session_client_history_file(relative, persona, None).is_relative());
    }
}

#[cfg(unix)]
#[test]
fn session_activity_reaping_and_draining_releases_registration_before_cleanup() {
    let state = lifecycle_test_state();
    let store = SessionStore::new(&state.history_file);
    let mut child = std::process::Command::new("sh")
        .args(["-c", "exit 0"])
        .spawn()
        .expect("synthetic child");
    let mut active = Some(ActiveTurnGuard::register(
        &state.active_turns,
        "drained",
        child.id(),
        None,
    ));
    let (status, ()) = reap_and_drain_turn_child(&mut child, &mut active, || {
        assert_eq!(
            super::sessions::session_activity(&state, &store, "drained"),
            SessionActivity::Running,
            "registration must survive until output draining completes"
        );
    });
    assert!(status.expect("reap child").success());
    assert_eq!(
        super::sessions::session_activity(&state, &store, "drained"),
        SessionActivity::Idle,
        "silent cleanup must not keep a reaped and drained child registered"
    );
    assert!(active.is_none());
}

#[cfg(unix)]
#[tokio::test]
async fn session_activity_list_reports_first_paint_for_the_returned_page() {
    let state = lifecycle_test_state();
    let store = SessionStore::new(state.history_file.as_path());
    for id in ["local", "remote", "unknown", "idle"] {
        store
            .write_session_title_with_origin(id, id, SessionTitleOrigin::User)
            .expect("persist session");
    }
    state
        .active_turns
        .lock()
        .unwrap()
        .insert("local".into(), 123);
    let remote =
        aios_kernel::flock::TurnLease::acquire(&store.session_history_file("remote"), "remote")
            .expect("remote lease");
    let unknown_history = store.session_history_file("unknown");
    let unknown =
        aios_kernel::flock::TurnLease::acquire(&unknown_history, "unknown").expect("unknown lease");
    std::fs::write(unknown_history.with_extension("turn.lock"), "").expect("clear owner");
    let response = list_sessions(
        State(state.clone()),
        HeaderMap::new(),
        Query(SessionsQuery {
            archived: None,
            group: None,
            limit: None,
            offset: None,
            query: None,
            marked: false,
            newest: false,
            include: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(response.headers()["x-sessions-total"], "4");
    assert_eq!(response.headers()["x-sessions-page-size"], "4");
    let body = axum::body::to_bytes(response.into_body(), 16384)
        .await
        .expect("list body");
    let items: serde_json::Value = serde_json::from_slice(&body).expect("list json");
    for (id, expected) in [
        ("local", "running"),
        ("remote", "running"),
        ("unknown", "running"),
        ("idle", "idle"),
    ] {
        let item = items
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["id"] == id)
            .expect("listed id");
        assert_eq!(item["activity"], expected);
    }
    drop(remote);
    drop(unknown);
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).expect("remove test root");
}

/// The `/confirm` route pair: the pending question is readable, an answer
/// reaches the turn child's stdin exactly once, and answering the same
/// question again is refused instead of writing a second line.
#[cfg(unix)]
#[tokio::test]
async fn confirm_answer_reaches_the_child_stdin_once() {
    use axum::{
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    // Echo one stdin line so the test can inspect the answer written by
    // the daemon.
    let mut child = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg("read line; echo \"$line\"")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn stand-in child");
    let echo = child.stdout.take().map(|mut out| {
        std::thread::spawn(move || {
            use std::io::Read;
            let mut text = String::new();
            let _ = out.read_to_string(&mut text);
            text
        })
    });
    let state = lifecycle_test_state();
    state.confirms.lock().expect("confirms").insert(
        "sid".to_string(),
        Arc::new(std::sync::Mutex::new(super::ConfirmSlot {
            pending: Some(super::PendingConfirm {
                id: 7,
                prompt: "proceed?".to_string(),
                kind: super::ConfirmKind::Confirm,
                token: 11,
            }),
            answers: child.stdin.take(),
        })),
    );

    let read = super::get_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    assert_eq!(read.status(), StatusCode::OK);
    let body = axum::body::to_bytes(read.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["pending"]["id"], 7);
    assert_eq!(view["pending"]["prompt"], "proceed?");
    assert_eq!(view["pending"]["token"], 11);

    let answer = |allow| super::ConfirmAnswerReq {
        id: 7,
        token: 11,
        allow,
        text: None,
    };
    let ok = super::post_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
        axum::Json(answer(true)),
    )
    .await
    .into_response();
    assert_eq!(ok.status(), StatusCode::OK);
    assert_eq!(
        echo.and_then(|handle| handle.join().ok()).as_deref(),
        Some("{\"id\":7,\"answer\":\"yes\"}\n")
    );
    // The question is gone, so a second tap (or a second device) is
    // refused rather than writing another line.
    let again = super::post_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
        axum::Json(answer(false)),
    )
    .await
    .into_response();
    assert_eq!(again.status(), StatusCode::CONFLICT);
    // A later turn numbers its questions from 1 again, so the same id with
    // a fresh token is a different question: an answer carrying the stale
    // token must be refused instead of deciding text nobody read.
    state.confirms.lock().expect("confirms").insert(
        "sid".to_string(),
        Arc::new(std::sync::Mutex::new(super::ConfirmSlot {
            pending: Some(super::PendingConfirm {
                id: 7,
                prompt: "a different question".to_string(),
                kind: super::ConfirmKind::Confirm,
                token: 12,
            }),
            answers: None,
        })),
    );
    let stale = super::post_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
        axum::Json(answer(true)),
    )
    .await
    .into_response();
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    let body = axum::body::to_bytes(stale.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["error"], "no such confirmation is pending");
    let _ = child.wait();
}

/// The input-question path of `/confirm`: one non-empty line reaches the
/// child unchanged; blank or multi-line answers leave the question pending.
#[cfg(unix)]
#[tokio::test]
async fn input_answer_reaches_the_child_stdin_once() {
    use axum::{extract::Path, http::HeaderMap, http::StatusCode, response::IntoResponse};
    // Echo one stdin line so the test can inspect the answer written by
    // the daemon.
    let mut child = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg("read line; echo \"$line\"")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn stand-in child");
    let echo = child.stdout.take().map(|mut out| {
        std::thread::spawn(move || {
            use std::io::Read;
            let mut text = String::new();
            let _ = out.read_to_string(&mut text);
            text
        })
    });
    let state = lifecycle_test_state();
    state.confirms.lock().expect("confirms").insert(
        "sid".to_string(),
        Arc::new(std::sync::Mutex::new(super::ConfirmSlot {
            pending: Some(super::PendingConfirm {
                id: 9,
                prompt: "paste the code:".to_string(),
                kind: super::ConfirmKind::Input,
                token: 13,
            }),
            answers: child.stdin.take(),
        })),
    );

    let read = super::get_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    assert_eq!(read.status(), StatusCode::OK);
    let body = axum::body::to_bytes(read.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["pending"]["id"], 9);
    assert_eq!(view["pending"]["input"], true);

    // The client's text reaches the child as one line.
    let ok = super::post_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
        axum::Json(super::ConfirmAnswerReq {
            id: 9,
            token: 13,
            allow: true,
            text: Some("abc123".to_string()),
        }),
    )
    .await
    .into_response();
    assert_eq!(ok.status(), StatusCode::OK);

    // An empty text is refused and writes nothing (the question stays).
    // Replacing the slot is a fresh question for the second answer; the
    // child already echoed the first line and exited, so the echo thread
    // below can join.
    state.confirms.lock().expect("confirms").insert(
        "sid".to_string(),
        Arc::new(std::sync::Mutex::new(super::ConfirmSlot {
            pending: Some(super::PendingConfirm {
                id: 9,
                prompt: "paste the code:".to_string(),
                kind: super::ConfirmKind::Input,
                token: 13,
            }),
            answers: None,
        })),
    );
    let empty = super::post_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
        axum::Json(super::ConfirmAnswerReq {
            id: 9,
            token: 13,
            allow: true,
            text: Some("   ".to_string()),
        }),
    )
    .await
    .into_response();
    assert_eq!(empty.status(), StatusCode::CONFLICT);
    let body = axum::body::to_bytes(empty.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["error"], "empty answer for an input question");
    // The input route still accepts single-line answers only. A rejected
    // paste leaves the current question pending.
    state.confirms.lock().expect("confirms").insert(
        "sid".to_string(),
        Arc::new(std::sync::Mutex::new(super::ConfirmSlot {
            pending: Some(super::PendingConfirm {
                id: 9,
                prompt: "paste the code:".to_string(),
                kind: super::ConfirmKind::Input,
                token: 14,
            }),
            answers: None,
        })),
    );
    let multi = super::post_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
        axum::Json(super::ConfirmAnswerReq {
            id: 9,
            token: 14,
            allow: true,
            text: Some("line one\nline two".to_string()),
        }),
    )
    .await
    .into_response();
    assert_eq!(multi.status(), StatusCode::CONFLICT);
    let body = axum::body::to_bytes(multi.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["error"], "answer must be a single line");
    let still = super::get_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    let body = axum::body::to_bytes(still.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["pending"]["id"], 9);
    assert_eq!(view["pending"]["input"], true);
    assert_eq!(
        echo.and_then(|handle| handle.join().ok()).as_deref(),
        Some("{\"id\":9,\"answer\":\"abc123\"}\n")
    );
    let _ = child.wait();
}

#[tokio::test]
async fn fork_missing_source_returns_not_found() {
    use axum::{
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let resp = super::fork_session(
        State(lifecycle_test_state()),
        HeaderMap::new(),
        Path("missing".to_string()),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn fork_invalid_id_is_rejected() {
    use axum::{
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let resp = super::fork_session(
        State(lifecycle_test_state()),
        HeaderMap::new(),
        Path("../evil".to_string()),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn side_note_queues_without_prior_history() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    // No history file exists yet: the note must still queue, since it can
    // arrive before the turn child persists its first message.
    let resp = super::post_side_note(
        State(state.clone()),
        HeaderMap::new(),
        Path("fresh".to_string()),
        Json(super::SideNoteReq {
            text: "  steer left  ".to_string(),
            images: Vec::new(),
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v["queued"], true);
    let store = super::SessionStore::new(state.history_file.as_path());
    let notes = super::super::driver::side_note::drain_side_notes(
        &store.session_history_file("fresh"),
        None,
    );
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0].content, "steer left");
}

#[tokio::test]
async fn side_note_list_reports_pending_queue() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    for text in ["first note", "second note"] {
        let resp = super::post_side_note(
            State(state.clone()),
            HeaderMap::new(),
            Path("fresh".to_string()),
            Json(super::SideNoteReq {
                text: text.to_string(),
                images: Vec::new(),
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::OK);
    }
    let resp = super::get_side_notes(
        State(state.clone()),
        HeaderMap::new(),
        Path("fresh".to_string()),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    let notes = v["notes"].as_array().expect("notes array");
    assert_eq!(notes.len(), 2);
    assert_eq!(notes[0]["from"], "user");
    assert_eq!(notes[0]["content"], "first note");
    assert_eq!(notes[1]["content"], "second note");
    let ids = notes
        .iter()
        .map(|note| uuid::Uuid::parse_str(note["delivery_id"].as_str().unwrap()).unwrap())
        .collect::<Vec<_>>();
    assert_ne!(ids[0], ids[1]);
    // The read endpoint is a queue snapshot, not a consumer: draining is what
    // clears it for the next model request.
    let store = super::SessionStore::new(state.history_file.as_path());
    let drained = super::super::driver::side_note::drain_side_notes(
        &store.session_history_file("fresh"),
        None,
    );
    assert_eq!(drained.len(), 2);
    assert_eq!(drained[0].delivery_id.as_deref(), notes[0]["delivery_id"].as_str());
    let resp = super::get_side_notes(State(state), HeaderMap::new(), Path("fresh".to_string()))
        .await
        .into_response();
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v["notes"].as_array().expect("notes array").len(), 0);
}

#[tokio::test]
async fn side_note_rejects_empty_text_and_bad_id() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let resp = super::post_side_note(
        State(state.clone()),
        HeaderMap::new(),
        Path("fresh".to_string()),
        Json(super::SideNoteReq {
            text: "   ".to_string(),
            images: Vec::new(),
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let resp = super::post_side_note(
        State(state.clone()),
        HeaderMap::new(),
        Path("../evil".to_string()),
        Json(super::SideNoteReq {
            text: "x".to_string(),
            images: Vec::new(),
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn side_note_images_are_isolated_and_accept_images_only() {
    use axum::{
        Json,
        extract::{Path, State},
        http::HeaderMap,
        response::IntoResponse,
    };
    use base64::Engine as _;
    let state = lifecycle_test_state();
    let store = SessionStore::new(state.history_file.as_path());
    let assets = store.session_assets_dir("fresh");
    std::fs::create_dir_all(&assets).unwrap();
    std::fs::write(assets.join("shot.png"), b"running turn image").unwrap();
    for (text, bytes) in [
        ("", b"first".as_slice()),
        ("look [[image:shot.png]]", b"second".as_slice()),
    ] {
        let req = serde_json::from_value(serde_json::json!({
            "text": text,
            "images": [{"filename": "shot.png", "data_base64": base64::engine::general_purpose::STANDARD.encode(bytes)}]
        })).unwrap();
        let resp = super::post_side_note(
            State(state.clone()),
            HeaderMap::new(),
            Path("fresh".to_string()),
            Json(req),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
    }
    let notes =
        crate::ai::driver::side_note::drain_side_notes(&store.session_history_file("fresh"), None);
    assert_eq!(notes.len(), 2);
    let paths: Vec<_> = notes
        .iter()
        .map(|note| {
            let start = note.content.find("[[image:").unwrap() + "[[image:".len();
            let end = note.content[start..].find("]]").unwrap() + start;
            assert_eq!(note.content.matches("[[image:").count(), 1);
            std::path::PathBuf::from(&note.content[start..end])
        })
        .collect();
    assert_ne!(paths[0], paths[1]);
    assert!(
        paths
            .iter()
            .all(|path| path.starts_with(assets.join("attachments")))
    );
    assert_eq!(std::fs::read(&paths[0]).unwrap(), b"first");
    assert_eq!(std::fs::read(&paths[1]).unwrap(), b"second");
    assert_eq!(
        std::fs::read(assets.join("shot.png")).unwrap(),
        b"running turn image"
    );
}

fn side_note_image_paths(content: &str) -> Vec<std::path::PathBuf> {
    content
        .split("[[image:")
        .skip(1)
        .map(|marker| {
            let (path, _) = marker.split_once("]]").expect("closed image marker");
            std::path::PathBuf::from(path)
        })
        .collect()
}

#[tokio::test]
async fn side_note_images_with_equal_names_keep_each_upload_in_order() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    for text in [
        "look [[image:shot.png]] then [[image:shot.png]]",
        "look [[image:shot.png]]",
        "",
    ] {
        let state = lifecycle_test_state();
        let resp = super::post_side_note(
            State(state.clone()),
            HeaderMap::new(),
            Path("fresh".to_string()),
            Json(super::SideNoteReq {
                text: text.to_string(),
                images: vec![upload("shot.png", b"first"), upload("shot.png", b"second")],
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let store = SessionStore::new(state.history_file.as_path());
        let notes = crate::ai::driver::side_note::drain_side_notes(
            &store.session_history_file("fresh"),
            None,
        );
        assert_eq!(notes.len(), 1);
        let paths = side_note_image_paths(&notes[0].content);
        assert_eq!(paths.len(), 2, "each upload must bind exactly one marker");
        assert_ne!(paths[0], paths[1]);
        assert_eq!(paths[0].parent(), paths[1].parent());
        assert!(paths.iter().all(|path| {
            path.starts_with(store.session_assets_dir("fresh").join("attachments"))
                && path.extension().and_then(|ext| ext.to_str()) == Some("png")
        }));
        assert_eq!(std::fs::read(&paths[0]).unwrap(), b"first");
        assert_eq!(std::fs::read(&paths[1]).unwrap(), b"second");
        assert!(!notes[0].content.contains("[[image:shot.png]]"));
    }
}

#[tokio::test]
async fn side_note_images_bind_trimmed_names_to_written_paths() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    for text in ["look [[image: shot.PNG \t]]", "look [[image:shot.PNG]]", ""] {
        let state = lifecycle_test_state();
        let resp = super::post_side_note(
            State(state.clone()),
            HeaderMap::new(),
            Path("fresh".to_string()),
            Json(super::SideNoteReq {
                text: text.to_string(),
                images: vec![upload(" shot.PNG \t", b"pixels")],
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let store = SessionStore::new(state.history_file.as_path());
        let notes = crate::ai::driver::side_note::drain_side_notes(
            &store.session_history_file("fresh"),
            None,
        );
        assert_eq!(notes.len(), 1);
        let paths = side_note_image_paths(&notes[0].content);
        assert_eq!(paths.len(), 1, "a supplied marker must not be left unbound");
        assert!(paths[0].starts_with(store.session_assets_dir("fresh").join("attachments")));
        assert_eq!(
            paths[0].extension().and_then(|ext| ext.to_str()),
            Some("PNG")
        );
        assert_eq!(std::fs::read(&paths[0]).unwrap(), b"pixels");
    }
}

#[tokio::test]
async fn side_note_invalid_images_validate_the_whole_batch_before_staging() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    for images in [
        vec![upload("good.png", b"good"), upload("../bad.png", b"bad")],
        vec![
            upload("good.png", b"good"),
            ServeImageUpload {
                filename: "bad.png".to_string(),
                data_base64: "!!!".to_string(),
            },
        ],
        (0..MAX_TURN_IMAGES + 1)
            .map(|_| upload("shot.png", b"pixels"))
            .collect(),
    ] {
        let state = lifecycle_test_state();
        let resp = super::post_side_note(
            State(state.clone()),
            HeaderMap::new(),
            Path("fresh".to_string()),
            Json(super::SideNoteReq {
                text: "keep draft".to_string(),
                images,
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let store = SessionStore::new(state.history_file.as_path());
        assert!(!store.session_assets_dir("fresh").exists());
        assert!(
            crate::ai::driver::side_note::drain_side_notes(
                &store.session_history_file("fresh"),
                None,
            )
            .is_empty()
        );
    }
}

#[tokio::test]
async fn side_note_invalid_images_do_not_queue_or_replace_existing_files() {
    use axum::{
        Json,
        extract::{Path, State},
        http::HeaderMap,
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let req = serde_json::from_value(serde_json::json!({
        "text": "keep draft",
        "images": [{"filename": "../shot.png", "data_base64": "c2hvdA=="}]
    }))
    .unwrap();
    let resp = super::post_side_note(
        State(state.clone()),
        HeaderMap::new(),
        Path("fresh".to_string()),
        Json(req),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
    let store = SessionStore::new(state.history_file.as_path());
    assert!(!store.session_assets_dir("fresh").exists());
    assert!(
        crate::ai::driver::side_note::drain_side_notes(&store.session_history_file("fresh"), None)
            .is_empty()
    );
}

#[tokio::test]
async fn delete_unknown_session_still_succeeds() {
    use axum::{
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let resp = super::delete_session(
        State(lifecycle_test_state()),
        HeaderMap::new(),
        Path("missing".to_string()),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn serve_proxy_pwd_responds_while_the_session_lock_is_held() {
    use axum::{
        Json,
        body::to_bytes,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
    };

    let state = lifecycle_test_state();
    let id = "cwd-read-during-turn";
    let lock = super::session_lock(&state, id).await;
    let _guard = lock.lock().await;
    let response = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        super::post_session_cd(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.to_owned()),
            Json(super::CdCommandRequest {
                command: "/pwd".into(),
            }),
        ),
    )
    .await
    .expect("read-only cwd command should finish while a turn owns the lock");
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        result["cwd"],
        super::session_cwd(&state, id).display().to_string()
    );
}

#[tokio::test]
async fn serve_proxy_steer_status_and_replay_follow_the_canonical_commit() {
    use crate::ai::history::{
        ProxyDeliveryAttempt, ProxyReplyMetadata, append_proxy_input, append_proxy_reply,
        begin_proxy_delivery_attempt, commit_proxy_steer, proxy_side_note_delivery_message,
    };
    use axum::{body::to_bytes, extract::{Path, State}, http::HeaderMap, response::IntoResponse};
    use serde_json::{Value, json};

    let state = lifecycle_test_state();
    let id = "proxy-steer-status";
    let store = super::SessionStore::new(&state.history_file);
    let path = store.session_history_file(id);
    let mut replay = super::history::ServeTurnMetadata::new(store.clone(), id.into());
    let queue = || async {
        let response = super::get_side_notes(State(state.clone()), HeaderMap::new(), Path(id.into()))
            .await.into_response();
        serde_json::from_slice::<Value>(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap()
    };
    let input_id = append_proxy_input(&path, "Start".into(), &[]).unwrap();
    for text in ["Identical", "Identical"] {
        super::push_web_side_note(&path, text).unwrap();
    }
    let initial = queue().await;
    let delivery_id = initial["notes"][0]["delivery_id"].as_str().unwrap().to_owned();
    let attempt = ProxyDeliveryAttempt {
        backend: "codex".into(),
        thread_id: "fixture-thread".into(),
        turn_id: Some("fixture-turn".into()),
        delivery_id,
        submission_id: None,
    };
    begin_proxy_delivery_attempt(&path, &attempt).unwrap();
    let pending = queue().await;
    assert_eq!(pending["notes"][0]["delivery_unconfirmed"], true);
    assert!(pending["notes"][1]["delivery_unconfirmed"].is_null());

    let activity = ["[codex] command: fixture".to_owned()];
    let note_id = commit_proxy_steer(
        &path, &attempt, Some(("🧭".into(), ProxyReplyMetadata {
            activity: &activity,
            activity_offsets: Some(&[2]),
            input_message_id: Some(input_id),
        })),
        &proxy_side_note_delivery_message("Identical".into(), "user", &attempt.delivery_id),
    ).unwrap();
    let pending = queue().await;
    assert_eq!(pending["notes"].as_array().unwrap().len(), 1);
    assert_eq!(pending["notes"][0]["delivery_id"], initial["notes"][1]["delivery_id"]);
    let committed = replay.proxy_transcript_events(Some(note_id));
    assert_eq!(committed.iter().map(|event| event.kind.as_str()).collect::<Vec<_>>(),
        ["replace", "proxy_side_note"]);
    let first = serde_json::from_str::<Value>(&committed[0].data).unwrap();
    assert_eq!(first["proxy_activity_offsets"], json!([2]));
    assert_eq!(first["proxy_input_message_id"], input_id);

    append_proxy_reply(&path, None, "After steer".into(), ProxyReplyMetadata {
        input_message_id: Some(note_id), ..Default::default()
    }).unwrap();
    let tail = replay.proxy_transcript_events(None);
    assert_eq!(tail.len(), 1);
    let after = serde_json::from_str::<Value>(&tail[0].data).unwrap();
    assert_eq!(after["proxy_input_message_id"], note_id);
    assert_eq!(after["text"], "After steer");
    assert!(replay.proxy_transcript_events(None).is_empty());
}

#[test]
fn history_proxy_command_only_recovery_sends_the_empty_original_replace() {
    use crate::ai::history::{
        ProxyDeliveryAttempt, ProxyReplyMetadata, append_proxy_input, append_proxy_reply,
        begin_proxy_delivery_attempt, commit_proxy_steer, proxy_side_note_delivery_message,
    };
    use serde_json::{Value, json};

    let state = lifecycle_test_state();
    let id = "proxy-command-only";
    let store = super::SessionStore::new(&state.history_file);
    let path = store.session_history_file(id);
    let mut replay = super::history::ServeTurnMetadata::new(store, id.into());
    let input_id = append_proxy_input(&path, "Start".into(), &[]).unwrap();
    let attempt = ProxyDeliveryAttempt {
        backend: "codex".into(),
        thread_id: "thread".into(),
        turn_id: Some("turn".into()),
        delivery_id: "command-only".into(),
        submission_id: None,
    };
    begin_proxy_delivery_attempt(&path, &attempt).unwrap();
    let note = proxy_side_note_delivery_message("Note".into(), "user", &attempt.delivery_id);
    let note_id = commit_proxy_steer(
        &path,
        &attempt,
        Some((
            String::new(),
            ProxyReplyMetadata {
                input_message_id: Some(input_id),
                ..Default::default()
            },
        )),
        &note,
    )
    .unwrap();
    let activity = ["[codex] command: printf after".to_owned()];
    append_proxy_reply(
        &path,
        None,
        String::new(),
        ProxyReplyMetadata {
            activity: &activity,
            activity_offsets: Some(&[0]),
            input_message_id: Some(note_id),
        },
    )
    .unwrap();

    let committed = replay.proxy_transcript_events(Some(note_id));
    assert_eq!(
        committed
            .iter()
            .map(|event| event.kind.as_str())
            .collect::<Vec<_>>(),
        ["replace", "proxy_side_note"]
    );
    let payload = |event: &super::ServeSse| serde_json::from_str::<Value>(&event.data).unwrap();
    let original = payload(&committed[0]);
    assert_eq!(original["proxy_input_message_id"], input_id);
    assert_eq!(original["text"], "");
    assert!(original["proxy_activity"].is_null());
    assert_eq!(payload(&committed[1])["message_id"], note_id);

    let tail = replay.proxy_transcript_events(None);
    assert_eq!(tail.len(), 1);
    assert_eq!(tail[0].kind, "replace");
    let following = payload(&tail[0]);
    assert_eq!(following["proxy_input_message_id"], note_id);
    assert_eq!(following["text"], "");
    assert_eq!(following["proxy_activity"], json!(activity));
    assert_eq!(following["proxy_activity_offsets"], json!([0]));
    assert!(replay.proxy_transcript_events(None).is_empty());
}

#[test]
fn history_proxy_summary_recovery_replays_the_updated_prefix_and_note_before_the_new_input() {
    use crate::ai::history::{
        ProxyDeliveryAttempt, ProxyReplyMetadata, append_proxy_input, append_proxy_reply,
        begin_proxy_delivery_attempt, proxy_side_note_delivery_message, read_proxy_delivery_reply,
        save_proxy_delivery_reply, settle_proxy_delivery_reply,
    };
    use serde_json::{Value, json};

    let state = lifecycle_test_state();
    let id = "proxy-summary-recovery";
    let store = super::SessionStore::new(&state.history_file);
    let path = store.session_history_file(id);
    let input_id = append_proxy_input(&path, "Start".into(), &[]).unwrap();
    let attempt = ProxyDeliveryAttempt {
        backend: "codex".into(),
        thread_id: "thread".into(),
        turn_id: Some("turn".into()),
        delivery_id: "summary-recovery".into(),
        submission_id: None,
    };
    begin_proxy_delivery_attempt(&path, &attempt).unwrap();
    let original = ProxyReplyMetadata {
        input_message_id: Some(input_id),
        ..Default::default()
    };
    save_proxy_delivery_reply(&path, &attempt, "Preview", original, json!({})).unwrap();
    let saved = read_proxy_delivery_reply(&path).unwrap().unwrap();
    let mut replay = super::history::ServeTurnMetadata::new(store, id.into());
    assert!(replay.proxy_transcript_events(None).is_empty());

    let note = proxy_side_note_delivery_message("Note".into(), "user", &attempt.delivery_id);
    let activity = ["[codex] command: printf after".to_owned()];
    let note_id = settle_proxy_delivery_reply(
        &path,
        &attempt,
        saved.prefix_message_id,
        "Preview\n\nBefore admission",
        original,
        Some(&note),
        Some((
            "After steer 🚀",
            ProxyReplyMetadata {
                activity: &activity,
                activity_offsets: Some(&[14]),
                input_message_id: None,
            },
        )),
    )
    .unwrap()
    .unwrap();
    let current_id = append_proxy_input(&path, "Continue".into(), &[]).unwrap();
    append_proxy_reply(
        &path,
        None,
        "Current reply".into(),
        ProxyReplyMetadata {
            input_message_id: Some(current_id),
            ..Default::default()
        },
    )
    .unwrap();

    let recovered = replay.proxy_transcript_events(Some(note_id));
    assert_eq!(
        recovered
            .iter()
            .map(|event| event.kind.as_str())
            .collect::<Vec<_>>(),
        ["replace", "proxy_side_note", "replace"]
    );
    let payload = |event: &super::ServeSse| serde_json::from_str::<Value>(&event.data).unwrap();
    let first = payload(&recovered[0]);
    assert_eq!(first["message_id"], saved.prefix_message_id);
    assert_eq!(first["proxy_input_message_id"], input_id);
    assert_eq!(first["text"], "Preview\n\nBefore admission");
    assert_eq!(first["proxy_before_input"], true);
    assert_eq!(payload(&recovered[1])["message_id"], note_id);
    assert_eq!(payload(&recovered[1])["proxy_before_input"], true);
    let following = payload(&recovered[2]);
    assert_eq!(following["proxy_input_message_id"], note_id);
    assert_eq!(following["text"], "After steer 🚀");
    assert_eq!(following["proxy_activity_offsets"], json!([14]));
    assert_eq!(following["proxy_before_input"], true);
    let live = replay.proxy_transcript_events(None);
    assert_eq!(live.len(), 1);
    assert_eq!(payload(&live[0])["proxy_input_message_id"], current_id);
    assert!(payload(&live[0])["proxy_before_input"].is_null());
    assert!(replay.proxy_transcript_events(None).is_empty());
}

#[test]
fn serve_proxy_replay_marks_notes_recovered_before_the_current_prompt() {
    use crate::ai::history::{append_history_messages, append_proxy_input, proxy_side_note_message};

    let state = lifecycle_test_state();
    let id = "proxy-recovered-note";
    let store = super::SessionStore::new(&state.history_file);
    let path = store.session_history_file(id);
    append_proxy_input(&path, "Earlier prompt".into(), &[]).unwrap();
    let mut replay = super::history::ServeTurnMetadata::new(store, id.into());
    append_history_messages(&path, &[proxy_side_note_message("Recovered note".into(), "user")]).unwrap();
    let recovered = replay.proxy_transcript_events(None);
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].kind, "proxy_side_note");
    let payload: serde_json::Value = serde_json::from_str(&recovered[0].data).unwrap();
    assert_eq!(payload["proxy_before_input"], true);
    assert!(payload["user_message"].is_null());

    let input_id = append_proxy_input(&path, "Current prompt".into(), &[]).unwrap();
    append_history_messages(&path, &[proxy_side_note_message("Current note".into(), "user")]).unwrap();
    let current = replay.proxy_transcript_events(None);
    assert_eq!(current.len(), 1);
    assert_eq!(current[0].kind, "proxy_side_note");
    let payload: serde_json::Value = serde_json::from_str(&current[0].data).unwrap();
    assert!(payload["proxy_before_input"].is_null());
    assert_eq!(payload["user_message"]["message_id"], input_id);
}

#[tokio::test]
async fn serve_proxy_transcript_replays_with_and_without_fifo_and_stays_out_of_native_context() {
    use crate::ai::history::{
        ProxyReplyMetadata, append_proxy_input, append_proxy_reply, build_context_history,
        proxy_side_note_message,
    };
    use axum::{
        body::to_bytes,
        extract::{Path, Query, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };

    let state = lifecycle_test_state();
    let id = "proxy-transcript";
    seed_rewind_session(&state, id, &["user", "assistant"]);
    let store = super::SessionStore::new(&state.history_file);
    let session_file = store.session_history_file(id);
    let mut metadata = super::history::ServeTurnMetadata::new(store.clone(), id.into());
    let mut live_metadata = metadata.clone();
    assert!(metadata.proxy_transcript_events(None).is_empty());
    assert!(metadata.proxy_done_event().is_none());
    let prompt = "  raw @skills:review\nfollow-up  ";
    let reply = "🧭 First paragraph.\n\nSecond paragraph.";
    let note = "Follow-up @skills:raw\n检查第二段";
    let note_reply = "Side-note reply.";
    let activity = [
        "[traecli] command: sample".to_owned(),
        "[traecli] Failed — tool sample".to_owned(),
    ];
    let note_activity = ["[traecli] tool follow_up".to_owned()];
    let offsets = [0, 19];
    let note_offsets = [10];
    let input_id = append_proxy_input(&session_file, prompt.into(), &[]).unwrap();
    append_proxy_reply(
        &session_file,
        None,
        reply.into(),
        ProxyReplyMetadata {
            activity: &activity,
            activity_offsets: Some(&offsets),
            input_message_id: Some(input_id),
        },
    )
    .unwrap();
    append_proxy_reply(
        &session_file,
        Some(proxy_side_note_message(note.into(), "user")),
        note_reply.into(),
        ProxyReplyMetadata {
            activity: &note_activity,
            activity_offsets: Some(&note_offsets),
            input_message_id: None,
        },
    )
    .unwrap();

    let recovered = metadata.proxy_transcript_events(None);
    assert_eq!(
        recovered
            .iter()
            .map(|event| event.kind.as_str())
            .collect::<Vec<_>>(),
        ["replace", "proxy_side_note", "replace"]
    );
    let payload =
        |event: &ServeSse| serde_json::from_str::<serde_json::Value>(&event.data).unwrap();
    assert_eq!(payload(&recovered[0])["text"], reply);
    assert_eq!(payload(&recovered[0])["proxy_input_message_id"], input_id);
    assert_eq!(
        payload(&recovered[0])["proxy_activity_offsets"],
        serde_json::json!(offsets)
    );
    assert_eq!(
        payload(&recovered[0])["proxy_activity"],
        serde_json::json!(activity)
    );
    assert_eq!(payload(&recovered[1])["content"], note);
    assert_eq!(payload(&recovered[1])["proxy_side_note_from"], "user");
    assert_eq!(payload(&recovered[2])["text"], note_reply);
    assert_eq!(
        payload(&recovered[2])["proxy_activity_offsets"],
        serde_json::json!(note_offsets)
    );
    assert_eq!(
        payload(&recovered[2])["proxy_activity"],
        serde_json::json!(note_activity)
    );
    let note_id = payload(&recovered[1])["message_id"].as_i64().unwrap();
    assert_eq!(payload(&recovered[2])["proxy_input_message_id"], note_id);
    let frames = ServeFrameDecoder::default().push(&test_frame(
        background::ServeLiveKind::ProxySideNote,
        note_id.to_string().as_bytes(),
    ));
    assert_eq!(frames, [ServeLiveEvent::ProxySideNote(note_id)]);
    let (client, mut sse) = mpsc::channel(8);
    let sink = TurnEventSink::new(Arc::new(SessionEventLog::default()), client);
    for frame in frames {
        forward_live_event(
            frame,
            &std::sync::atomic::AtomicBool::new(false),
            &sink,
            &TurnSendTiming::default(),
            std::time::Instant::now(),
            None,
            Some(&mut live_metadata),
        );
    }
    for expected in &recovered[..2] {
        let frame = sse.try_recv().unwrap().unwrap();
        assert_eq!((&frame.kind, &frame.data), (&expected.kind, &expected.data));
    }
    assert!(sse.try_recv().is_err());
    let finished = live_metadata.proxy_transcript_events(None);
    assert_eq!(finished.len(), 1);
    assert_eq!(finished[0].data, recovered[2].data);
    let done = metadata.proxy_done_event().expect("committed final reply");
    assert_eq!(done.kind, "done");
    let completion = payload(&done);

    for (query, start) in [
        (serde_json::json!({}), 2),
        (serde_json::json!({"limit": 4}), 0),
    ] {
        let response = super::read_history(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.into()),
            Query(serde_json::from_value(query).unwrap()),
        )
        .await
        .into_response();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-history-total"], "6");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let transcript: Vec<serde_json::Value> = serde_json::from_slice(&bytes).unwrap();
        assert!(
            transcript[..start]
                .iter()
                .all(|row| row.get("proxy_activity").is_none())
        );
        let transcript = &transcript[start..];
        assert_eq!(transcript[0]["role"], "user");
        assert_eq!(transcript[0]["content"], prompt);
        assert_eq!(
            transcript[0]["message_id"],
            completion["user_message"]["message_id"]
        );
        assert!(transcript[0].get("proxy_activity").is_none());
        assert_eq!(transcript[1]["role"], "assistant");
        assert_eq!(transcript[1]["content"], reply);
        assert_eq!(transcript[1]["proxy_activity"], serde_json::json!(activity));
        assert_eq!(
            transcript[1]["proxy_activity_offsets"],
            serde_json::json!(offsets)
        );
        assert_eq!(transcript[1]["proxy_input_message_id"], input_id);
        assert!(transcript[1]["reasoning_content"].is_null());
        assert_eq!(transcript[2]["content"], note);
        assert_eq!(transcript[2]["proxy_side_note_from"], "user");
        assert_eq!(transcript[2]["message_id"], note_id);
        assert!(transcript[2].get("proxy_activity").is_none());
        assert_eq!(transcript[3]["message_id"], completion["message_id"]);
        assert_eq!(transcript[3]["proxy_input_message_id"], note_id);
        assert_eq!(
            transcript[3]["proxy_activity_offsets"],
            serde_json::json!(note_offsets)
        );
        assert_eq!(
            transcript[3]["proxy_activity"],
            serde_json::json!(note_activity)
        );
    }

    let context = build_context_history(0, &session_file, 0, 8, 0, None, None).unwrap();
    assert_eq!(context.len(), 2);
    assert_eq!(context[0].content, "user says hi");
    assert_eq!(context[1].content, "assistant says hi");
}

#[test]
fn serve_proxy_side_note_started_is_forwarded_without_a_transcript_row() {
    let delivery_id = uuid::Uuid::new_v4().to_string();
    let frames = ServeFrameDecoder::default().push(&test_frame(
        background::ServeLiveKind::ProxySideNoteStarted,
        delivery_id.as_bytes(),
    ));
    assert_eq!(frames, [ServeLiveEvent::ProxySideNoteStarted(delivery_id.clone())]);
    let (client, mut sse) = mpsc::channel(2);
    let sink = TurnEventSink::new(Arc::new(SessionEventLog::default()), client);
    for frame in frames {
        forward_live_event(
            frame,
            &std::sync::atomic::AtomicBool::new(false),
            &sink,
            &TurnSendTiming::default(),
            std::time::Instant::now(),
            None,
            None,
        );
    }
    let event = sse.try_recv().unwrap().unwrap();
    assert_eq!(event.kind, "proxy_side_note_started");
    let payload: serde_json::Value = serde_json::from_str(&event.data).unwrap();
    assert_eq!(payload, serde_json::json!({"delivery_id": delivery_id}));
    assert!(sse.try_recv().is_err());
}

#[test]
fn serve_proxy_activity_frames_preserve_ownership_in_sse_and_replay() {
    let activity = serde_json::json!({
        "text": "[traecli] tool read", "proxy_input_message_id": 17, "proxy_activity_index": 2,
    });
    let prose = "🧭\nNext paragraph";
    let mut bytes = test_frame(
        background::ServeLiveKind::ProxyDelta,
        format!("17\n{prose}").as_bytes(),
    );
    bytes.extend(test_frame(
        background::ServeLiveKind::ProxyActivity,
        activity.to_string().as_bytes(),
    ));
    let frames = ServeFrameDecoder::default().push(&bytes);
    let (client, mut sse) = mpsc::channel(8);
    let log = Arc::new(SessionEventLog::default());
    let sink = TurnEventSink::new(Arc::clone(&log), client);
    for frame in frames {
        forward_live_event(
            frame,
            &std::sync::atomic::AtomicBool::new(false),
            &sink,
            &TurnSendTiming::default(),
            std::time::Instant::now(),
            None,
            None,
        );
    }
    let replay = log.since(0).0;
    for (index, (kind, payload)) in [
        (
            "delta",
            serde_json::json!({"delta": prose, "proxy_input_message_id": 17}),
        ),
        ("command_output", activity),
    ]
    .into_iter()
    .enumerate()
    {
        let event = sse.try_recv().unwrap().unwrap();
        assert_eq!(event.kind, kind);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&event.data).unwrap(),
            payload
        );
        assert_eq!(replay[index].data, event.data);
    }
}

#[test]
fn serve_proxy_large_activity_keeps_the_commit_with_done_in_replay() {
    use crate::ai::history::{ProxyReplyMetadata, append_proxy_input, append_proxy_reply};

    let state = lifecycle_test_state();
    let store = SessionStore::new(&state.history_file);
    for (id, text, activity) in [
        (
            "large-activity",
            String::new(),
            vec!["[traecli] tool read".to_owned(); 70_000],
        ),
        (
            "large-prose",
            "a".repeat(types::MAX_EVENT_BYTES - 8 * 1024),
            vec!["[traecli] tool read".to_owned(); 1_024],
        ),
    ] {
        seed_rewind_session(&state, id, &["user", "assistant"]);
        let path = store.session_history_file(id);
        let mut metadata = super::history::ServeTurnMetadata::new(store.clone(), id.into());
        let input_id = append_proxy_input(&path, "question".into(), &[]).unwrap();
        let offsets = vec![text.len(); activity.len()];
        append_proxy_reply(
            &path,
            None,
            text.clone(),
            ProxyReplyMetadata {
                activity: &activity,
                activity_offsets: Some(&offsets),
                input_message_id: Some(input_id),
            },
        )
        .unwrap();
        let events = metadata.proxy_transcript_events(None);
        assert_eq!(events.len(), 1);
        let event = &events[0];
        let payload: serde_json::Value = serde_json::from_str(&event.data).unwrap();
        assert_eq!(payload["text"], text);
        assert_eq!(payload["proxy_input_message_id"], input_id);
        assert_eq!(payload["proxy_activity_in_history"], true);
        assert!(payload.get("proxy_activity").is_none());
        assert!(payload.get("proxy_activity_offsets").is_none());
        let done = metadata.proxy_done_event().unwrap();
        let log = SessionEventLog::default();
        log.publish(&event.kind, &event.data);
        log.publish(&done.kind, &done.data);
        let (rows, _) = log.since(0);
        assert_eq!(
            rows.iter()
                .map(|row| row.event.as_str())
                .collect::<Vec<_>>(),
            ["replace", "done"]
        );
        let rows = store.read_stored_messages(id, input_id).unwrap();
        assert_eq!(rows[0].proxy_activity, activity);
        assert_eq!(rows[0].proxy_activity_offsets, Some(offsets));
    }
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).unwrap();
}

#[tokio::test]
async fn session_create_and_cd_report_the_working_directory() {
    use axum::{
        Json,
        body::to_bytes,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };

    let state = lifecycle_test_state();
    let root = state
        .history_file
        .parent()
        .expect("test root")
        .to_path_buf();
    let daemon_cwd = std::env::current_dir()
        .expect("daemon cwd")
        .display()
        .to_string();

    let created = super::create_session(
        State(state.clone()),
        HeaderMap::new(),
        axum::body::Bytes::new(),
    )
    .await
    .into_response();
    assert_eq!(created.status(), StatusCode::OK);
    let body = to_bytes(created.into_body(), usize::MAX)
        .await
        .expect("create body");
    let created: serde_json::Value = serde_json::from_slice(&body).expect("create json");
    let id = created["id"].as_str().expect("created id").to_string();
    assert_eq!(created["cwd"], serde_json::json!(daemon_cwd));

    let target = root.join("nested");
    std::fs::create_dir_all(&target).expect("create target dir");
    let target = target.canonicalize().expect("canonical target");
    let request = serde_json::from_value(serde_json::json!({
        "command": format!("/cd {}", target.display()),
    }))
    .expect("cd request");
    let moved = super::post_session_cd(
        State(state.clone()),
        HeaderMap::new(),
        Path(id),
        Json(request),
    )
    .await;
    assert_eq!(moved.status(), StatusCode::OK);
    let body = to_bytes(moved.into_body(), usize::MAX)
        .await
        .expect("cd body");
    let moved: serde_json::Value = serde_json::from_slice(&body).expect("cd json");
    assert_eq!(
        moved["cwd"],
        serde_json::json!(target.display().to_string())
    );

    std::fs::remove_dir_all(root).expect("remove test root");
}

#[tokio::test]
async fn session_mark_endpoint_roundtrips_and_updates_list() {
    use crate::ai::history::MarkMessageUpdate;

    let state = lifecycle_test_state();
    let root = state
        .history_file
        .parent()
        .expect("test root")
        .to_path_buf();
    let store = SessionStore::new(state.history_file.as_path());
    store
        .write_session_title_with_origin("mark-me", "Mark test", SessionTitleOrigin::User)
        .expect("persist session");
    assert!(!store.read_session_marked("mark-me").expect("initial mark"));

    let app = Router::new()
        .route("/sessions", get(list_sessions))
        .route("/sessions/{id}/mark", post(set_session_mark))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listen");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    let client = reqwest::Client::new();

    for (index, marked) in [true, true, false].into_iter().enumerate() {
        if index == 1 {
            store
                .write_session_mark("mark-me", true, MarkMessageUpdate::Set("keep this note"))
                .expect("persist mark message");
        }
        let response = client
            .post(format!("{base}/sessions/mark-me/mark"))
            .json(&serde_json::json!({"marked": marked}))
            .send()
            .await
            .expect("mark request");
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        assert_eq!(
            response
                .json::<serde_json::Value>()
                .await
                .expect("mark json"),
            serde_json::json!({"marked": marked})
        );
        assert_eq!(
            store.read_session_marked("mark-me").expect("stored mark"),
            marked
        );
        let response = client
            .get(format!("{base}/sessions"))
            .send()
            .await
            .expect("list request");
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let sessions = response
            .json::<Vec<serde_json::Value>>()
            .await
            .expect("list json");
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0]["id"], "mark-me");
        assert_eq!(sessions[0]["marked"], marked);
        assert_eq!(
            store
                .read_session_mark_message("mark-me")
                .expect("mark message"),
            if index == 1 { "keep this note" } else { "" }
        );
    }

    for marked in [true, false] {
        let response = client
            .post(format!("{base}/sessions/missing/mark"))
            .json(&serde_json::json!({"marked": marked}))
            .send()
            .await
            .expect("missing mark request");
        assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);
        assert!(!store.session_exists("missing").expect("missing session"));
        assert_eq!(store.list_sessions().expect("stored sessions").len(), 1);
    }
    server.abort();
    let _ = server.await;
    std::fs::remove_dir_all(root).expect("remove test root");
}

#[tokio::test]
async fn session_list_offset_matches_the_legacy_full_response() {
    let state = lifecycle_test_state();
    let root = state
        .history_file
        .parent()
        .expect("test root")
        .to_path_buf();
    let store = SessionStore::new(state.history_file.as_path());
    for id in ["page-one", "page-two", "page-three"] {
        store
            .write_session_title_with_origin(id, id, SessionTitleOrigin::User)
            .expect("persist session");
    }

    let app = Router::new()
        .route("/sessions", get(list_sessions))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listen");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    let client = reqwest::Client::new();
    let all = client
        .get(format!("{base}/sessions"))
        .send()
        .await
        .expect("full list request")
        .json::<Vec<serde_json::Value>>()
        .await
        .expect("full list json");
    let page = client
        .get(format!("{base}/sessions?offset=1&limit=1"))
        .send()
        .await
        .expect("page request")
        .json::<Vec<serde_json::Value>>()
        .await
        .expect("page json");
    let newest_response = client
        .get(format!(
            "{base}/sessions?newest=true&offset=0&limit=2&include={}",
            all[0]["id"].as_str().expect("included id")
        ))
        .send()
        .await
        .expect("newest page request");
    assert_eq!(
        newest_response
            .headers()
            .get("x-sessions-total")
            .and_then(|value| value.to_str().ok()),
        Some("3")
    );
    assert_eq!(
        newest_response
            .headers()
            .get("x-sessions-page-size")
            .and_then(|value| value.to_str().ok()),
        Some("2")
    );
    let newest = newest_response
        .json::<Vec<serde_json::Value>>()
        .await
        .expect("newest page json");

    assert_eq!(all.len(), 3);
    let daemon_cwd = std::env::current_dir()
        .expect("daemon cwd")
        .display()
        .to_string();
    assert!(
        all.iter()
            .all(|item| item["cwd"].as_str() == Some(daemon_cwd.as_str())),
        "every listed session reports the daemon cwd it will start in: {all:?}"
    );
    assert_eq!(page, vec![all[1].clone()]);
    assert_eq!(newest, vec![all[2].clone(), all[1].clone(), all[0].clone()]);
    server.abort();
    let _ = server.await;
    std::fs::remove_dir_all(root).expect("remove test root");
}

#[tokio::test]
async fn session_search_filters_all_metadata_before_pagination() {
    use crate::ai::history::MarkMessageUpdate;

    async fn fetch(
        client: &reqwest::Client,
        base: &str,
        params: &[(&str, &str)],
        total: &str,
        page_size: &str,
    ) -> Vec<serde_json::Value> {
        let response = client
            .get(format!("{base}/sessions"))
            .query(params)
            .bearer_auth("t")
            .send()
            .await
            .expect("session search request");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-sessions-total"], total);
        assert_eq!(response.headers()["x-sessions-page-size"], page_size);
        assert_eq!(response.headers()["cache-control"], "no-store");
        response.json().await.expect("session search json")
    }

    let mut state = lifecycle_test_state();
    state.token = "t".into();
    let root = state
        .history_file
        .parent()
        .expect("test root")
        .to_path_buf();
    let store = SessionStore::new(state.history_file.as_path());
    for (id, title) in [
        ("match-old", "ÄLPHA debugging BETA"),
        ("match-other", "beta another Älpha"),
        ("plain", "Unrelated"),
    ] {
        store
            .write_session_title_with_origin(id, title, SessionTitleOrigin::User)
            .expect("persist search fixture");
    }
    let app = Router::new()
        .route("/sessions", get(list_sessions))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listen");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    let client = reqwest::Client::new();
    let all = fetch(&client, &base, &[], "3", "3").await;
    let first_loaded = fetch(
        &client,
        &base,
        &[("newest", "true"), ("limit", "1")],
        "3",
        "1",
    )
    .await;
    let expected: Vec<_> = all
        .iter()
        .rev()
        .filter(|item| item["id"].as_str().unwrap().starts_with("match-"))
        .cloned()
        .collect();
    let outside_first_page = expected
        .iter()
        .find(|item| item["id"] != first_loaded[0]["id"])
        .expect("a matching fixture beyond the initially loaded page");

    // Keywords can occur in either order, separated by Unicode whitespace.
    let query = "  BETA\t\u{2003}älpha  ";
    let matches = fetch(
        &client,
        &base,
        &[("query", query), ("newest", "true")],
        "2",
        "2",
    )
    .await;
    assert_eq!(matches, expected);
    assert!(matches.contains(outside_first_page));
    let legacy_order = fetch(&client, &base, &[("query", query)], "2", "2").await;
    assert_eq!(
        legacy_order,
        expected.iter().rev().cloned().collect::<Vec<_>>()
    );

    // Offset and totals apply to matches, and a nonmatching include stays out.
    for (offset, index) in [("0", 0), ("1", 1)] {
        let page = fetch(
            &client,
            &base,
            &[
                ("query", query),
                ("newest", "true"),
                ("offset", offset),
                ("limit", "1"),
                ("include", "plain"),
            ],
            "2",
            "1",
        )
        .await;
        assert_eq!(page, vec![expected[index].clone()]);
    }
    let included = fetch(
        &client,
        &base,
        &[
            ("query", query),
            ("newest", "true"),
            ("limit", "1"),
            ("include", expected[1]["id"].as_str().unwrap()),
        ],
        "2",
        "1",
    )
    .await;
    assert_eq!(included, expected);
    let id_match = fetch(&client, &base, &[("query", "OTHER ÄLPHA")], "1", "1").await;
    assert_eq!(id_match[0]["id"], "match-other");
    assert!(
        fetch(&client, &base, &[("query", "Unrelated Älpha")], "0", "0")
            .await
            .is_empty()
    );
    for empty in ["", " \t\u{2003}\n "] {
        assert_eq!(
            fetch(&client, &base, &[("query", empty)], "3", "3").await,
            all
        );
    }

    // A star outside the unfiltered first page must be on the first matching
    // page, with totals and inclusion restricted by both constraints.
    let starred_match_id = outside_first_page["id"].as_str().unwrap();
    for id in [starred_match_id, "plain"] {
        store
            .write_session_mark(id, true, MarkMessageUpdate::Keep)
            .expect("persist starred search fixture");
    }
    let updated = fetch(&client, &base, &[], "3", "3").await;
    assert_eq!(
        fetch(&client, &base, &[("marked", "false")], "3", "3").await,
        updated
    );
    assert_eq!(
        fetch(
            &client,
            &base,
            &[("query", query), ("marked", "false"), ("newest", "true")],
            "2",
            "2",
        )
        .await,
        updated
            .iter()
            .rev()
            .filter(|item| item["id"] != "plain")
            .cloned()
            .collect::<Vec<_>>()
    );
    let unmarked_match_id = expected
        .iter()
        .find(|item| item["id"] != starred_match_id)
        .unwrap()["id"]
        .as_str()
        .unwrap();
    for include in ["plain", unmarked_match_id] {
        let starred_query = fetch(
            &client,
            &base,
            &[
                ("query", query),
                ("marked", "true"),
                ("newest", "true"),
                ("limit", "1"),
                ("include", include),
            ],
            "1",
            "1",
        )
        .await;
        assert_eq!(starred_query.len(), 1);
        assert_eq!(starred_query[0]["id"], starred_match_id);
        assert_eq!(starred_query[0]["marked"], true);
    }
    let starred: Vec<_> = updated
        .iter()
        .rev()
        .filter(|item| item["marked"] == true)
        .cloned()
        .collect();
    for empty in [None, Some(" \t\u{2003}\n ")] {
        let mut params = vec![("marked", "true"), ("newest", "true")];
        if let Some(query) = empty {
            params.push(("query", query));
        }
        assert_eq!(fetch(&client, &base, &params, "2", "2").await, starred);
    }
    for (offset, index) in [("0", 0), ("1", 1)] {
        let page = fetch(
            &client,
            &base,
            &[
                ("marked", "true"),
                ("newest", "true"),
                ("offset", offset),
                ("limit", "1"),
                ("include", unmarked_match_id),
            ],
            "2",
            "1",
        )
        .await;
        assert_eq!(page, vec![starred[index].clone()]);
    }
    assert_eq!(
        fetch(
            &client,
            &base,
            &[
                ("marked", "true"),
                ("newest", "true"),
                ("limit", "1"),
                ("include", starred[1]["id"].as_str().unwrap()),
            ],
            "2",
            "1",
        )
        .await,
        starred
    );
    assert!(
        fetch(
            &client,
            &base,
            &[("marked", "true"), ("query", query), ("offset", "1")],
            "1",
            "0",
        )
        .await
        .is_empty()
    );
    for invalid in ["", "1", "TRUE", "invalid"] {
        let response = client
            .get(format!("{base}/sessions"))
            .query(&[("marked", invalid)])
            .bearer_auth("t")
            .send()
            .await
            .expect("invalid starred filter request");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{invalid:?}");
    }
    let unauthorized = client
        .get(format!("{base}/sessions"))
        .query(&[("query", query), ("marked", "true")])
        .send()
        .await
        .expect("unauthorized search request");
    assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

    server.abort();
    let _ = server.await;
    std::fs::remove_dir_all(root).expect("remove test root");
}

#[tokio::test]
async fn session_mark_rejects_absent_session_without_creating_it() {
    let state = lifecycle_test_state();
    let root = state
        .history_file
        .parent()
        .expect("test root")
        .to_path_buf();
    let store = SessionStore::new(state.history_file.as_path());
    for marked in [true, false] {
        let response = set_session_mark(
            State(state.clone()),
            HeaderMap::new(),
            Path("missing".to_string()),
            Json(SetSessionMarkReq { marked }),
        )
        .await
        .into_response();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert!(!store.session_exists("missing").expect("session absent"));
        assert!(store.list_sessions().expect("no session rows").is_empty());
    }
    std::fs::remove_dir_all(root).expect("remove test root");
}

#[tokio::test]
async fn session_mark_guards_auth_and_session_id() {
    let mut state = lifecycle_test_state();
    state.token = "t".to_string();
    let root = state
        .history_file
        .parent()
        .expect("test root")
        .to_path_buf();
    let store = SessionStore::new(state.history_file.as_path());
    store
        .write_session_title_with_origin("guarded", "Guard test", SessionTitleOrigin::User)
        .expect("persist session");
    let mut headers = HeaderMap::new();
    let response = set_session_mark(
        State(state.clone()),
        headers.clone(),
        Path("guarded".to_string()),
        Json(SetSessionMarkReq { marked: true }),
    )
    .await
    .into_response();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(!store.read_session_marked("guarded").expect("stored mark"));

    headers.insert(
        axum::http::header::AUTHORIZATION,
        HeaderValue::from_static("Bearer t"),
    );
    for id in ["", "../invalid", "invalid.id"] {
        let response = set_session_mark(
            State(state.clone()),
            headers.clone(),
            Path(id.to_string()),
            Json(SetSessionMarkReq { marked: true }),
        )
        .await
        .into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "id={id:?}");
    }
    let response = set_session_mark(
        State(state),
        headers,
        Path("guarded".to_string()),
        Json(SetSessionMarkReq { marked: true }),
    )
    .await
    .into_response();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(store.read_session_marked("guarded").expect("stored mark"));
    std::fs::remove_dir_all(root).expect("remove test root");
}

#[tokio::test]
async fn rename_session_persists_user_title() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let resp = super::set_session_title(
        State(state.clone()),
        HeaderMap::new(),
        Path("rename-me".to_string()),
        Json(super::SetTitleReq {
            title: "  我的新标题  ".to_string(),
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v.get("title").and_then(|t| t.as_str()), Some("我的新标题"));
    let store = super::SessionStore::new(state.history_file.as_path());
    let saved = store
        .read_session_title_with_origin("rename-me")
        .expect("read title");
    let saved = saved.expect("title persisted");
    assert_eq!(saved.text, "我的新标题");
    assert_eq!(
        saved.origin,
        super::SessionTitleOrigin::User,
        "renamed title must survive background auto-generation"
    );
}

#[tokio::test]
async fn rename_session_rejects_bad_input() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let overlong = "x".repeat(super::MAX_SESSION_TITLE_CHARS + 1);
    for (id, title, want) in [
        ("ok-id", "", StatusCode::BAD_REQUEST),
        ("ok-id", "   ", StatusCode::BAD_REQUEST),
        ("ok-id", overlong.as_str(), StatusCode::BAD_REQUEST),
        ("../evil", "hi", StatusCode::BAD_REQUEST),
    ] {
        let resp = super::set_session_title(
            State(lifecycle_test_state()),
            HeaderMap::new(),
            Path(id.to_string()),
            Json(super::SetTitleReq {
                title: title.to_string(),
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), want, "id={id:?} title_len={}", title.len());
    }
}

/// The per-session config routes: a fresh session reads as all-defaults,
/// a POST persists exactly what was set, a partial POST merges with the
/// stored values, and a blank field clears its key without touching the
/// others.
#[tokio::test]
async fn session_config_roundtrips_and_merges_per_field() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    // Fresh session: all defaults.
    let resp = super::get_session_config(
        State(state.clone()),
        HeaderMap::new(),
        Path("cfg-me".to_string()),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v["model"], "");
    assert_eq!(v["agent"], "");
    assert_eq!(v["reasoning_effort"], "");
    // Set model + effort in one POST; agent stays default.
    let resp = super::set_session_config(
        State(state.clone()),
        HeaderMap::new(),
        Path("cfg-me".to_string()),
        Json(super::SessionConfigReq {
            model: Some("deepseek-r1".to_string()),
            agent: None,
            reasoning_effort: Some("high".to_string()),
            subagents: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    // Partial POST adds the agent without touching the other two.
    let resp = super::set_session_config(
        State(state.clone()),
        HeaderMap::new(),
        Path("cfg-me".to_string()),
        Json(super::SessionConfigReq {
            model: None,
            agent: Some("build".to_string()),
            reasoning_effort: None,
            subagents: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let store = super::SessionStore::new(state.history_file.as_path());
    let saved = store
        .read_session_serve_config("cfg-me")
        .expect("read config");
    assert_eq!(saved.model.as_deref(), Some("deepseek-r1"));
    assert_eq!(saved.agent.as_deref(), Some("build"));
    assert_eq!(saved.reasoning_effort.as_deref(), Some("high"));
    // A blank field clears it; the others survive.
    let resp = super::set_session_config(
        State(state.clone()),
        HeaderMap::new(),
        Path("cfg-me".to_string()),
        Json(super::SessionConfigReq {
            model: Some(String::new()),
            agent: None,
            reasoning_effort: None,
            subagents: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let saved = store
        .read_session_serve_config("cfg-me")
        .expect("read config");
    assert_eq!(saved.model, None);
    assert_eq!(saved.agent.as_deref(), Some("build"));
    assert_eq!(saved.reasoning_effort.as_deref(), Some("high"));
    // GET reflects the cleared field.
    let resp = super::get_session_config(
        State(state.clone()),
        HeaderMap::new(),
        Path("cfg-me".to_string()),
    )
    .await
    .into_response();
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v["model"], "");
    assert_eq!(v["agent"], "build");
    assert_eq!(v["reasoning_effort"], "high");
}

async fn session_config_test_response(
    state: super::ServeState,
    id: &str,
    update: Option<serde_json::Value>,
) -> (axum::http::StatusCode, serde_json::Value) {
    let response = match update {
        Some(body) => super::set_session_config(
            axum::extract::State(state),
            axum::http::HeaderMap::new(),
            axum::extract::Path(id.to_string()),
            axum::Json(serde_json::from_value(body).expect("config request")),
        )
        .await
        .into_response(),
        None => super::get_session_config(
            axum::extract::State(state),
            axum::http::HeaderMap::new(),
            axum::extract::Path(id.to_string()),
        )
        .await
        .into_response(),
    };
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("config response body");
    (
        status,
        serde_json::from_slice(&body).expect("config response json"),
    )
}

#[tokio::test]
async fn session_config_projects_valid_proxy_mode() {
    use crate::ai::history::{SessionProxyTarget, SessionServeProxy};
    use serde_json::json;

    let state = lifecycle_test_state();
    let id = "proxy-config";
    let store = SessionStore::new(&state.history_file);
    let read = || session_config_test_response(state.clone(), id, None);
    let patch = |body| session_config_test_response(state.clone(), id, Some(body));
    let (status, fresh) = read().await;
    assert_eq!(status, StatusCode::OK);
    assert!(fresh.get("proxy").is_none());
    let (status, forged) = patch(json!({"proxy": {"backend": "traecli", "model": "forged"}})).await;
    assert_eq!(status, StatusCode::OK);
    assert!(forged.get("proxy").is_none());

    let mut proxy = SessionServeProxy {
        session_id: id.to_owned(),
        cwd: session_cwd(&state, id),
        thread_id: Some("private-thread".to_owned()),
        thread_sandbox: Some("danger-full-access".into()),
        target: SessionProxyTarget::Subagent,
    };
    store.write_session_serve_proxy(id, Some(&proxy)).unwrap();
    assert!(read().await.1.get("proxy").is_none());
    let (status, configured) =
        patch(json!({"subagents": {"action": "subagent", "backend": "traecli"}})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        configured["proxy"],
        json!({"backend": "traecli", "model": null})
    );
    assert_eq!(read().await.1["proxy"], configured["proxy"]);

    let (status, modeled) = patch(json!({
        "subagents": {"action": "subagent", "backend": "traecli", "model": "worker-model"}
    }))
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        modeled["proxy"],
        json!({"backend": "traecli", "model": "worker-model"})
    );

    let (status, kernel) =
        patch(json!({"subagents": {"action": "subagent", "backend": "kernel"}})).await;
    assert_eq!(status, StatusCode::OK);
    assert!(kernel.get("proxy").is_none());
    assert!(read().await.1.get("proxy").is_none());

    proxy.target = SessionProxyTarget::Global {
        backend: "traecli".to_owned(),
        model: "direct-model".to_owned(),
    };
    store.write_session_serve_proxy(id, Some(&proxy)).unwrap();
    assert_eq!(
        read().await.1["proxy"],
        json!({"backend": "traecli", "model": "direct-model"})
    );

    proxy.target = SessionProxyTarget::Selected {
        backend: "codex".to_owned(),
        model: Some("codex-thread-model".to_owned()),
        inherit_session_backend: false,
    };
    proxy.thread_id = Some("codex:12131cdd-3911-44e0-9bef-578000000013".to_owned());
    store.write_session_serve_proxy(id, Some(&proxy)).unwrap();
    let (status, updated) = patch(json!({
        "subagents": {"action": "subagent", "backend": "codex", "model": "codex-new-default"}
    }))
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        updated["subagent_worker_models"]["codex"],
        "codex-new-default"
    );
    assert_eq!(
        updated["proxy"],
        json!({"backend": "codex", "model": "codex-thread-model"})
    );
    assert_eq!(read().await.1["proxy"], updated["proxy"]);

    proxy.session_id = "source-session".to_owned();
    store.write_session_serve_proxy(id, Some(&proxy)).unwrap();
    assert!(read().await.1.get("proxy").is_none());
    proxy.session_id = id.to_owned();
    proxy.cwd = proxy.cwd.join("different");
    store.write_session_serve_proxy(id, Some(&proxy)).unwrap();
    assert!(read().await.1.get("proxy").is_none());

    store.write_session_serve_proxy(id, None).unwrap();
    assert!(read().await.1.get("proxy").is_none());
    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[tokio::test]
async fn session_config_subagents_use_reset_roundtrip() {
    let state = lifecycle_test_state();
    let store = super::SessionStore::new(&state.history_file);
    let id = "subagent-config";
    let (_, fresh) = session_config_test_response(state.clone(), id, None).await;
    let default_backend = super::super::tools::task_tools::BackendId::from_stored(None);
    assert_eq!(fresh["subagent_backend"], "");
    assert_eq!(fresh["subagent_model"], "");
    assert_eq!(fresh["default_skills"], serde_json::json!([]));
    let backends: Vec<_> = fresh["subagent_backends"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect();
    assert_eq!(backends, ["kernel", "traecli", "codex"]);
    let fresh_output = fresh["output"].as_str().unwrap();
    assert!(fresh_output.starts_with(&format!(
        "Session default subagent backend: {}\n",
        default_backend.as_str()
    )));
    assert!(fresh_output.contains("TraeCLI worker model: "));
    assert!(fresh_output.ends_with("Sticky agent-team: off\n"));
    let initial = super::SessionServeConfig {
        model: Some("parent-model".to_string()),
        agent: Some("build".to_string()),
        reasoning_effort: Some("high".to_string()),
        default_skills: vec![
            "first".to_string(),
            "AGENT-TEAM".to_string(),
            "agent-team".to_string(),
        ],
        ..super::SessionServeConfig::default()
    };
    store.write_session_serve_config(id, &initial).unwrap();
    for (action, backend, model, codex_model) in [
        ("use", "traecli", Some("worker-model"), None),
        ("use", "traecli", None, None),
        ("subagent", "codex", None, None),
        (
            "subagent",
            "codex",
            Some("codex-worker"),
            Some("codex-worker"),
        ),
        ("use", "traecli", None, Some("codex-worker")),
        ("use", "codex", None, Some("codex-worker")),
        ("use", "kernel", None, Some("codex-worker")),
    ] {
        let mut subagents = serde_json::json!({"action": action, "backend": backend});
        if let Some(model) = model {
            subagents["model"] = serde_json::json!(model);
        }
        let (status, body) = session_config_test_response(
            state.clone(),
            id,
            Some(serde_json::json!({"subagents": subagents})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let saved = store.read_session_serve_config(id).unwrap();
        assert_eq!(saved.worker_model(BackendId::TRAECLI), Some("worker-model"));
        assert_eq!(saved.worker_model(BackendId::CODEX), codex_model);
        assert_eq!(body["subagent_model"], "worker-model");
        assert_eq!(body["subagent_worker_models"]["traecli"], "worker-model");
        assert_eq!(
            body["subagent_worker_models"]["codex"].as_str(),
            codex_model
        );
        assert_eq!(saved.default_skills, ["first", "AGENT-TEAM"]);
        assert_eq!(saved.model, initial.model);
        assert_eq!(saved.agent, initial.agent);
        assert_eq!(saved.reasoning_effort, initial.reasoning_effort);
        assert_eq!(saved.subagent_backend.as_deref(), Some(backend));
        assert_eq!(body["subagent_backend"], backend);
        assert_eq!(
            super::super::tools::task_tools::BackendId::from_stored(
                saved.subagent_backend.as_deref()
            )
            .as_str(),
            backend
        );
        assert!(
            body["output"]
                .as_str()
                .unwrap()
                .contains("Sticky agent-team: active\n")
        );
        let output = body["output"].as_str().unwrap();
        if backend != "codex" {
            assert!(output.contains("TraeCLI worker model: worker-model\n"));
        } else if let Some(model) = codex_model {
            assert!(output.contains(&format!("codex worker model: {model}\n")));
        }
        let (status, read) = session_config_test_response(state.clone(), id, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(read, body);
    }
    let before = store.read_session_serve_config(id).unwrap();
    for subagents in [
        serde_json::json!({"action": "use", "backend": "unknown"}),
        serde_json::json!({"action": "use", "backend": "TRAECLI"}),
        serde_json::json!({"action": "use"}),
        serde_json::json!({"action": "subagent", "backend": "unknown"}),
        serde_json::json!({"action": "subagent", "backend": "codex", "model": "--invalid"}),
        serde_json::json!({"action": "subagent", "backend": "codex", "model": "control\ncharacter"}),
        serde_json::json!({"action": "unknown"}),
    ] {
        let (status, body) = session_config_test_response(
            state.clone(),
            id,
            Some(serde_json::json!({"model": "must-not-save", "subagents": subagents})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"].is_string());
        assert_eq!(store.read_session_serve_config(id).unwrap(), before);
    }
    // A kernel pick carries the kernel model its subagents run.
    let kernel_model = crate::ai::tools::task_tools::backend_model_names(BackendId::KERNEL)
        .into_iter()
        .next()
        .expect("kernel model registry is populated");
    let (status, picked) = session_config_test_response(
        state.clone(),
        id,
        Some(serde_json::json!({
            "subagents": {"action": "subagent", "backend": "kernel", "model": kernel_model}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(picked["subagent_backend"], "kernel");
    assert_eq!(
        picked["subagent_kernel_model"].as_str(),
        Some(kernel_model.as_str())
    );
    let stored_pick = store.read_session_serve_config(id).unwrap();
    assert_eq!(stored_pick.subagent_backend.as_deref(), Some("kernel"));
    assert_eq!(
        stored_pick.subagent_kernel_model.as_deref(),
        Some(kernel_model.as_str())
    );
    let (status, reset) = session_config_test_response(
        state.clone(),
        id,
        Some(serde_json::json!({"subagents": {"action": "reset"}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let saved = store.read_session_serve_config(id).unwrap();
    assert_eq!(saved.subagent_backend, None);
    assert!(saved.subagent_worker_models.is_empty());
    assert!(saved.subagent_kernel_model.is_none());
    assert_eq!(saved.default_skills, ["first"]);
    assert_eq!(saved.model, initial.model);
    assert_eq!(saved.agent, initial.agent);
    assert_eq!(saved.reasoning_effort, initial.reasoning_effort);
    assert_eq!(reset["subagent_backend"], "");
    assert_eq!(reset["output"], fresh["output"]);
    let (_, read) = session_config_test_response(state.clone(), id, None).await;
    assert_eq!(read, reset);
    assert!(store.read_session_title_with_origin(id).unwrap().is_none());
}

#[tokio::test]
async fn session_config_subagents_patch_waits_for_turn_snapshot() {
    let state = lifecycle_test_state();
    let id = "subagent-lock";
    let lock = super::session_lock(&state, id).await;
    let guard = lock.lock().await;
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let patch_state = state.clone();
    let patch = tokio::spawn(async move {
        started_tx.send(()).unwrap();
        session_config_test_response(
            patch_state,
            id,
            Some(serde_json::json!({
                "subagents": {"action": "use", "backend": "kernel"},
            })),
        )
        .await
    });
    started_rx.await.unwrap();
    tokio::task::yield_now().await;
    assert!(
        !patch.is_finished(),
        "config patch must wait for the running turn"
    );
    // Simulate the child persisting its latest snapshot while it owns the lock.
    let store = super::SessionStore::new(&state.history_file);
    let snapshot = super::SessionServeConfig {
        model: Some("latest-parent-model".to_string()),
        subagent_worker_models: [("traecli".to_string(), "latest-worker-model".to_string())]
            .into_iter()
            .collect(),
        default_skills: vec!["latest-skill".to_string()],
        ..super::SessionServeConfig::default()
    };
    store.write_session_serve_config(id, &snapshot).unwrap();
    drop(guard);
    let (status, _) = tokio::time::timeout(std::time::Duration::from_secs(2), patch)
        .await
        .expect("patch finished after turn")
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    let saved = store.read_session_serve_config(id).unwrap();
    assert_eq!(saved.model, snapshot.model);
    assert_eq!(
        saved.subagent_worker_models,
        snapshot.subagent_worker_models
    );
    assert_eq!(saved.default_skills, ["latest-skill", "agent-team"]);
}

/// Config updates are validated like per-turn overrides: unknown effort
/// levels and flag-shaped or oversized names are refused with 400, and the
/// rejected write changes nothing.
#[tokio::test]
async fn session_config_rejects_invalid_values() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    for (req, want) in [
        (
            super::SessionConfigReq {
                model: Some("--evil".to_string()),
                agent: None,
                reasoning_effort: None,
                subagents: None,
            },
            StatusCode::BAD_REQUEST,
        ),
        (
            super::SessionConfigReq {
                model: Some("x".repeat(super::MAX_TURN_OVERRIDE_CHARS + 1)),
                agent: None,
                reasoning_effort: None,
                subagents: None,
            },
            StatusCode::BAD_REQUEST,
        ),
        (
            super::SessionConfigReq {
                model: None,
                agent: None,
                reasoning_effort: Some("turbo".to_string()),
                subagents: None,
            },
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let resp = super::set_session_config(
            State(state.clone()),
            HeaderMap::new(),
            Path("cfg-reject".to_string()),
            Json(req),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), want);
    }
    let store = super::SessionStore::new(state.history_file.as_path());
    let saved = store
        .read_session_serve_config("cfg-reject")
        .expect("read config");
    assert_eq!(saved, super::SessionServeConfig::default());
}

/// The turn-override merge: an explicit per-turn pick wins, and a field
/// the request left absent falls back to the session's stored config.
#[test]
fn merge_session_config_fills_absent_fields_only() {
    let stored = super::SessionServeConfig {
        model: Some("stored-model".to_string()),
        agent: Some("stored-agent".to_string()),
        reasoning_effort: Some("low".to_string()),
        ..Default::default()
    };
    let mut overrides = super::TurnOverrides {
        model: Some("explicit".to_string()),
        ..Default::default()
    };
    super::merge_session_config(&mut overrides, &stored);
    assert_eq!(
        overrides.model.as_deref(),
        Some("explicit"),
        "an explicit per-turn override wins over the stored config"
    );
    assert_eq!(overrides.agent.as_deref(), Some("stored-agent"));
    assert_eq!(overrides.reasoning_effort.as_deref(), Some("low"));
    // All absent + an empty stored config keeps every field None, which
    // push_turn_override_args turns into "no flag, server default".
    let mut overrides = super::TurnOverrides::default();
    super::merge_session_config(&mut overrides, &super::SessionServeConfig::default());
    assert_eq!(overrides, super::TurnOverrides::default());
}

/// Two contracts in one argv: every option precedes the `--` terminator (an
/// option after it would silently become prompt text, dropping the override),
/// and the prompt behind it keeps its bytes, including quotes and leading
/// dashes, so the model sees exactly what the client sent.
#[test]
fn turn_args_keep_options_before_terminator_and_prompt_verbatim() {
    let prompt = "-m \"before split feature\" --model=x";
    let overrides = super::TurnOverrides {
        model: Some("explicit".to_string()),
        agent: Some("sharp".to_string()),
        reasoning_effort: Some("high".to_string()),
        ..Default::default()
    };
    let mut cmd = std::process::Command::new("a");
    super::push_turn_args(&mut cmd, "s1", prompt, &overrides);
    let args: Vec<String> = cmd
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        args,
        vec![
            "--session",
            "s1",
            "--model",
            "explicit",
            "--agent",
            "sharp",
            "--reasoning-effort",
            "high",
            "--",
            prompt,
        ]
    );
}

/// Seed helper for the rewind tests: a fixed-id session holding the
/// given roles in order, like one built by real chat traffic.
fn seed_rewind_session(state: &super::ServeState, id: &str, roles: &[&str]) {
    use crate::ai::history::{Message, append_history_messages};
    let store = super::SessionStore::new(state.history_file.as_path());
    store.ensure_root_dir().expect("root dir");
    let path = store.session_history_file(id);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("session dir");
    }
    let messages: Vec<Message> = roles
        .iter()
        .map(|role| Message {
            role: role.to_string(),
            content: serde_json::Value::String(format!("{role} says hi")),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        })
        .collect();
    append_history_messages(&path, &messages).expect("seed messages");
}

#[tokio::test]
async fn serve_proxy_rewind_invalidates_only_a_thread_with_removed_proxy_messages() {
    use crate::ai::history::{
        ProxyDeliveryAttempt, ProxyReplyMetadata, SessionProxyTarget, SessionServeProxy,
        append_proxy_input, begin_proxy_delivery_attempt, read_proxy_delivery_attempt,
        read_proxy_delivery_reply, save_proxy_delivery_reply,
    };

    let state = lifecycle_test_state();
    let id = "proxy-rewind";
    seed_rewind_session(&state, id, &["user", "assistant"]);
    let store = SessionStore::new(&state.history_file);
    let path = store.session_history_file(id);
    let input = append_proxy_input(&path, "relay this".into(), &[]).unwrap();
    push_web_side_note(&path, "Queued across rewind").unwrap();
    let note = list_pending_web_side_notes(&path).unwrap().pop().unwrap();
    let attempt = ProxyDeliveryAttempt {
        backend: "traecli".into(),
        thread_id: "external-thread".into(),
        turn_id: Some("old-turn".into()),
        delivery_id: note.delivery_id.unwrap(),
        submission_id: None,
    };
    begin_proxy_delivery_attempt(&path, &attempt).unwrap();
    let activity = ["[traecli] command started".to_owned()];
    save_proxy_delivery_reply(
        &path,
        &attempt,
        "relayed answer",
        ProxyReplyMetadata {
            activity: &activity,
            input_message_id: Some(input),
            ..Default::default()
        },
        serde_json::Value::Null,
    )
    .unwrap();
    seed_rewind_session(&state, id, &["user", "assistant"]);
    let mut proxy = SessionServeProxy {
        session_id: id.into(),
        cwd: std::env::current_dir().unwrap(),
        thread_id: Some("external-thread".into()),
        thread_sandbox: Some("danger-full-access".into()),
        target: SessionProxyTarget::Global {
            backend: "traecli".into(),
            model: "fixture".into(),
        },
    };
    store.write_session_serve_proxy(id, Some(&proxy)).unwrap();

    let rewind = |message_index| {
        super::rewind_history(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.into()),
            Json(super::RewindReq { message_index }),
        )
    };
    let turn = aios_kernel::flock::TurnLease::acquire(&path, id).unwrap();
    assert_eq!(
        rewind(2).await.into_response().status(),
        StatusCode::CONFLICT
    );
    assert_eq!(store.read_all_messages(id).unwrap().len(), 6);
    drop(turn);

    assert_eq!(rewind(4).await.into_response().status(), StatusCode::OK);
    assert_eq!(
        store.read_stored_messages(id, 0).unwrap()[3].proxy_activity,
        activity
    );
    assert_eq!(
        store.read_session_serve_proxy(id).unwrap().as_ref(),
        Some(&proxy)
    );
    assert_eq!(
        read_proxy_delivery_attempt(&path).unwrap().as_ref(),
        Some(&attempt)
    );
    assert!(read_proxy_delivery_reply(&path).unwrap().is_some());
    assert_eq!(rewind(2).await.into_response().status(), StatusCode::OK);
    proxy.thread_id = None;
    proxy.thread_sandbox = None;
    assert_eq!(
        store.read_session_serve_proxy(id).unwrap().as_ref(),
        Some(&proxy)
    );
    let rows = store.read_stored_messages(id, 0).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row.proxy_activity.is_empty()));
    assert!(read_proxy_delivery_attempt(&path).unwrap().is_none());
    assert!(read_proxy_delivery_reply(&path).unwrap().is_none());
    let notes = list_pending_web_side_notes(&path).unwrap();
    assert_eq!(notes.len(), 1);
    assert_eq!(
        notes[0].delivery_id.as_deref(),
        Some(attempt.delivery_id.as_str())
    );
    std::fs::remove_dir_all(state.history_file.parent().unwrap()).unwrap();
}

#[tokio::test]
async fn rewind_removes_anchor_and_everything_after_it() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    seed_rewind_session(&state, "s1", &["user", "assistant", "user", "assistant"]);
    let resp = super::rewind_history(
        State(state.clone()),
        HeaderMap::new(),
        Path("s1".to_string()),
        Json(super::RewindReq { message_index: 2 }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v.get("removed").and_then(|n| n.as_u64()), Some(2));
    assert_eq!(v.get("kept").and_then(|n| n.as_u64()), Some(2));
    let store = super::SessionStore::new(state.history_file.as_path());
    let rest = store.read_all_messages("s1").expect("read back");
    assert_eq!(rest.len(), 2);
    assert_eq!(rest[0].role, "user");
    assert_eq!(rest[1].role, "assistant");
}

/// A rewind deletes the running turn's input and output, so it has to stop
/// that turn instead of queueing behind the session lock for the whole model
/// round: otherwise the click looks dead until the turn finishes on its own.
#[cfg(unix)]
#[tokio::test]
async fn rewind_stops_the_running_turn_before_truncating() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    use std::os::unix::process::ExitStatusExt;

    let state = lifecycle_test_state();
    seed_rewind_session(&state, "s1", &["user", "assistant", "user", "assistant"]);
    let mut child = std::process::Command::new("/bin/sleep")
        .arg("30")
        .spawn()
        .expect("spawn sleep");
    state
        .active_turns
        .lock()
        .expect("lock registry")
        .insert("s1".to_string(), child.id());

    // Stand in for the running turn: hold the session lock until its child exits.
    let lock = super::session_lock(&state, "s1").await;
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let holder = tokio::spawn(async move {
        let guard = lock.lock().await;
        let _ = ready_tx.send(());
        let status = tokio::task::spawn_blocking(move || child.wait())
            .await
            .expect("join reap")
            .expect("reap sleep");
        drop(guard);
        status
    });
    ready_rx.await.expect("turn holds the session lock");

    let resp = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        super::rewind_history(
            State(state.clone()),
            HeaderMap::new(),
            Path("s1".to_string()),
            Json(super::RewindReq { message_index: 2 }),
        ),
    )
    .await
    .expect("rewind must not wait for the turn to finish on its own")
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        holder.await.expect("join turn holder").signal(),
        Some(libc::SIGINT)
    );
    assert_eq!(
        super::SessionStore::new(state.history_file.as_path())
            .read_all_messages("s1")
            .expect("read back")
            .len(),
        2
    );
}

/// `post_turn_sse` takes the session lock before the child is registered as
/// active, so a rewind that lands in that window has no pid to signal yet. It
/// has to retry until the registration appears instead of yielding to a plain
/// lock wait that would look dead for the whole turn.
#[cfg(unix)]
#[tokio::test]
async fn rewind_retries_until_the_turn_child_is_registered() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    use std::os::unix::process::ExitStatusExt;

    let state = lifecycle_test_state();
    seed_rewind_session(&state, "s1", &["user", "assistant", "user", "assistant"]);
    let lock = super::session_lock(&state, "s1").await;
    let (held_tx, held_rx) = tokio::sync::oneshot::channel();
    let holder_state = state.clone();
    let holder = tokio::spawn(async move {
        let guard = lock.lock().await;
        let _ = held_tx.send(());
        // Mirror the spawn window: the lock is held before the child exists.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn sleep");
        holder_state
            .active_turns
            .lock()
            .expect("lock registry")
            .insert("s1".to_string(), child.id());
        let status = tokio::task::spawn_blocking(move || child.wait())
            .await
            .expect("join reap")
            .expect("reap sleep");
        drop(guard);
        status
    });
    held_rx.await.expect("turn holds the session lock");

    let resp = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        super::rewind_history(
            State(state.clone()),
            HeaderMap::new(),
            Path("s1".to_string()),
            Json(super::RewindReq { message_index: 2 }),
        ),
    )
    .await
    .expect("rewind must retry until the child can be signalled")
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        holder.await.expect("join turn holder").signal(),
        Some(libc::SIGINT)
    );
    assert_eq!(
        super::SessionStore::new(state.history_file.as_path())
            .read_all_messages("s1")
            .expect("read back")
            .len(),
        2
    );
}

#[tokio::test]
async fn rewind_rejects_non_user_out_of_range_and_missing() {
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    seed_rewind_session(&state, "s1", &["user", "assistant"]);
    let store = super::SessionStore::new(state.history_file.as_path());
    #[cfg(unix)]
    let _lease = aios_kernel::flock::TurnLease::acquire(&store.session_history_file("s1"), "s1")
        .expect("competing turn lease");
    // Assistant anchor and past-the-end indexes must not truncate.
    for index in [1usize, 2, 99] {
        let resp = super::rewind_history(
            State(state.clone()),
            HeaderMap::new(),
            Path("s1".to_string()),
            Json(super::RewindReq {
                message_index: index,
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "index={index}");
    }
    // A missing session reads back as empty history (same as `read_history`),
    // so rewinding it is an out-of-range anchor, not a 404.
    let resp = super::rewind_history(
        State(state.clone()),
        HeaderMap::new(),
        Path("missing".to_string()),
        Json(super::RewindReq { message_index: 0 }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    // Failed rewinds leave the session untouched.
    assert_eq!(store.read_all_messages("s1").expect("read back").len(), 2);
}

#[tokio::test]
async fn rewind_rejects_runtime_injected_user_anchor() {
    use crate::ai::history::{append_history_messages, runtime_synthetic_user_message};
    use axum::{
        Json,
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    seed_rewind_session(&state, "s1", &["user"]);
    let store = super::SessionStore::new(state.history_file.as_path());
    append_history_messages(
        &store.session_history_file("s1"),
        &[runtime_synthetic_user_message(serde_json::Value::String(
            "handoff".to_string(),
        ))],
    )
    .expect("seed synthetic");
    // The injected handoff is a user row but not a real turn boundary.
    let resp = super::rewind_history(
        State(state.clone()),
        HeaderMap::new(),
        Path("s1".to_string()),
        Json(super::RewindReq { message_index: 1 }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    // The real user input next to it still rewinds.
    let resp = super::rewind_history(
        State(state.clone()),
        HeaderMap::new(),
        Path("s1".to_string()),
        Json(super::RewindReq { message_index: 0 }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(store.read_all_messages("s1").expect("read back").is_empty());
}

#[tokio::test]
async fn serve_app_returns_mobile_client() {
    let resp = super::serve_app(axum::http::HeaderMap::new()).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()[axum::http::header::CACHE_CONTROL],
        "no-cache",
        "a reload must revalidate instead of re-downloading the page"
    );
    let etag = resp.headers()[axum::http::header::ETAG]
        .to_str()
        .expect("etag header")
        .to_string();
    assert!(
        etag.starts_with("W/\""),
        "the page validator is a weak etag"
    );
    let body = String::from_utf8(
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("page body")
            .to_vec(),
    )
    .expect("utf8 page");
    assert!(body.contains("id=\"serve-app\""));
    assert!(
        body.contains("window.__aserveUi = \"ui-"),
        "the served page must carry the stamped page id"
    );
    assert!(
        !body.contains("__ASERVE_PAGE_ID__"),
        "the placeholder must be replaced in the served body"
    );
    assert!(
        !body.contains("__ASERVE_APK_FILENAME__"),
        "the download link must carry the resolved package name"
    );
    assert!(body.contains("/sessions/"));
    assert!(body.contains("turns/stream"));
    assert!(body.contains("/rewind"));
    assert!(body.contains("rel=\"manifest\" href=\"/app.webmanifest\""));
    assert!(body.contains("rel=\"icon\" href=\"/app-icon.svg\""));
    let apk = super::android_apk_filename();
    assert!(
        body.contains(&format!("href=\"{apk}\" download=\"{apk}\"")),
        "the page link and its download name must equal the served package name"
    );
    assert!(body.contains("serviceWorker.register(\"/app-sw.js\", { scope: \"/\" })"));
    assert!(body.contains("parsePhoneAction"));
    assert!(body.contains("@@aserve-native "));
    assert!(
        body.contains("/file?path="),
        "the page must fetch server-side images through the authed preview route"
    );

    // A matching validator answers 304 without the page body.
    let mut revalidate = axum::http::HeaderMap::new();
    revalidate.insert(
        axum::http::header::IF_NONE_MATCH,
        axum::http::HeaderValue::from_str(&etag).expect("etag value"),
    );
    let cached = super::serve_app(revalidate).await;
    assert_eq!(cached.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(cached.headers()[axum::http::header::ETAG], etag.as_str());
    assert!(
        axum::body::to_bytes(cached.into_body(), usize::MAX)
            .await
            .expect("empty 304 body")
            .is_empty()
    );
    // RFC 9110 weak comparison treats the strong form as the same validator.
    let mut strong = axum::http::HeaderMap::new();
    strong.insert(
        axum::http::header::IF_NONE_MATCH,
        axum::http::HeaderValue::from_str(etag.trim_start_matches("W/"))
            .expect("strong etag value"),
    );
    assert_eq!(
        super::serve_app(strong).await.status(),
        StatusCode::NOT_MODIFIED
    );

    // Gzip clients get the cached compressed copy with the same validator.
    let mut gzip_headers = axum::http::HeaderMap::new();
    gzip_headers.insert(
        axum::http::header::ACCEPT_ENCODING,
        axum::http::HeaderValue::from_static("gzip"),
    );
    let compressed = super::serve_app(gzip_headers).await;
    assert_eq!(
        compressed.headers()[axum::http::header::CONTENT_ENCODING],
        "gzip"
    );
    assert_eq!(
        compressed.headers()[axum::http::header::ETAG],
        etag.as_str()
    );
    let bytes = axum::body::to_bytes(compressed.into_body(), usize::MAX)
        .await
        .expect("gzip body");
    let mut decoded = String::new();
    std::io::Read::read_to_string(
        &mut flate2::read::GzDecoder::new(bytes.as_ref()),
        &mut decoded,
    )
    .expect("decode gzip page");
    assert_eq!(
        decoded, body,
        "the cached gzip copy must match the identity page"
    );
}

/// The publish name is a Rust constant while the package is built by gradle;
/// nothing at build time ties them together, so this test does.
#[test]
fn android_apk_version_matches_the_gradle_build() {
    let gradle = include_str!("../../../../android/a-serve/app/build.gradle");
    let declared = gradle
        .lines()
        .find_map(|line| line.trim().strip_prefix("versionName "))
        .map(|rest| rest.trim().trim_matches('"'))
        .expect("build.gradle declares versionName");
    assert_eq!(
        declared,
        super::ANDROID_APK_VERSION,
        "the published download name must match the APK gradle builds"
    );
}

#[tokio::test]
async fn serve_android_apk_returns_installable_attachment() {
    let response = super::serve_android_apk().await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/vnd.android.package-archive")
    );
    let expected = format!("attachment; filename=\"{}\"", super::android_apk_filename());
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONTENT_DISPOSITION)
            .and_then(|v| v.to_str().ok()),
        Some(expected.as_str())
    );
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let expected = include_bytes!("../../../../android/a-serve/dist/a-serve.apk");
    let body = axum::body::to_bytes(response.into_body(), expected.len())
        .await
        .expect("APK body");
    assert_eq!(body.as_ref(), expected, "route must serve the embedded APK");
    assert!(body.starts_with(b"PK\x03\x04"), "APK must be a ZIP archive");
}

#[test]
fn app_entry_paths_cover_browser_normalizations() {
    assert_eq!(super::APP_ENTRY_PATHS, ["/", "/app", "/app/"]);
}

#[tokio::test]
async fn legacy_app_base_redirects_api_requests_to_root() {
    use axum::{
        http::{StatusCode, Uri, header::LOCATION},
        response::IntoResponse as _,
    };

    let uri: Uri = "/app/sessions/demo/turns/stream?follow=1"
        .parse()
        .expect("legacy URI");
    let response = super::redirect_legacy_app_api(uri).await.into_response();
    assert_eq!(response.status(), StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(
        response
            .headers()
            .get(LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some("/sessions/demo/turns/stream?follow=1")
    );

    let uri: Uri = "/app//external.example/path".parse().expect("safe URI");
    let response = super::redirect_legacy_app_api(uri).await.into_response();
    assert_eq!(
        response
            .headers()
            .get(LOCATION)
            .and_then(|v| v.to_str().ok()),
        Some("/external.example/path")
    );
}

#[tokio::test]
async fn serve_app_pwa_assets_define_stable_single_window_identity() {
    use axum::response::IntoResponse as _;
    let manifest = super::serve_app_manifest().await.into_response();
    assert_eq!(manifest.status(), StatusCode::OK);
    assert_eq!(
        manifest
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/manifest+json; charset=utf-8")
    );
    let body = axum::body::to_bytes(manifest.into_body(), 64 * 1024)
        .await
        .expect("manifest body");
    let value: serde_json::Value = serde_json::from_slice(&body).expect("valid manifest");
    assert_eq!(value["id"], "/app");
    assert_eq!(value["start_url"], "/app");
    assert_eq!(value["scope"], "/");
    assert_eq!(value["display"], "standalone");
    assert_eq!(value["launch_handler"]["client_mode"], "navigate-existing");
    assert_eq!(value["icons"][0]["src"], "/app-icon-192.png");
    assert_eq!(value["icons"][0]["sizes"], "192x192");
    assert_eq!(value["icons"][1]["src"], "/app-icon-512.png");
    assert_eq!(value["icons"][1]["sizes"], "512x512");
    assert_eq!(value["icons"][2]["purpose"], "maskable");
    let icon = super::serve_app_icon().await.into_response();
    assert_eq!(icon.status(), StatusCode::OK);
    assert_eq!(
        icon.headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/svg+xml")
    );
    let body = axum::body::to_bytes(icon.into_body(), 64 * 1024)
        .await
        .expect("icon body");
    assert!(body.starts_with(b"<svg"));

    for (response, expected_size) in [
        (super::serve_app_icon_192().await, 192),
        (super::serve_app_icon_512().await, 512),
    ] {
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("image/png")
        );
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .expect("PNG icon body");
        let icon = image::load_from_memory(&body).expect("valid PNG icon");
        assert_eq!(
            (icon.width(), icon.height()),
            (expected_size, expected_size)
        );
    }

    let worker = super::serve_app_service_worker().await.into_response();
    assert_eq!(worker.status(), StatusCode::OK);
    assert_eq!(
        worker
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/javascript; charset=utf-8")
    );
    assert_eq!(
        worker
            .headers()
            .get("service-worker-allowed")
            .and_then(|v| v.to_str().ok()),
        Some("/")
    );
    assert_eq!(
        worker
            .headers()
            .get(axum::http::header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    let body = axum::body::to_bytes(worker.into_body(), 64 * 1024)
        .await
        .expect("service worker body");
    let body = std::str::from_utf8(&body).expect("service worker text");
    assert!(body.contains("respondWith(fetch(event.request))"));
    assert!(!body.contains("caches."));
}

#[tokio::test]
async fn history_total_header_reports_precut_count() {
    use axum::{
        extract::{Path, Query, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    seed_rewind_session(&state, "s1", &["user", "assistant", "user"]);
    let resp = super::read_history(
        State(state),
        HeaderMap::new(),
        Path("s1".to_string()),
        Query(super::HistoryQuery {
            limit: Some(1),
            meta: None,
            role: None,
            count: None,
            conclusion: None,
            user_conclusion: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    // The mobile client maps a tapped bubble to its canonical index as
    // `total - shown.length + bubble_index`, so the header must describe
    // the full session even when the body is a tail cut.
    assert_eq!(
        resp.headers()
            .get("x-history-total")
            .and_then(|v| v.to_str().ok()),
        Some("3")
    );
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let v: Vec<serde_json::Value> = serde_json::from_slice(&body).expect("json");
    assert_eq!(v.len(), 1);
}

#[tokio::test]
async fn history_timestamps_follow_canonical_rows_in_all_views() {
    let state = lifecycle_test_state();
    seed_rewind_session(
        &state,
        "timestamp-history",
        &["user", "assistant", "tool", "user", "assistant"],
    );
    let store = SessionStore::new(&state.history_file);
    let path = store.session_history_file("timestamp-history");
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute("DELETE FROM messages WHERE id = 3", [])
        .unwrap();
    conn.execute("UPDATE messages SET created_at = 1700000100 - id", [])
        .unwrap();
    for (limit, role, count, conclusion, user_conclusion, expected_ids) in [
        (None, None, None, None, None, vec![1, 2, 4, 5]),
        (Some(2), None, None, None, None, vec![4, 5]),
        (None, Some("user"), Some(1), None, None, vec![4]),
        (None, Some("assistant"), None, None, None, vec![2, 5]),
        (None, None, None, Some(1), None, vec![5]),
        (None, None, None, None, Some(1), vec![2]),
        (None, None, None, None, Some(2), vec![5]),
    ] {
        let response = super::read_history(
            State(state.clone()),
            HeaderMap::new(),
            Path("timestamp-history".to_string()),
            Query(HistoryQuery {
                limit,
                meta: None,
                role: role.map(str::to_string),
                count,
                conclusion,
                user_conclusion,
            }),
        )
        .await
        .into_response();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row["message_id"].as_i64().unwrap())
                .collect::<Vec<_>>(),
            expected_ids
        );
        for row in rows {
            let id = row["message_id"].as_i64().unwrap();
            assert_eq!(row["created_at"], 1700000100 - id);
            if role == Some("user") {
                assert_eq!(row["user_ordinal"], 2);
            }
        }
    }
    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

/// Seed a session whose rows exercise every branch of the role/count view:
/// real users, a runtime-synthetic user, a committed side note, an
/// image-bearing user row, and plumbing roles.
fn seed_history_view_session(state: &super::ServeState, id: &str) {
    use crate::ai::history::{Message, append_history_messages, runtime_synthetic_user_message};
    let store = super::SessionStore::new(state.history_file.as_path());
    store.ensure_root_dir().expect("root dir");
    let path = store.session_history_file(id);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("session dir");
    }
    let text = |role: &str, body: &str| Message {
        role: role.to_string(),
        content: serde_json::json!(body),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    let messages = vec![
        text("system", "boot"),
        text("user", "q1"),
        text("assistant", "a1"),
        runtime_synthetic_user_message(serde_json::json!("runtime follow-up")),
        Message {
            role: "user".to_string(),
            content: serde_json::json!([
                {"type": "text", "text": "q2"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,U0VDUkVU"}},
            ]),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        runtime_synthetic_user_message(serde_json::json!(
            "[side-note from=alice ts=1700000000] Live guidance (side-note) from alice: keep going"
        )),
        text("tool", "tool result"),
        text("internal_note", "note"),
        text("assistant", "a2"),
        text("user", "q3"),
    ];
    append_history_messages(&path, &messages).expect("seed messages");
}

/// The pre-window role/count projection: build every matching row, then cut
/// the tail. Serves as the oracle for the bounded-window implementation.
/// Mirrors the legacy dispatch: a request with neither view parameter never
/// reaches this projection and takes the bare path instead, which attaches no
/// navigator fields.
fn legacy_role_count_rows(
    messages: &[crate::ai::history::StoredMessage],
    role: Option<&str>,
    count: Option<usize>,
) -> Vec<serde_json::Value> {
    if role.is_none() && count.is_none() {
        return messages
            .iter()
            .map(|stored| {
                let mut redacted = stored.clone();
                redact_inline_image_data(&mut redacted.message.content);
                super::history::serve_stored_history_message(&redacted).expect("row")
            })
            .collect();
    }
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut user_ordinal = 0usize;
    for (canonical_index, stored) in messages.iter().enumerate() {
        let message = &stored.message;
        let is_real_user = message.role == "user" && !is_runtime_synthetic_user_message(message);
        let is_side_note = crate::ai::history::is_side_note_message(message);
        if is_real_user {
            user_ordinal += 1;
        }
        let role_matches = match role {
            None => true,
            Some("user") => is_real_user,
            Some("questions") => is_real_user || is_side_note,
            Some("assistant") => message.role == "assistant",
            Some("tool") => message.role == "tool",
            Some("system") => message.role == "system" || message.role == "internal_note",
            Some(other) => panic!("invalid history role filter: {other}"),
        };
        if !role_matches {
            continue;
        }
        let mut value = super::history::serve_stored_history_message(stored).expect("row");
        if is_real_user {
            value["user_ordinal"] = serde_json::json!(user_ordinal);
        }
        value["canonical_index"] = serde_json::json!(canonical_index);
        rows.push(value);
    }
    if let Some(count) = count {
        let count = if role == Some("questions") {
            count
        } else {
            count.min(super::history::SERVE_HISTORY_VIEW_COUNT_CAP)
        };
        if rows.len() > count {
            rows.drain(..rows.len() - count);
        }
    }
    for row in &mut rows {
        if let Some(content) = row.get_mut("content") {
            redact_inline_image_data(content);
        }
    }
    rows
}

async fn history_view_response(
    state: &super::ServeState,
    id: &str,
    q: super::HistoryQuery,
) -> (axum::http::StatusCode, Option<String>, String) {
    use axum::{
        extract::{Path, Query, State},
        http::HeaderMap,
        response::IntoResponse,
    };
    let resp = super::read_history(
        State(state.clone()),
        HeaderMap::new(),
        Path(id.to_string()),
        Query(q),
    )
    .await
    .into_response();
    let status = resp.status();
    let total = resp
        .headers()
        .get("x-history-total")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    (
        status,
        total,
        String::from_utf8(body.to_vec()).expect("utf8"),
    )
}

fn history_view_query(
    limit: Option<usize>,
    role: Option<&str>,
    count: Option<usize>,
) -> super::HistoryQuery {
    super::HistoryQuery {
        limit,
        meta: None,
        role: role.map(str::to_string),
        count,
        conclusion: None,
        user_conclusion: None,
    }
}

#[tokio::test]
async fn history_tail_limit_matches_full_read_tail_and_total() {
    use axum::http::StatusCode;
    let state = lifecycle_test_state();
    seed_rewind_session(
        &state,
        "tail-limit",
        &["user", "assistant", "tool", "user", "assistant", "system"],
    );
    // Punch an interior hole so ids and positions diverge.
    let store = SessionStore::new(&state.history_file);
    let path = store.session_history_file("tail-limit");
    rusqlite::Connection::open(&path)
        .unwrap()
        .execute("DELETE FROM messages WHERE id = 3", [])
        .unwrap();

    let (status, total, body) =
        history_view_response(&state, "tail-limit", history_view_query(None, None, None)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(total.as_deref(), Some("5"));
    let full: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    assert_eq!(full.len(), 5);

    // The tail cut used to redact and serialize every row before a
    // `split_off`; the SQL window must return the same rows in the same order,
    // and the header must keep describing the whole session.
    for limit in [0usize, 1, 2, 4, 5, 6, usize::MAX] {
        let (status, header, body) = history_view_response(
            &state,
            "tail-limit",
            history_view_query(Some(limit), None, None),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "limit {limit}");
        assert_eq!(header.as_deref(), Some("5"), "limit {limit}");
        let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
        let start = full.len().saturating_sub(limit);
        assert_eq!(rows, full[start..], "limit {limit}");
    }

    // A missing session is still an empty 200 with a zero total.
    let (status, total, body) = history_view_response(
        &state,
        "missing-session",
        history_view_query(Some(3), None, None),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(total.as_deref(), Some("0"));
    assert_eq!(body, "[]");

    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[tokio::test]
async fn history_tail_transcript_includes_only_the_latest_off_window_prompt() {
    use axum::http::StatusCode;

    let state = lifecycle_test_state();
    let id = "transcript-tail";
    seed_history_view_session(&state, id);
    let store = SessionStore::new(&state.history_file);
    let conn = rusqlite::Connection::open(store.session_history_file(id)).unwrap();
    conn.execute("DELETE FROM messages WHERE id IN (3, 10)", [])
        .unwrap();
    drop(conn);

    let (_, _, body) = history_view_response(&state, id, history_view_query(None, None, None)).await;
    let full: Vec<serde_json::Value> = serde_json::from_str(&body).unwrap();
    assert_eq!(full.len(), 8);
    let mut prompt = full[3].clone();
    assert_eq!(prompt["message_id"], 5, "the database IDs have a hole");
    assert_eq!(prompt["content"][0]["text"], "q2");
    assert_eq!(prompt["content"][1]["type"], "image_url");
    assert!(!prompt["content"].to_string().contains("U0VDUkVU"));
    prompt["canonical_index"] = serde_json::json!(3);

    for limit in [0, 2, 4, 5, 8] {
        let mut query = history_view_query(Some(limit), None, None);
        query.meta = Some("transcript".to_string());
        let (status, total, body) = history_view_response(&state, id, query).await;
        assert_eq!(status, StatusCode::OK, "limit {limit}");
        assert_eq!(total.as_deref(), Some("8"), "limit {limit}");
        let mut expected = full[full.len() - limit..].to_vec();
        if limit == 2 || limit == 4 {
            // The committed side note is also a user row, but does not own the turn.
            expected.insert(0, prompt.clone());
        }
        let rows: Vec<serde_json::Value> = serde_json::from_str(&body).unwrap();
        assert_eq!(rows, expected, "limit {limit}");
    }
    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[tokio::test]
async fn history_role_count_window_matches_legacy_projection() {
    use crate::ai::history::StoredMessage;
    use axum::http::StatusCode;
    let state = lifecycle_test_state();
    seed_history_view_session(&state, "view-window");
    let store = SessionStore::new(&state.history_file);
    let messages: Vec<StoredMessage> = store.read_stored_messages("view-window", 0).expect("rows");
    assert_eq!(messages.len(), 10);

    for (role, count) in [
        (None, None),
        (None, Some(0)),
        (None, Some(1)),
        (None, Some(3)),
        (None, Some(10)),
        // Above the preview cap: every row still fits.
        (None, Some(500)),
        (Some("user"), None),
        (Some("user"), Some(2)),
        (Some("user"), Some(0)),
        (Some("questions"), None),
        (Some("questions"), Some(2)),
        (Some("questions"), Some(1)),
        (Some("assistant"), Some(1)),
        (Some("tool"), None),
        (Some("system"), None),
    ] {
        let (status, total, body) =
            history_view_response(&state, "view-window", history_view_query(None, role, count))
                .await;
        assert_eq!(status, StatusCode::OK, "{role:?} {count:?}");
        assert_eq!(total.as_deref(), Some("10"), "{role:?} {count:?}");
        let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
        assert_eq!(
            rows,
            legacy_role_count_rows(&messages, role, count),
            "{role:?} {count:?}"
        );
    }

    // The navigator's fields: the side note is synthetic (no ordinal) but is a
    // committed question, and the real user keeps its global ordinal.
    let (_, _, body) = history_view_response(
        &state,
        "view-window",
        history_view_query(None, Some("questions"), Some(2)),
    )
    .await;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["canonical_index"], 5);
    assert!(rows[0].get("user_ordinal").is_none());
    assert_eq!(rows[1]["canonical_index"], 9);
    assert_eq!(rows[1]["user_ordinal"], 3);

    // The image-bearing user row is redacted when it survives the cut.
    let (_, _, body) = history_view_response(
        &state,
        "view-window",
        history_view_query(None, Some("user"), Some(2)),
    )
    .await;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["canonical_index"], 4);
    assert_eq!(rows[0]["user_ordinal"], 2);
    assert!(!body.contains("U0VDUkVU"));
    assert!(body.contains("<image data redacted>"));

    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[test]
fn live_done_timestamps_match_persisted_final_answer_and_replay() {
    let state = lifecycle_test_state();
    seed_rewind_session(&state, "timestamp-live", &["user", "assistant"]);
    let store = SessionStore::new(&state.history_file);
    let mut metadata =
        super::history::ServeTurnMetadata::new(store.clone(), "timestamp-live".into());
    assert!(
        metadata.done_event().data.is_empty(),
        "no new rows must not borrow the old answer time"
    );
    let mut early = ServeSse::new("thinking_start", "");
    metadata.decorate_input_event(&mut early);
    assert!(
        early.data.is_empty(),
        "live input metadata must not borrow an older user timestamp"
    );
    let path = store.session_history_file("timestamp-live");
    let message = |role: &str, text: &str| crate::ai::history::Message {
        role: role.into(),
        content: serde_json::json!(text),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    crate::ai::history::append_history_messages(
        &path,
        &[
            message("user", "user says hi"),
            message("assistant", "assistant says hi"),
        ],
    )
    .unwrap();
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute("UPDATE messages SET created_at = 1700000000 + id", [])
        .unwrap();
    let mut raw = ServeSse::new("subagent_progress", r#"{"text": "raw legacy progress"}"#);
    metadata.decorate_input_event(&mut raw);
    assert_eq!(raw.data, r#"{"text": "raw legacy progress"}"#);
    let (tx, mut rx) = mpsc::channel(8);
    let tx = TurnEventSink::new(Arc::new(SessionEventLog::default()), tx);
    let done = AtomicBool::new(false);
    let timing = super::TurnSendTiming::default();
    let t0 = std::time::Instant::now();
    super::forward_live_event(
        ServeLiveEvent::ThinkingStart,
        &done,
        &tx,
        &timing,
        t0,
        None,
        Some(&mut metadata),
    );
    super::forward_live_event(
        ServeLiveEvent::Replace("assistant says hi".into()),
        &done,
        &tx,
        &timing,
        t0,
        None,
        Some(&mut metadata),
    );
    super::forward_live_event(
        ServeLiveEvent::OutputComplete,
        &done,
        &tx,
        &timing,
        t0,
        None,
        Some(&mut metadata),
    );
    super::forward_live_event(
        ServeLiveEvent::OutputComplete,
        &done,
        &tx,
        &timing,
        t0,
        None,
        Some(&mut metadata),
    );
    let input = rx.try_recv().unwrap().unwrap();
    assert_eq!(input.kind, "thinking_start");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&input.data).unwrap(),
        serde_json::json!({"user_message": {"message_id": 3, "created_at": 1700000003}})
    );
    let replacement = rx.try_recv().unwrap().unwrap();
    assert_eq!(replacement.kind, "replace");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&replacement.data).unwrap(),
        serde_json::json!({"text": "assistant says hi"})
    );
    let terminal = rx.try_recv().unwrap().unwrap();
    assert_eq!(terminal.kind, "done");
    assert_eq!(terminal.user_message_id, Some(3));
    let payload: serde_json::Value = serde_json::from_str(&terminal.data).unwrap();
    assert_eq!(
        payload,
        serde_json::json!({"message_id": 4, "created_at": 1700000004, "user_message": {"message_id": 3, "created_at": 1700000003}})
    );
    assert!(rx.try_recv().is_err(), "OutputComplete remains idempotent");
    let log = state.events.begin("timestamp-live");
    log.publish(&terminal.kind, &terminal.data);
    let (events, _, _, _) = state.events.snapshot("timestamp-live", 0).unwrap();
    assert_eq!(events[0].data, terminal.data);
    metadata.record_committed_answer(r#"{"text":"unpersisted answer"}"#);
    let unmatched: serde_json::Value = serde_json::from_str(&metadata.done_event().data).unwrap();
    assert!(unmatched.get("created_at").is_none());
    crate::ai::history::append_history_messages(&path, &[message("user", "unanswered")]).unwrap();
    metadata.record_committed_answer(r#"{"text":"assistant says hi"}"#);
    let unanswered: serde_json::Value = serde_json::from_str(&metadata.done_event().data).unwrap();
    assert!(
        unanswered.get("created_at").is_none(),
        "a later unanswered input cannot reuse a prior conclusion"
    );
    let missing = crate::ai::history::StoredMessage {
        message: message("assistant", "answer"),
        message_id: 9,
        created_at: None,
        proxy_activity: Vec::new(),
        proxy_activity_offsets: None,
        proxy_input_message_id: None,
    };
    assert!(
        super::history::serve_stored_history_message(&missing)
            .unwrap()
            .get("created_at")
            .is_none()
    );
    assert!(
        super::history::serve_done_metadata(&[missing], Some("answer"))
            .get("created_at")
            .is_none()
    );
    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[test]
fn input_committed_frame_confirms_the_persisted_prompt_before_model_output() {
    use crate::ai::background::ServeLiveKind;

    let state = lifecycle_test_state();
    let id = "input-committed-live";
    seed_rewind_session(&state, id, &["user", "assistant"]);
    let store = SessionStore::new(&state.history_file);
    let mut metadata = super::history::ServeTurnMetadata::new(store.clone(), id.into());
    let message = |role: &str, text: &str| crate::ai::history::Message {
        role: role.into(),
        content: serde_json::json!(text),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    crate::ai::history::append_history_messages(
        &store.session_history_file(id),
        &[message("user", "persisted prompt")],
    )
    .unwrap();

    let log = state.events.begin(id);
    let (client, mut live) = mpsc::channel(8);
    let tx = TurnEventSink::new(Arc::clone(&log), client);
    let wire = test_frame(ServeLiveKind::InputCommitted, b"");
    let mut decoder = ServeFrameDecoder::default();
    let events = decoder.push(&wire);
    assert_eq!(events, [ServeLiveEvent::InputCommitted]);
    for event in events {
        forward_live_event(
            event,
            &AtomicBool::new(false),
            &tx,
            &TurnSendTiming::default(),
            std::time::Instant::now(),
            None,
            Some(&mut metadata),
        );
    }
    let event = live.try_recv().unwrap().unwrap();
    assert_eq!(event.kind, "input_committed");
    let payload: serde_json::Value = serde_json::from_str(&event.data).unwrap();
    assert_eq!(payload["user_message"]["message_id"], 3);
    assert_eq!(log.user_message_id(), Some(3));

    forward_live_event(
        ServeLiveEvent::ThinkingStart,
        &AtomicBool::new(false),
        &tx,
        &TurnSendTiming::default(),
        std::time::Instant::now(),
        None,
        Some(&mut metadata),
    );
    let thinking = live.try_recv().unwrap().unwrap();
    assert_eq!(thinking.kind, "thinking_start");
    assert!(thinking.data.is_empty(), "the identity is reported once");

    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[tokio::test]
async fn history_redacts_inline_image_payloads() {
    use crate::ai::history::{Message, append_history_messages};
    use axum::{
        extract::{Path, Query, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let store = super::SessionStore::new(state.history_file.as_path());
    store.ensure_root_dir().expect("root dir");
    let path = store.session_history_file("s1");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("session dir");
    }
    let secret_payload = "SGVhcnQgb2YgZ29sZA==".repeat(200);
    let messages = vec![Message {
        role: "user".to_string(),
        content: serde_json::json!([
            {"type": "text", "text": "look at this"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{secret_payload}")}},
            {"kind": "image", "url": format!("data:image/jpeg;base64,{secret_payload}")},
        ]),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];
    append_history_messages(&path, &messages).expect("seed messages");

    let resp = super::read_history(
        State(state),
        HeaderMap::new(),
        Path("s1".to_string()),
        Query(super::HistoryQuery {
            limit: None,
            meta: None,
            role: None,
            count: None,
            conclusion: None,
            user_conclusion: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let body = String::from_utf8(body.to_vec()).expect("utf8");
    // Text survives verbatim; the base64 payload never leaves the server.
    assert!(body.contains("look at this"));
    assert!(!body.contains(&secret_payload));
    assert!(body.contains("data:image/png;base64,<image data redacted>"));
    assert!(body.contains("data:image/jpeg;base64,<image data redacted>"));
    // The block shape and message count stay intact so rewind indices hold.
    let v: Vec<serde_json::Value> = serde_json::from_str(&body).expect("json");
    assert_eq!(v.len(), 1);
    assert_eq!(v[0]["role"], "user");
    assert_eq!(v[0]["content"].as_array().map(Vec::len), Some(3));
}

#[tokio::test]
async fn history_roles_shape_omits_content() {
    use crate::ai::history::{Message, append_history_messages, runtime_synthetic_user_message};
    use axum::{
        extract::{Path, Query, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let store = super::SessionStore::new(state.history_file.as_path());
    store.ensure_root_dir().expect("root dir");
    let path = store.session_history_file("s1");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("session dir");
    }
    let secret_payload = "U2VjcmV0IGltYWdlIGJ5dGVz".repeat(100);
    let messages = vec![
        Message {
            role: "user".to_string(),
            content: serde_json::json!([
                {"type": "text", "text": "look at this"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{secret_payload}")}},
            ]),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "assistant".to_string(),
            content: serde_json::json!("a long answer ".repeat(50)),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        runtime_synthetic_user_message(serde_json::json!("runtime follow-up")),
    ];
    append_history_messages(&path, &messages).expect("seed messages");

    let resp = super::read_history(
        State(state),
        HeaderMap::new(),
        Path("s1".to_string()),
        Query(super::HistoryQuery {
            limit: None,
            meta: Some("roles".to_string()),
            role: None,
            count: None,
            conclusion: None,
            user_conclusion: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-history-total")
            .and_then(|v| v.to_str().ok()),
        Some("3")
    );
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let body = String::from_utf8(body.to_vec()).expect("utf8");
    // Roles only: neither the message text nor the base64 payload leaves
    // the server.
    let roles: Vec<String> = serde_json::from_str(&body).expect("role array");
    assert_eq!(
        roles,
        vec![
            "user".to_string(),
            "assistant".to_string(),
            "runtime_synthetic_user".to_string(),
        ]
    );
    assert!(!body.contains("look at this"));
    assert!(!body.contains(&secret_payload));
}

#[tokio::test]
async fn history_role_count_filters_and_attaches_ordinals() {
    use crate::ai::history::{Message, append_history_messages};
    use axum::{
        extract::{Path, Query, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let store = super::SessionStore::new(state.history_file.as_path());
    store.ensure_root_dir().expect("root dir");
    let path = store.session_history_file("s1");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("session dir");
    }
    let messages = vec![
        Message {
            role: "system".to_string(),
            content: serde_json::json!("boot"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".to_string(),
            content: serde_json::json!("q1"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "assistant".to_string(),
            content: serde_json::json!("a1"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".to_string(),
            content: serde_json::json!([
                {"type": "text", "text": "q2"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,U0VDUkVU"}},
            ]),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "tool".to_string(),
            content: serde_json::json!("tool result"),
            tool_calls: None,
            tool_call_id: Some("c1".to_string()),
            reasoning_content: None,
        },
        Message {
            role: "assistant".to_string(),
            content: serde_json::json!("a2"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "internal_note".to_string(),
            content: serde_json::json!("note"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        Message {
            role: "user".to_string(),
            content: serde_json::json!("q3"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    ];
    append_history_messages(&path, &messages).expect("seed messages");

    let call = |q: super::HistoryQuery| {
        let state = state.clone();
        async move {
            let resp = super::read_history(
                State(state),
                HeaderMap::new(),
                Path("s1".to_string()),
                Query(q),
            )
            .await
            .into_response();
            let status = resp.status();
            let total = resp
                .headers()
                .get("x-history-total")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                .await
                .expect("body");
            let body = String::from_utf8(body.to_vec()).expect("utf8");
            (status, total, body)
        }
    };

    // role=user&count=2: only the last two user rows, with their global
    // ordinals, and the image payload redacted in the returned row.
    let (status, total, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: Some("user".to_string()),
        count: Some(2),
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(total.as_deref(), Some("8"));
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["role"], "user");
    assert_eq!(rows[0]["user_ordinal"], 2);
    assert_eq!(rows[1]["role"], "user");
    assert_eq!(rows[1]["user_ordinal"], 3);
    let serialized = serde_json::to_string(&rows).expect("serialize rows");
    assert!(!serialized.contains("U0VDUkVU"));
    assert!(serialized.contains("<image data redacted>"));

    // role=all&count=3: bounded tail across roles keeps global ordinals.
    let (_, _, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: None,
        count: Some(3),
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    let roles: Vec<String> = rows
        .iter()
        .map(|r| r["role"].as_str().unwrap_or("").to_string())
        .collect();
    assert_eq!(roles, vec!["assistant", "internal_note", "user"]);
    assert_eq!(rows[2]["user_ordinal"], 3);

    // role=system also covers internal_note rows.
    let (_, _, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: Some("system".to_string()),
        count: Some(10),
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    let roles: Vec<String> = rows
        .iter()
        .map(|r| r["role"].as_str().unwrap_or("").to_string())
        .collect();
    assert_eq!(roles, vec!["system", "internal_note"]);

    // Unknown role value is a client error, not a silent full dump.
    let (status, _, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: Some("bogus".to_string()),
        count: None,
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("invalid history role filter: bogus"));

    // Every committed side note is reachable beyond the preview count cap.
    // Other synthetic users never become navigator entries or user ordinals.
    let mut notes: Vec<_> = (0..121)
        .map(|i| {
            crate::ai::history::runtime_synthetic_user_message(serde_json::json!(format!(
                "[side-note from=user ts=1700000000] Live guidance (side-note) from user\n\nguidance {i}"
            )))
        })
        .collect();
    notes[0].content = serde_json::json!([
        {"type": "text", "text": notes[0].content.as_str().expect("note text")},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,U0VDUkVU"}},
    ]);
    notes.push(crate::ai::history::runtime_synthetic_user_message(
        serde_json::json!("hidden handoff"),
    ));
    append_history_messages(&path, &notes).expect("seed side notes");
    let (status, total, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: Some("questions".to_string()),
        count: Some(200),
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(total.as_deref(), Some("130"));
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("navigator rows");
    assert_eq!(rows.len(), 124);
    assert_eq!(rows[0]["canonical_index"], 1);
    assert_eq!(rows[1]["canonical_index"], 3);
    assert_eq!(rows[2]["canonical_index"], 7);
    assert_eq!(rows[2]["user_ordinal"], 3);
    for (i, row) in rows[3..].iter().enumerate() {
        assert_eq!(row["canonical_index"], i + 8);
        assert!(row.get("user_ordinal").is_none());
        assert_eq!(row["reasoning_content"], "runtime-origin:synthetic-user:v1");
    }
    assert!(!body.contains("hidden handoff"));
    assert!(!body.contains("U0VDUkVU"));

    let (_, _, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: Some("questions".to_string()),
        count: Some(2),
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("navigator tail");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["canonical_index"], 127);
    assert_eq!(rows[1]["canonical_index"], 128);

    let (_, _, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: Some("user".to_string()),
        count: Some(200),
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("real users");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[2]["user_ordinal"], 3);

    let (_, _, body) = call(super::HistoryQuery {
        limit: None,
        meta: Some("roles".to_string()),
        role: None,
        count: None,
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    let roles: Vec<String> = serde_json::from_str(&body).expect("roles");
    assert_eq!(roles.len(), 130);
    assert_eq!(roles[7], "user");
    assert!(
        roles[8..]
            .iter()
            .all(|role| role == "runtime_synthetic_user")
    );

    let (_, _, body) = call(super::HistoryQuery {
        limit: None,
        meta: None,
        role: None,
        count: Some(200),
        conclusion: None,
        user_conclusion: None,
    })
    .await;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("preview tail");
    assert_eq!(rows.len(), 100, "preview consumers keep their count cap");
}

#[tokio::test]
async fn history_conclusion_back_selects_and_errors() {
    use crate::ai::history::{Message, append_history_messages, runtime_synthetic_user_message};
    use crate::ai::types::{FunctionCall, ToolCall};
    use axum::{
        extract::{Path, Query, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let state = lifecycle_test_state();
    let store = super::SessionStore::new(state.history_file.as_path());
    store.ensure_root_dir().expect("root dir");
    let path = store.session_history_file("s1");
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("session dir");
    }
    let tool_only = Message {
        role: "assistant".to_string(),
        content: serde_json::json!("thinking about a patch"),
        tool_calls: Some(vec![ToolCall {
            id: "c1".to_string(),
            tool_type: "apply_patch".to_string(),
            function: FunctionCall {
                name: "apply_patch".to_string(),
                arguments: "{}".to_string(),
            },
        }]),
        tool_call_id: None,
        reasoning_content: None,
    };
    let assistant = |text: &str| Message {
        role: "assistant".to_string(),
        content: serde_json::json!(text),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    let user = |text: &str| Message {
        role: "user".to_string(),
        content: serde_json::json!(text),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    let messages = vec![
        user("q0"),
        tool_only,
        user("q1"),
        assistant(""),
        user("q2"),
        runtime_synthetic_user_message(serde_json::json!("runtime follow-up")),
        assistant("conclusion 1"),
        user("q3"),
        assistant("conclusion 2"),
    ];
    append_history_messages(&path, &messages).expect("seed messages");

    let call = |conclusion: Option<usize>, user_conclusion: Option<usize>| {
        let state = state.clone();
        async move {
            let resp = super::read_history(
                State(state),
                HeaderMap::new(),
                Path("s1".to_string()),
                Query(super::HistoryQuery {
                    limit: None,
                    meta: None,
                    role: None,
                    count: None,
                    conclusion,
                    user_conclusion,
                }),
            )
            .await
            .into_response();
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                .await
                .expect("body");
            let body = String::from_utf8(body.to_vec()).expect("utf8");
            (status, body)
        }
    };

    let (status, body) = call(Some(1), None).await;
    assert_eq!(status, StatusCode::OK);
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["content"], "conclusion 2");

    let (status, body) = call(Some(2), None).await;
    assert_eq!(status, StatusCode::OK);
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    assert_eq!(rows[0]["content"], "conclusion 1");

    // The tool-call-only and empty assistant rows are not conclusions.
    let (status, body) = call(Some(3), None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body.contains("Only 2 assistant message(s) in history."),
        "{body}"
    );

    let (status, body) = call(Some(0), None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("invalid /history last argument: 0"), "{body}");

    let (status, body) = call(None, Some(3)).await;
    assert_eq!(status, StatusCode::OK);
    let rows: Vec<serde_json::Value> = serde_json::from_str(&body).expect("rows");
    assert_eq!(rows[0]["content"], "conclusion 1");

    let (status, body) = call(None, Some(2)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("No assistant conclusion found for user message u2"));

    let (status, body) = call(None, Some(5)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body.contains("User message u5 was not found"));
}

#[tokio::test]
async fn server_info_reports_runtime_labels() {
    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let resp = super::server_info(State(lifecycle_test_state()), HeaderMap::new())
        .await
        .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let info: serde_json::Value = serde_json::from_slice(&body).expect("json");
    for key in [
        "model",
        "model_label",
        "agent",
        "reasoning_effort",
        "version",
    ] {
        assert!(
            info.get(key).and_then(|v| v.as_str()).is_some(),
            "missing {key}"
        );
    }
    for key in ["models", "agents", "efforts"] {
        assert!(
            info.get(key).and_then(|v| v.as_array()).is_some(),
            "missing {key}"
        );
    }
    assert_eq!(
        info["efforts"],
        serde_json::json!(["minimal", "low", "medium", "high", "xhigh", "max", "off"])
    );
    assert!(
        info["models"]
            .as_array()
            .is_some_and(|options| !options.is_empty()
                && options
                    .iter()
                    .all(|o| o.get("id").and_then(|v| v.as_str()).is_some()
                        && o.get("label").and_then(|v| v.as_str()).is_some())),
        "model options need id + label"
    );
    assert_eq!(info["agent"], "build");
    assert!(!info["version"].as_str().unwrap_or_default().is_empty());
}

#[test]
fn subagent_model_names_come_from_the_traecli_backend() {
    use crate::ai::tools::task_tools::{
        BackendId, backend_model_names, with_traecli_model_names_for_test,
    };
    let names = with_traecli_model_names_for_test(
        vec!["alpha-model".to_string(), "beta-model".to_string()],
        || backend_model_names(BackendId::TRAECLI),
    );
    assert_eq!(names, ["alpha-model", "beta-model"]);
}

#[cfg(unix)]
#[tokio::test]
async fn subagent_models_endpoint_defaults_to_traecli_and_caches_each_backend() {
    use serde_json::json;
    use std::os::unix::fs::PermissionsExt;

    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let state = lifecycle_test_state();
    let root = state.history_file.parent().unwrap();
    std::fs::create_dir_all(root).unwrap();
    let binary = root.join("backend-model-fixture");
    std::fs::write(
        &binary,
        r#"#!/bin/sh
set -eu
printf '%s\n' "$1" >> "$(dirname "$0")/calls"
case "$1" in
  models) printf 'traecli-model\n' ;;
  app-server)
    read -r request
    printf '%s\n' '{"id":0,"result":{}}'
    read -r request
    read -r request
    printf '%s\n' '{"id":1,"result":{"data":[{"model":"codex-model"}],"nextCursor":null}}'
    ;;
  *) exit 1 ;;
esac
"#,
    )
    .unwrap();
    std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700)).unwrap();
    struct RestoreBinaries([(&'static str, Option<std::ffi::OsString>); 2]);
    impl Drop for RestoreBinaries {
        fn drop(&mut self) {
            for (key, value) in &self.0 {
                // The fixture holds ENV_LOCK through restoration.
                unsafe {
                    if let Some(value) = value {
                        std::env::set_var(key, value);
                    } else {
                        std::env::remove_var(key);
                    }
                }
            }
        }
    }
    let _restore = RestoreBinaries(["TRAECLI_BIN", "CODEX_BIN"].map(|key| {
        let previous = std::env::var_os(key);
        // Both backends intentionally share one executable path to test cache isolation.
        unsafe {
            std::env::set_var(key, &binary);
        }
        (key, previous)
    }));
    let app = Router::new()
        .route("/subagent-models", get(subagent_models))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/subagent-models", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = reqwest::Client::new();
    for (query, status, body) in [
        ("", StatusCode::OK, json!({"models": ["traecli-model"]})),
        (
            "?backend=codex",
            StatusCode::OK,
            json!({"models": ["codex-model"]}),
        ),
        (
            "?backend=traecli",
            StatusCode::OK,
            json!({"models": ["traecli-model"]}),
        ),
        (
            "?backend=codex",
            StatusCode::OK,
            json!({"models": ["codex-model"]}),
        ),
        (
            "?backend=unknown",
            StatusCode::BAD_REQUEST,
            json!({"error": "Unknown subagent backend 'unknown'."}),
        ),
    ] {
        let response = client.get(format!("{url}{query}")).send().await.unwrap();
        assert_eq!(response.status(), status);
        assert_eq!(response.json::<serde_json::Value>().await.unwrap(), body);
    }
    assert_eq!(
        std::fs::read_to_string(root.join("calls")).unwrap(),
        "models\napp-server\n"
    );
    server.abort();
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn plugins_endpoint_serializes_installed_plugin_names() {
    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let resp = super::list_plugins(State(lifecycle_test_state()), HeaderMap::new())
        .await
        .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("body");
    let payload: serde_json::Value = serde_json::from_slice(&body).expect("json");
    // The installed set depends on the host, so only the shape is fixed: the
    // web client drops anything that is not a non-empty name.
    let names = payload
        .get("plugins")
        .and_then(|value| value.as_array())
        .unwrap_or_else(|| panic!("missing plugins array: {payload}"));
    assert!(
        names
            .iter()
            .all(|name| name.as_str().is_some_and(|name| !name.is_empty())),
        "plugin names must be non-empty strings: {payload}"
    );
}

/// POST one `/plugin` line to the handler and return `(status, json)`.
async fn run_plugin_command(command: &str) -> (StatusCode, serde_json::Value) {
    let request =
        serde_json::from_value(serde_json::json!({ "command": command })).expect("plugin request");
    let response = super::post_plugin_command(
        State(lifecycle_test_state()),
        HeaderMap::new(),
        Json(request),
    )
    .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("plugin body");
    (status, serde_json::from_slice(&body).expect("plugin json"))
}

#[tokio::test]
async fn plugin_command_endpoint_runs_read_only_subcommands() {
    // `help`, `list`, usage prompts, and a rejected name never mutate the host
    // plugin store, so the handler can run against the real config.
    let (status, help) = run_plugin_command("/plugin help").await;
    assert_eq!(status, StatusCode::OK);
    let stdout = help["stdout"].as_str().expect("stdout is a string");
    assert!(stdout.starts_with("Plugin commands:\n"), "{stdout}");
    assert!(stdout.contains("  /plugin install <source> [name]"));
    assert_eq!(help["stderr"], "");

    // Either prefix reaches the same executor.
    for command in ["/plugin help", ":plugin help"] {
        let (status, body) = run_plugin_command(command).await;
        assert_eq!(status, StatusCode::OK, "{command}");
        assert_eq!(body["stdout"], help["stdout"], "{command}");
    }

    let (status, list) = run_plugin_command("/plugin list").await;
    assert_eq!(status, StatusCode::OK);
    // The installed set depends on the host; only the shape is fixed.
    assert!(list["stdout"].is_string());
    assert_eq!(list["stderr"], "");

    let (status, usage) = run_plugin_command("/plugin remove").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(usage["stdout"], "Usage: /plugin remove <name>\n");

    // A subcommand failure is reported on stderr with the same 200 the `/cd`
    // endpoint uses, so the client renders the message instead of a blank.
    let (status, rejected) = run_plugin_command("/plugin remove ../escape").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rejected["stdout"], "");
    assert!(
        rejected["stderr"]
            .as_str()
            .is_some_and(|text| text.contains("invalid plugin name")),
        "{rejected}"
    );
}

#[tokio::test]
async fn plugin_command_endpoint_rejects_malformed_requests() {
    for command in [
        "plain prompt",
        "/plug list",
        "/pluginx list",
        "/plugins list",
        ":plugins help",
        "",
    ] {
        let (status, body) = run_plugin_command(command).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{command:?}");
        assert_eq!(body["error"], "not a /plugin command", "{command:?}");
    }
    let oversized = format!("/plugin install {}", "a".repeat(8192));
    let (status, body) = run_plugin_command(&oversized).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "oversized plugin command");
}

/// A guard that points `HOME` at a fresh temporary directory for the plugin
/// store and restores the previous value on drop. Hold `ENV_LOCK` for its
/// whole lifetime: `HOME` is process-global.
struct IsolatedPluginHome {
    home: PathBuf,
    previous: Option<String>,
}

impl IsolatedPluginHome {
    fn new() -> Self {
        let home = std::env::temp_dir().join(format!(
            "a-serve-plugin-home-{}-{}",
            std::process::id(),
            Uuid::new_v4()
        ));
        std::fs::create_dir_all(&home).expect("create isolated home");
        let previous = std::env::var("HOME").ok();
        // SAFETY: the caller holds `ENV_LOCK`, which serializes env mutation.
        unsafe { std::env::set_var("HOME", &home) };
        // The config cache may still hold the real `~/.configW`, whose
        // `ai.plugins.dir` would override the default under the isolated home.
        configw::refresh();
        Self { home, previous }
    }
}

impl Drop for IsolatedPluginHome {
    fn drop(&mut self) {
        // SAFETY: the caller still holds `ENV_LOCK`.
        unsafe {
            match &self.previous {
                Some(previous) => std::env::set_var("HOME", previous),
                None => std::env::remove_var("HOME"),
            }
        }
        configw::refresh();
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

#[tokio::test]
async fn plugin_command_endpoint_roundtrips_an_isolated_plugin_store() {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let isolated = IsolatedPluginHome::new();
    let plugins_root = crate::ai::plugins::plugins_dir();
    assert!(
        plugins_root.starts_with(&isolated.home),
        "plugin store must sit under the isolated home: {}",
        plugins_root.display()
    );

    let (status, empty) = run_plugin_command("/plugin list").await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        empty["stdout"]
            .as_str()
            .is_some_and(|text| text.starts_with("No plugins installed.")),
        "{empty}"
    );

    // A local directory source installs without the network.
    let source = isolated.home.join("source/demo");
    std::fs::create_dir_all(source.join("skills")).expect("create source");
    std::fs::write(
        source.join("plugin.json"),
        r#"{"name":"demo","version":"1.2.3","description":"demo plugin"}"#,
    )
    .expect("write manifest");
    std::fs::write(
        source.join("skills/SKILL.md"),
        "---\nname: demo-skill\ndescription: demo\n---\n",
    )
    .expect("write skill");

    let (status, installed) =
        run_plugin_command(&format!("/plugin install {}", source.display())).await;
    assert_eq!(status, StatusCode::OK, "{installed}");
    assert!(
        installed["stdout"]
            .as_str()
            .is_some_and(|text| text.starts_with("Installed plugin `demo` at ")),
        "{installed}"
    );
    assert_eq!(installed["stderr"], "");

    let (status, listed) = run_plugin_command("/plugin list").await;
    assert_eq!(status, StatusCode::OK);
    let stdout = listed["stdout"].as_str().expect("list stdout");
    assert!(stdout.contains("demo 1.2.3 [enabled]"), "{stdout}");
    assert!(stdout.contains("  demo plugin"), "{stdout}");
    assert!(stdout.contains("skills="), "{stdout}");

    let (status, info) = run_plugin_command("/plugin info demo").await;
    assert_eq!(status, StatusCode::OK);
    let stdout = info["stdout"].as_str().expect("info stdout");
    assert!(stdout.contains("name: demo\n"));
    assert!(stdout.contains("version: 1.2.3\n"));
    assert!(stdout.contains("enabled: true\n"));

    let (status, disabled) = run_plugin_command("/plugin disable demo").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(disabled["stdout"], "Disabled plugin `demo`.\n");
    let (_, listed) = run_plugin_command("/plugin list").await;
    assert!(
        listed["stdout"]
            .as_str()
            .is_some_and(|text| text.contains("demo 1.2.3 [disabled]")),
        "{listed}"
    );

    let (status, enabled) = run_plugin_command("/plugin enable demo").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(enabled["stdout"], "Enabled plugin `demo`.\n");

    // Installing twice fails on stderr without touching the first copy.
    let (status, again) =
        run_plugin_command(&format!("/plugin install {}", source.display())).await;
    assert_eq!(status, StatusCode::OK);
    assert!(again["stdout"].as_str().is_some_and(str::is_empty));
    assert!(
        again["stderr"]
            .as_str()
            .is_some_and(|text| text.contains("already installed")),
        "{again}"
    );

    let (status, removed) = run_plugin_command("/plugin remove demo").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(removed["stdout"], "Removed plugin `demo`.\n");
    let (_, gone) = run_plugin_command("/plugin info demo").await;
    assert_eq!(gone["stdout"], "Plugin `demo` is not installed.\n");
}

fn turn_req(model: Option<&str>, agent: Option<&str>, reasoning_effort: Option<&str>) -> TurnReq {
    TurnReq {
        prompt: "hi".to_string(),
        title_seed: None,
        model: model.map(str::to_string),
        agent: agent.map(str::to_string),
        reasoning_effort: reasoning_effort.map(str::to_string),
        images: Vec::new(),
        confirm: None,
        skills: Vec::new(),
        cols: None,
    }
}

#[test]
fn turn_title_seed_separates_child_input_at_endpoint_seam() {
    let prompt = "/task 3 fix login\n  preserve indentation  ";
    for (seed, expected) in [
        (None, SessionTitleSeed::Legacy(Some(prompt.to_string()))),
        (
            Some(serde_json::Value::Null),
            SessionTitleSeed::Legacy(Some(prompt.to_string())),
        ),
        (Some(serde_json::json!("")), SessionTitleSeed::Disabled),
        (
            Some(serde_json::json!(" \n\t ")),
            SessionTitleSeed::Disabled,
        ),
        (
            Some(serde_json::json!("  fix login\n  second line  ")),
            SessionTitleSeed::Explicit("fix login\n  second line".to_string()),
        ),
    ] {
        let mut body = serde_json::json!({"prompt": prompt, "skills": ["code-review"]});
        if let Some(seed) = seed {
            body["title_seed"] = seed;
        }
        let req: TurnReq = serde_json::from_value(body).expect("turn request");
        // Both turn endpoints resolve this seed before changing the child prompt.
        assert_eq!(super::turn_title_seed(&req), expected);
        assert_eq!(req.prompt, prompt);
        let overrides = turn_overrides(&req).expect("valid overrides");
        assert_eq!(
            super::apply_turn_skills_prefix(&req.prompt, &overrides.skills),
            format!("@skills:code-review {prompt}"),
        );
    }
}

#[test]
fn turn_title_seed_child_environment_preserves_three_states() {
    for (seed, expected) in [
        (SessionTitleSeed::Legacy(Some("/audit".to_string())), None),
        (SessionTitleSeed::Disabled, Some("")),
        (
            SessionTitleSeed::Explicit("Login recovery".to_string()),
            Some("Login recovery"),
        ),
    ] {
        let mut cmd = std::process::Command::new("a");
        cmd.env(super::SERVE_TITLE_SEED_ENV, "stale question");
        cmd.env(super::SERVE_TITLE_SESSION_ENV, "stale-session");
        super::push_turn_args(
            &mut cmd,
            "s1",
            "/audit -f",
            &super::TurnOverrides::default(),
        );
        super::apply_title_seed_env(&mut cmd, "s1", &seed);
        let value = cmd
            .get_envs()
            .find(|(key, _)| *key == super::SERVE_TITLE_SEED_ENV)
            .expect("title policy environment entry")
            .1;
        assert_eq!(value.and_then(std::ffi::OsStr::to_str), expected);
        let owner = cmd
            .get_envs()
            .find(|(key, _)| *key == super::SERVE_TITLE_SESSION_ENV)
            .expect("title policy session entry")
            .1;
        assert_eq!(
            owner.and_then(std::ffi::OsStr::to_str),
            expected.map(|_| "s1")
        );
        assert_eq!(cmd.get_args().last().unwrap(), "/audit -f");
    }
}

#[test]
fn turn_overrides_default_to_absent() {
    let overrides = turn_overrides(&turn_req(None, None, None)).expect("valid");
    assert_eq!(overrides.model, None);
    assert_eq!(overrides.agent, None);
    assert_eq!(overrides.reasoning_effort, None);
    // Empty/blank strings also mean "server default", never a flag.
    let overrides = turn_overrides(&turn_req(Some("  "), Some(""), Some(""))).expect("valid");
    assert_eq!(overrides.model, None);
    assert_eq!(overrides.agent, None);
    assert_eq!(overrides.reasoning_effort, None);
}

#[test]
fn turn_overrides_normalize_and_reject() {
    let overrides =
        turn_overrides(&turn_req(Some(" foo "), Some("build"), Some("LOW"))).expect("valid");
    assert_eq!(overrides.model.as_deref(), Some("foo"));
    assert_eq!(overrides.agent.as_deref(), Some("build"));
    assert_eq!(overrides.reasoning_effort.as_deref(), Some("low"));
    assert!(turn_overrides(&turn_req(Some("--evil"), None, None)).is_err());
    assert!(turn_overrides(&turn_req(None, Some("-x"), None)).is_err());
    assert!(turn_overrides(&turn_req(None, None, Some("ultra"))).is_err());
    let long = "m".repeat(super::MAX_TURN_OVERRIDE_CHARS + 1);
    assert!(turn_overrides(&turn_req(Some(&long), None, None)).is_err());
}

#[test]
fn turn_term_cols_keeps_only_usable_widths() {
    // A client that reports no width keeps the server-side default.
    assert_eq!(turn_term_cols(&turn_req(None, None, None)), None);

    let mut req = turn_req(None, None, None);
    req.cols = Some(120);
    assert_eq!(turn_term_cols(&req), Some(120));

    // Widths that cannot hold a readable row are ignored instead of
    // collapsing the child's rows.
    for unusable in [0, 1, 19] {
        req.cols = Some(unusable);
        assert_eq!(turn_term_cols(&req), None, "width {unusable}");
    }

    // A width above the sanity bound is clamped, so an ultra-wide terminal
    // still gets a wide layout instead of the narrow default.
    req.cols = Some(5000);
    assert_eq!(turn_term_cols(&req), Some(super::MAX_TURN_TERM_COLS));
}

#[test]
fn turn_child_env_carries_only_the_reported_width() {
    // A turn that reported no width must not inherit a stale one from the
    // daemon's environment: the child would lay its rows out for a screen
    // nobody is looking at.
    let mut cmd = std::process::Command::new("true");
    super::apply_term_cols_env(&mut cmd, None);
    let cleared = cmd
        .get_envs()
        .any(|(key, value)| value.is_none() && key == crate::ai::background::SERVE_TERM_COLS_ENV);
    assert!(
        cleared,
        "the width variable must be cleared for a turn that reported none"
    );

    let mut cmd = std::process::Command::new("true");
    super::apply_term_cols_env(&mut cmd, Some(120));
    let reported = cmd.get_envs().any(|(key, value)| {
        key == crate::ai::background::SERVE_TERM_COLS_ENV
            && value.is_some_and(|value| value == "120")
    });
    assert!(reported, "the reported width must reach the child");
}

#[test]
fn turn_req_ignores_a_malformed_width() {
    // A cosmetic hint must never reject a turn: a width the request cannot
    // carry is read as "not reported".
    let req: TurnReq = serde_json::from_str(r#"{"prompt":"hi","cols":120}"#).expect("parse");
    assert_eq!(req.cols, Some(120));
    for body in [
        r#"{"prompt":"hi"}"#,
        r#"{"prompt":"hi","cols":null}"#,
        r#"{"prompt":"hi","cols":"wide"}"#,
        r#"{"prompt":"hi","cols":70000}"#,
        r#"{"prompt":"hi","cols":-5}"#,
        r#"{"prompt":"hi","cols":1.5}"#,
    ] {
        let req: TurnReq = serde_json::from_str(body).expect("parse");
        assert_eq!(req.cols, None, "{body}");
    }
}

#[test]
fn turn_skills_sanitize_and_reject() {
    // Trims, drops blanks, dedupes case-insensitively keeping input order.
    let mut req = turn_req(None, None, None);
    req.skills = vec![
        " bytedcli ".to_string(),
        "ByteDcli".to_string(),
        "".to_string(),
        "  ".to_string(),
    ];
    let overrides = turn_overrides(&req).expect("valid");
    assert_eq!(overrides.skills, vec!["bytedcli".to_string()]);
    // Flag-shaped and non-identifier names are rejected.
    let mut req = turn_req(None, None, None);
    req.skills = vec!["--evil".to_string()];
    assert!(turn_overrides(&req).is_err());
    let mut req = turn_req(None, None, None);
    req.skills = vec!["not a name".to_string()];
    assert!(turn_overrides(&req).is_err());
    // The count is capped so one request cannot bloat the child prompt.
    let mut req = turn_req(None, None, None);
    req.skills = (0..super::MAX_TURN_SKILLS + 1)
        .map(|i| format!("s{i}"))
        .collect();
    assert!(turn_overrides(&req).is_err());
}

#[test]
fn turn_skills_prefix_splices_inline_references() {
    assert_eq!(super::apply_turn_skills_prefix("hi", &[]), "hi");
    assert_eq!(
        super::apply_turn_skills_prefix("hi", &["bytedcli".to_string(), "code-review".to_string()]),
        "@skills:bytedcli @skills:code-review hi"
    );
}

#[test]
fn serve_proxy_state_controls_raw_prompt_and_clears_on_backend_or_cwd_change() {
    use crate::ai::driver::turn_runtime::SessionTitleSeed;
    use crate::ai::history::{
        ProxyDeliveryAttempt, ProxyReplyMetadata, SessionProxyTarget, SessionServeProxy,
        append_proxy_input, begin_proxy_delivery_attempt, read_proxy_delivery_attempt,
        read_proxy_delivery_reply, save_proxy_delivery_reply,
    };

    let state = lifecycle_test_state();
    let root = state.history_file.parent().unwrap();
    let workspace = root.join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let cwd = workspace.canonicalize().unwrap();
    let id = "proxy-test";
    let store = SessionStore::new(&state.history_file);
    let config = super::SessionServeConfig {
        subagent_backend: Some("traecli".to_owned()),
        ..Default::default()
    };
    let proxy = SessionServeProxy {
        session_id: id.to_owned(),
        cwd: cwd.clone(),
        thread_id: Some("thread-id".to_owned()),
        thread_sandbox: Some("danger-full-access".into()),
        target: SessionProxyTarget::Subagent,
    };
    assert!(
        super::run_session_cd(&state, id, &format!("/cd {}", cwd.display()))
            .unwrap()
            .stderr
            .is_empty()
    );
    store.write_session_serve_config(id, &config).unwrap();
    store.write_session_serve_proxy(id, Some(&proxy)).unwrap();
    assert_eq!(store.read_session_serve_proxy(id).unwrap().as_ref(), Some(&proxy));
    let path = store.session_history_file(id);
    let input = append_proxy_input(&path, "Existing proxy input".into(), &[]).unwrap();
    push_web_side_note(&path, "Still queued after mode changes").unwrap();
    let notes = list_pending_web_side_notes(&path).unwrap();
    let attempt = ProxyDeliveryAttempt {
        backend: "traecli".into(),
        thread_id: "thread-id".into(),
        turn_id: Some("old-turn".into()),
        delivery_id: notes[0].delivery_id.clone().unwrap(),
        submission_id: None,
    };
    let save_attempt = || {
        begin_proxy_delivery_attempt(&path, &attempt).unwrap();
        save_proxy_delivery_reply(
            &path,
            &attempt,
            "Confirmed prefix",
            ProxyReplyMetadata {
                input_message_id: Some(input),
                ..Default::default()
            },
            serde_json::Value::Null,
        )
        .unwrap();
    };
    let assert_released = || {
        assert!(read_proxy_delivery_attempt(&path).unwrap().is_none());
        assert!(read_proxy_delivery_reply(&path).unwrap().is_none());
        let pending = list_pending_web_side_notes(&path).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(
            pending[0].delivery_id.as_deref(),
            Some(attempt.delivery_id.as_str())
        );
        assert_eq!(
            store.read_all_messages(id).unwrap().last().unwrap().content,
            "Confirmed prefix"
        );
    };
    save_attempt();

    let mut overrides = TurnOverrides {
        skills: vec!["code-review".to_owned()],
        ..Default::default()
    };
    let context = super::write_roots::prepare_turn_write_context(&state, id, &mut overrides).unwrap();
    assert!(context.proxy_active);
    let prompt = "  unknown /path\n[[image:a.png]]  \n";
    let title = SessionTitleSeed::Explicit("fixture".to_owned());
    for (text, active, native_prefix, expected) in [
        (prompt, true, false, title.clone()),
        ("@skills:literal /help", true, false, title.clone()),
        ("/help", true, true, SessionTitleSeed::Disabled),
        ("/task review", true, true, SessionTitleSeed::Disabled),
        ("/proxy off", false, false, SessionTitleSeed::Disabled),
        (
            "/proxy traecli explicit-model",
            false,
            false,
            SessionTitleSeed::Disabled,
        ),
    ] {
        let (prepared, seed) =
            super::prepare_child_prompt(text.to_owned(), &mut overrides, active, title.clone());
        let expected_prompt = if native_prefix {
            format!("@skills:code-review {text}")
        } else {
            text.to_owned()
        };
        assert_eq!(
            (prepared.as_str(), seed),
            (expected_prompt.as_str(), expected)
        );
        let mut child = std::process::Command::new("a");
        super::push_turn_args(&mut child, id, &prepared, &overrides);
        assert_eq!(child.get_args().last().unwrap(), prepared.as_str());
        assert_eq!(
            child.get_envs().any(|(name, value)| {
                name == background::SERVE_NATIVE_SKILL_PREFIX_ENV && value.is_some()
            }),
            native_prefix
        );
    }

    store.write_session_serve_config(id, &Default::default()).unwrap();
    assert!(store.read_session_serve_proxy(id).unwrap().is_none());
    assert_released();

    let explicit = SessionServeProxy {
        target: SessionProxyTarget::Global {
            backend: "traecli".to_string(),
            model: "explicit-model".to_string(),
        },
        ..proxy
    };
    store.write_session_serve_proxy(id, Some(&explicit)).unwrap();
    save_attempt();
    let context = super::write_roots::prepare_turn_write_context(&state, id, &mut overrides).unwrap();
    assert!(context.proxy_active);
    store.write_session_serve_config(id, &super::SessionServeConfig {
        subagent_backend: Some("kernel".to_owned()),
        default_skills: vec!["agent-team".to_owned()],
        ..Default::default()
    }).unwrap();
    assert_eq!(
        store.read_session_serve_proxy(id).unwrap().as_ref(),
        Some(&explicit)
    );
    assert_eq!(
        read_proxy_delivery_attempt(&path).unwrap().as_ref(),
        Some(&attempt)
    );
    let context =
        super::write_roots::prepare_turn_write_context(&state, id, &mut overrides).unwrap();
    assert_eq!(
        super::prepare_child_prompt(
            prompt.to_owned(),
            &mut overrides,
            context.proxy_active,
            title.clone()
        ),
        (prompt.to_owned(), title.clone())
    );
    assert!(
        super::run_session_cd(&state, id, "/cd ..")
            .unwrap()
            .stderr
            .is_empty()
    );
    assert!(store.read_session_serve_proxy(id).unwrap().is_none());
    assert_released();
    let context =
        super::write_roots::prepare_turn_write_context(&state, id, &mut overrides).unwrap();
    assert!(!context.proxy_active);
    assert_eq!(
        super::prepare_child_prompt(
            prompt.to_owned(),
            &mut overrides,
            context.proxy_active,
            title.clone()
        ),
        (format!("@skills:code-review {prompt}"), title)
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn serve_proxy_session_title_seed_uses_only_clean_submitted_text() {
    let mut overrides = TurnOverrides {
        skills: vec!["code-review".into()],
        ..Default::default()
    };
    let prompt = "  [[image:image.png]]\nRestore [[image:other.png]]  login\n  after timeout";
    for (prompt, supplied, expected) in [
        (prompt, None, Some("Restore login\nafter timeout")),
        (
            prompt,
            Some("[[image:seed.png]] Login recovery"),
            Some("Login recovery"),
        ),
        (prompt, Some(""), None),
        (prompt, Some("[[image:seed.png]]"), None),
        ("[[image:image.png]]", None, None),
        ("[[image:image.png]]\n/audit review", None, None),
        ("/unknown review", Some("Ignore this seed"), None),
    ] {
        let seed = SessionTitleSeed::from_optional(supplied, Some(prompt));
        let (prepared, seed) =
            super::prepare_child_prompt(prompt.to_owned(), &mut overrides, true, seed);
        assert_eq!(prepared, prompt);
        assert!(!overrides.native_skill_prefix);
        assert_eq!(
            seed,
            SessionTitleSeed::from_optional(Some(expected.unwrap_or("")), None)
        );
    }
}

fn upload(name: &str, bytes: &[u8]) -> ServeImageUpload {
    use base64::Engine as _;
    ServeImageUpload {
        filename: name.to_string(),
        data_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
    }
}

#[test]
fn serve_proxy_uploads_bind_each_request_to_its_own_image_bytes() {
    let dir = std::env::temp_dir().join(format!("a-serve proxy image-{}", Uuid::new_v4()));
    let prompt = "  Check [[image:shot.png]] then [[image:shot.png]]  \n";
    let prepare = |first: &[u8], second: &[u8]| {
        let mut overrides = TurnOverrides::default();
        let images =
            decode_turn_images(&[upload(" shot.png ", first), upload("shot.png", second)]).unwrap();
        super::prepare_child_images(&dir, images, &mut overrides, true).unwrap();
        let mut child = std::process::Command::new("a");
        super::push_turn_args(&mut child, "s1", prompt, &overrides);
        assert_eq!(child.get_args().last().unwrap(), prompt);
        let (_, encoded) = child
            .get_envs()
            .find(|(key, _)| *key == background::SERVE_PROXY_IMAGES_ENV)
            .unwrap();
        serde_json::from_str::<Vec<(String, PathBuf)>>(encoded.unwrap().to_str().unwrap()).unwrap()
    };
    let first = prepare(b"first", b"second");
    let second = prepare(b"third", b"fourth");
    let paths: std::collections::HashSet<_> =
        first.iter().chain(&second).map(|(_, path)| path).collect();
    assert_eq!(paths.len(), 4);
    for ((name, path), bytes) in
        first
            .iter()
            .chain(&second)
            .zip([b"first".as_slice(), b"second", b"third", b"fourth"])
    {
        assert_eq!(name, "shot.png");
        assert!(path.is_absolute() && path.starts_with(dir.join("attachments")));
        assert_eq!(std::fs::read(path).unwrap(), bytes);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn proxy_upload_history_reloads_the_capture_even_with_workspace_shadows() {
    use crate::ai::history::{ProxyInputImage, append_proxy_input};

    let state = lifecycle_test_state();
    let id = "proxy-upload-reload";
    let store = SessionStore::new(&state.history_file);
    let assets = store.session_assets_dir(id);
    let uploads = super::capture_uploaded_images(
        &assets,
        decode_turn_images(&[upload("shot.png", b"captured pixels")]).unwrap(),
    ).unwrap();
    let (name, captured) = &uploads[0];
    let asset = captured.strip_prefix(&assets).unwrap().to_str().unwrap();
    let prompt = "Review [[image:shot.png]]";
    append_proxy_input(&store.session_history_file(id), prompt.to_owned(), &[
        ProxyInputImage { name: name.clone(), asset: asset.to_owned() },
    ]).unwrap();

    let root = state.history_file.parent().unwrap();
    let workspace = root.join("workspace");
    let shadow = workspace.join(asset);
    std::fs::create_dir_all(shadow.parent().unwrap()).unwrap();
    std::fs::write(workspace.join(name), b"bare shadow").unwrap();
    std::fs::write(&shadow, b"relative shadow").unwrap();
    store.write_session_cwd(id, &workspace).unwrap();

    let (status, _, body) =
        history_view_response(&state, id, history_view_query(Some(1), None, None)).await;
    assert_eq!(status, StatusCode::OK);
    let rows: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(rows[0]["content"], prompt);
    let image = &rows[0]["proxy_input_images"][0];
    assert_eq!(image["name"], "shot.png");
    assert_eq!(image["asset"], asset);
    assert!(rows[0]["reasoning_content"].is_null());
    let response = super::get_session_file(
        State(state.clone()),
        HeaderMap::new(),
        Path(id.to_owned()),
        axum::extract::Query(super::FileQuery {
            path: image["asset"].as_str().unwrap().to_owned(),
            asset: true,
        }),
    ).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
    assert_eq!(&bytes[..], b"captured pixels");
    std::fs::remove_dir_all(root).unwrap();
}

fn stage_turn_images(dir: &std::path::Path, images: &[ServeImageUpload]) -> Result<(), String> {
    super::stage_turn_images(dir, &decode_turn_images(images)?)
}

#[test]
fn stage_turn_images_stages_multiple_files() {
    let dir = std::env::temp_dir().join(format!("a-serve-stage-{}", Uuid::new_v4()));
    let images = vec![upload("paste-a.png", b"aaa"), upload("paste-b.jpg", b"bb")];
    stage_turn_images(&dir, &images).expect("stage");
    assert_eq!(std::fs::read(dir.join("paste-a.png")).unwrap(), b"aaa");
    assert_eq!(std::fs::read(dir.join("paste-b.jpg")).unwrap(), b"bb");
    // An empty upload list is a no-op and creates nothing.
    let untouched = dir.join("untouched");
    stage_turn_images(&untouched, &[]).expect("empty ok");
    assert!(!untouched.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn clean_sse_line_strips_the_overwrite_prefix() {
    // Completed/failed tool rows carry `\r\x1b[2K` to redraw the running
    // row on a live terminal; on the append-only SSE wire the prefix must
    // go, while the row indent and content stay byte-identical.
    assert_eq!(
        clean_sse_line("\r\x1b[2K  \u{1b}[32m✓\u{1b}[0m task_integrate"),
        "  \u{1b}[32m✓\u{1b}[0m task_integrate"
    );
    // A bare `\r` alone is still the overwrite control, not content.
    assert_eq!(clean_sse_line("\r[header]"), "[header]");
    // Ordinary rows (indented or not) pass through untouched.
    assert_eq!(clean_sse_line("  ● task_integrate"), "  ● task_integrate");
    assert_eq!(clean_sse_line("↳ speed · x"), "↳ speed · x");
    assert_eq!(clean_sse_line(""), "");
}

#[test]
fn clean_sse_line_collapses_same_row_overwrites() {
    // `print_run_status` closes the open running row with `\r\x1b[2K`
    // and redraws the completed row on top of it. The append-only wire
    // keeps the final state only: no local terminal shows the pair
    // together.
    assert_eq!(
        clean_sse_line("  ● plan_update\r\u{1b}[2K  \u{1b}[32m✓\u{1b}[0m plan_update"),
        "  \u{1b}[32m✓\u{1b}[0m plan_update"
    );
    // An erase-only chunk clears the row a live loop had drawn.
    assert_eq!(clean_sse_line("  ↳ step 1/3\r\u{1b}[2K"), "");
    // A bare trailing `\r` re-homes the cursor without erasing, so the
    // row keeps its text (styling stays byte-identical).
    assert_eq!(
        clean_sse_line("  ○ running\u{1b}[0m\r"),
        "  ○ running\u{1b}[0m"
    );
}

#[test]
fn clean_sse_line_neutralizes_cursor_addressing_escapes() {
    // A glued running/completed pair is one terminal row being redrawn:
    // the wash keeps the completed state and drops the running text it
    // replaced, so the client never prints `● tool` above its `✓ tool`.
    assert_eq!(
        clean_sse_line("  ● task_status\r\u{1b}[2K  \u{1b}[32m✓\u{1b}[0m task_status"),
        "  \u{1b}[32m✓\u{1b}[0m task_status"
    );
    // Cursor moves and region erases address the child's screen, never
    // the client's: strip them, keep the text and its SGR color.
    assert_eq!(
        clean_sse_line("\u{1b}[1A\r\u{1b}[2K  \u{1b}[32m✓\u{1b}[0m task_status"),
        "  \u{1b}[32m✓\u{1b}[0m task_status"
    );
    assert_eq!(clean_sse_line("↳ cache · 1k\u{1b}[0J"), "↳ cache · 1k");
    // Unterminated introducers and non-CSI escapes never reach the wire.
    assert_eq!(clean_sse_line("ab\u{1b}[2"), "ab");
    assert_eq!(clean_sse_line("ab\u{1b}7cd"), "abcd");
}

#[test]
fn clean_sse_line_leaves_no_bare_cr_for_axum_to_reframe() {
    // Fold teardown emits doubled `\r`s with no `\n` between, and live
    // rows can end with a bare `\r`: every one must go, or axum's
    // `data: ` re-prefix after the `\r` prints literally on the client.
    assert_eq!(
        clean_sse_line("\r\r\u{1b}[2K  \u{1b}[32m✓\u{1b}[0m thinking (3 lines)"),
        "  \u{1b}[32m✓\u{1b}[0m thinking (3 lines)"
    );
    // A live row rewritten in place keeps only its final text.
    assert_eq!(clean_sse_line("50%\r51%\r52%"), "52%");
    for input in [
        "\r\r\u{1b}[2K  ✓ done",
        "  ○ running\u{1b}[0m\r",
        "a\rb",
        "\r",
    ] {
        let cleaned = clean_sse_line(input);
        assert!(!cleaned.contains('\r'), "bare CR survives in {cleaned:?}");
    }
}

#[test]
fn stage_turn_images_rejects_unsafe_uploads() {
    let dir = std::env::temp_dir().join(format!("a-serve-stage-{}", Uuid::new_v4()));
    // Path traversal, nested names, non-image extensions and empty names.
    // Double extensions resolve by the final suffix; case is folded.
    for bad in [
        "../evil.png",
        "sub/dir.png",
        "note.txt",
        "x.png.exe",
        "",
        ".",
        "..",
    ] {
        let err = stage_turn_images(&dir, &[upload(bad, b"x")]).expect_err("must reject");
        assert!(!err.is_empty(), "empty error for {bad:?}");
    }
    // Uppercase image extensions are accepted without renaming the file.
    let upper = std::env::temp_dir().join(format!("a-serve-stage-{}", Uuid::new_v4()));
    stage_turn_images(&upper, &[upload("PHOTO.PNG", b"x")]).expect("uppercase ext ok");
    assert!(upper.join("PHOTO.PNG").is_file());
    let _ = std::fs::remove_dir_all(&upper);
    // Malformed base64.
    let bad_payload = ServeImageUpload {
        filename: "a.png".to_string(),
        data_base64: "!!!".to_string(),
    };
    stage_turn_images(&dir, std::slice::from_ref(&bad_payload)).expect_err("bad base64 must fail");
    // Image count cap (size caps share the same validated path).
    let many: Vec<_> = (0..MAX_TURN_IMAGES + 1)
        .map(|i| upload(&format!("f{i}.png"), b"x"))
        .collect();
    stage_turn_images(&dir, &many).expect_err("too many must fail");
    assert!(
        !dir.join("f0.png").exists(),
        "count rejection must stage nothing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stage_turn_images_is_atomic_and_enforces_size_caps() {
    use super::MAX_TURN_IMAGE_BYTES;

    // A late rejection must not leave the earlier valid file behind, nor
    // even create the assets dir.
    let dir = std::env::temp_dir().join(format!("a-serve-stage-{}", Uuid::new_v4()));
    let mixed = vec![upload("good.png", b"good"), upload("../evil.png", b"evil")];
    stage_turn_images(&dir, &mixed).expect_err("late entry must fail the turn");
    assert!(
        !dir.exists(),
        "validation must run before any filesystem write"
    );
    // Per-file cap: one byte over the limit is rejected.
    let big = vec![0u8; MAX_TURN_IMAGE_BYTES + 1];
    let dir2 = std::env::temp_dir().join(format!("a-serve-stage-{}", Uuid::new_v4()));
    stage_turn_images(&dir2, &[upload("big.png", &big)]).expect_err("oversized file must fail");
    assert!(!dir2.exists());
}

#[cfg(test)]
fn test_frame(kind: crate::ai::background::ServeLiveKind, payload: &[u8]) -> Vec<u8> {
    let mut v = vec![kind as u8];
    v.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    v.extend_from_slice(payload);
    v
}

#[test]
fn transactional_serve_body_frame_decoder_reassembles_pending() {
    use crate::ai::background::ServeLiveKind;
    // One delta (multibyte "é" inside) followed by a full thinking
    // lifecycle and the output-complete marker.
    let wire = [
        test_frame(ServeLiveKind::Delta, "héllo".as_bytes()),
        test_frame(ServeLiveKind::ThinkingStart, b""),
        test_frame(ServeLiveKind::Thinking, "带来".as_bytes()),
        test_frame(ServeLiveKind::ThinkingDone, b""),
        test_frame(ServeLiveKind::CompressionStart, b""),
        test_frame(ServeLiveKind::CompressionDone, b""),
        test_frame(ServeLiveKind::AssistantBodyPending, b""),
        test_frame(ServeLiveKind::Replace, "final".as_bytes()),
        test_frame(ServeLiveKind::OutputComplete, b""),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    // Split inside the first header: nothing complete yet.
    assert_eq!(decoder.push(&wire[..2]), vec![]);
    // The header is complete, but the delta payload still needs its tail.
    assert_eq!(decoder.push(&wire[2..9]), vec![]);
    // The rest completes the delta and every trailing frame.
    assert_eq!(
        decoder.push(&wire[9..]),
        vec![
            ServeLiveEvent::Delta("héllo".to_string()),
            ServeLiveEvent::ThinkingStart,
            ServeLiveEvent::Thinking("带来".to_string(), None),
            ServeLiveEvent::ThinkingDone(Default::default()),
            ServeLiveEvent::CompressionStart,
            ServeLiveEvent::CompressionDone,
            ServeLiveEvent::AssistantBodyPending,
            ServeLiveEvent::Replace("final".to_string()),
            ServeLiveEvent::OutputComplete,
        ]
    );
    assert_eq!(decoder.finish(), vec![]);
    // A truncated tail frame is dropped on EOF, never half-emitted.
    let mut cut = ServeFrameDecoder::default();
    assert_eq!(cut.push(&wire[..10]), vec![]);
    assert_eq!(cut.finish(), vec![]);
}

#[test]
fn serve_reasoning_delivery_detects_frame_gaps_and_tail_loss() {
    use crate::ai::background::{ServeLiveKind, ServeThinkingDone, ServeThinkingStatus};
    for (chunks, total, dropped, expected) in [
        (
            vec![(0, "é"), (2, "tail")],
            6,
            0,
            ServeThinkingStatus::Completed,
        ),
        (vec![(2, "tail")], 6, 0, ServeThinkingStatus::FrameLoss),
        (
            vec![(0, "a"), (2, "c")],
            3,
            0,
            ServeThinkingStatus::FrameLoss,
        ),
        (vec![(0, "prefix")], 12, 0, ServeThinkingStatus::FrameLoss),
        (vec![(0, "full")], 4, 1, ServeThinkingStatus::FrameLoss),
    ] {
        let done = ServeThinkingDone {
            phase: Some(1),
            bytes: Some(total),
            dropped_frames: dropped,
            ..Default::default()
        };
        let mut wire = test_frame(ServeLiveKind::ThinkingStart, br#"{"phase":1}"#);
        let mut text = String::new();
        for (offset, chunk) in chunks {
            text.push_str(chunk);
            wire.extend(test_frame(
                ServeLiveKind::ThinkingChunk,
                format!("1 {offset}\n{chunk}").as_bytes(),
            ));
        }
        wire.extend(test_frame(
            ServeLiveKind::ThinkingDone,
            &serde_json::to_vec(&done).unwrap(),
        ));
        let mut decoder = ServeFrameDecoder::default();
        let events: Vec<_> = wire
            .iter()
            .flat_map(|byte| decoder.push(&[*byte]))
            .collect();
        let received: String = events
            .iter()
            .filter_map(|event| match event {
                ServeLiveEvent::Thinking(text, _) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(received, text);
        let close = events
            .into_iter()
            .find_map(|event| match event {
                ServeLiveEvent::ThinkingDone(done) => Some(done),
                _ => None,
            })
            .expect("one reasoning close");
        assert_eq!(close.status, expected);
        let sse = live_event(ServeLiveEvent::ThinkingDone(close)).unwrap();
        let outcome: ServeThinkingDone = serde_json::from_str(&sse.data).unwrap();
        assert_eq!(outcome.status, expected);
        assert_eq!(sse.kind, "thinking_done");
        assert_eq!(
            decoder.push(&test_frame(
                ServeLiveKind::OutputComplete,
                &serde_json::to_vec(&done).unwrap()
            )),
            vec![ServeLiveEvent::OutputComplete]
        );
        assert!(decoder.finish().is_empty());
    }
}

#[test]
fn serve_reasoning_missing_close_is_interrupted_at_phase_change_or_eof() {
    use crate::ai::background::{ServeLiveKind, ServeThinkingStatus};
    for end in [
        Vec::new(),
        test_frame(ServeLiveKind::Tool, br#"{"id":"call","name":"read_file"}"#),
        test_frame(ServeLiveKind::Replace, b"answer"),
        test_frame(ServeLiveKind::OutputComplete, b""),
        test_frame(ServeLiveKind::ThinkingChunk, b"2 0\nnext phase"),
        test_frame(ServeLiveKind::ThinkingDone, br#"{"status":"completed"}"#)[..7].to_vec(),
    ] {
        let mut decoder = ServeFrameDecoder::default();
        let wire = [
            test_frame(ServeLiveKind::ThinkingStart, br#"{"phase":1}"#),
            test_frame(ServeLiveKind::ThinkingChunk, b"1 0\npartial"),
            end,
        ]
        .concat();
        let mut events = decoder.push(&wire);
        events.extend(decoder.finish());
        let close = events
            .iter()
            .position(|event| {
                matches!(event,
                    ServeLiveEvent::ThinkingDone(done) if done.phase == Some(1)
                        && done.status == ServeThinkingStatus::Interrupted
                )
            })
            .expect("a missing close must interrupt the first phase");
        if let Some(next) = events.iter().position(|event| {
            matches!(
                event,
                ServeLiveEvent::Tool(_)
                    | ServeLiveEvent::Replace(_)
                    | ServeLiveEvent::OutputComplete
            )
        }) {
            assert!(
                close < next,
                "the interruption must precede the next activity"
            );
        }
        assert!(decoder.finish().is_empty());
    }
}

#[test]
fn serve_reasoning_output_complete_recovers_lost_close_and_whole_phase() {
    use crate::ai::background::{ServeLiveKind, ServeThinkingDone, ServeThinkingStatus};
    for status in [
        ServeThinkingStatus::Cancelled,
        ServeThinkingStatus::Truncated,
        ServeThinkingStatus::FrameLoss,
    ] {
        for received in [false, true] {
            let done = ServeThinkingDone {
                status,
                phase: Some(1),
                bytes: Some(7),
                dropped_frames: 1,
            };
            let mut decoder = ServeFrameDecoder::default();
            if received {
                decoder.push(&test_frame(ServeLiveKind::ThinkingChunk, b"1 0\npartial"));
            }
            let wire = test_frame(
                ServeLiveKind::OutputComplete,
                &serde_json::to_vec(&done).unwrap(),
            );
            assert_eq!(
                decoder.push(&wire),
                vec![
                    ServeLiveEvent::ThinkingDone(done),
                    ServeLiveEvent::OutputComplete,
                ]
            );
            assert!(decoder.finish().is_empty());
        }
    }
}

#[tokio::test]
async fn history_compression_frames_map_to_sse_progress_events() {
    use crate::ai::background::ServeLiveKind;
    let wire = [
        test_frame(ServeLiveKind::CompressionStart, b""),
        test_frame(ServeLiveKind::CompressionDone, b""),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    let events = decoder.push(&wire);
    let response = Sse::new(stream::iter(events.into_iter().map(|event| {
        Ok::<_, std::convert::Infallible>(live_event(event).unwrap().into_event())
    })))
    .into_response();
    let bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains("event: compression_start\n"), "{text}");
    assert!(text.contains("event: compression_done\n"), "{text}");
}

#[tokio::test]
async fn serve_thinking_rate_frames_attach_metrics_without_changing_legacy_text() {
    use crate::ai::background::{ServeLiveKind, ServeTokenRate};
    let rate = ServeTokenRate {
        phase: "reasoning".to_string(),
        tokens: 8,
        elapsed_ms: Some(2_000),
        approximate: true,
    };
    let rate_payload = serde_json::to_vec(&rate).unwrap();
    let wire = [
        test_frame(ServeLiveKind::ThinkingStart, b""),
        test_frame(ServeLiveKind::ThinkingRate, &rate_payload),
        test_frame(ServeLiveKind::Thinking, b"first"),
        test_frame(ServeLiveKind::ThinkingDone, b""),
        test_frame(ServeLiveKind::ThinkingStart, b""),
        test_frame(ServeLiveKind::Thinking, b"legacy"),
        test_frame(ServeLiveKind::ThinkingDone, b""),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    let events: Vec<_> = wire
        .iter()
        .flat_map(|byte| decoder.push(&[*byte]))
        .collect();
    assert_eq!(
        events[1],
        ServeLiveEvent::Thinking("first".to_string(), Some(rate.clone()))
    );
    assert_eq!(
        events[4],
        ServeLiveEvent::Thinking("legacy".to_string(), None)
    );
    let response = Sse::new(stream::iter(events.into_iter().map(|event| {
        Ok::<_, std::convert::Infallible>(live_event(event).unwrap().into_event())
    })))
    .into_response();
    let bytes = axum::body::to_bytes(response.into_body(), 16384)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(text.matches("event: thinking\n").count(), 2, "{text}");
    assert_eq!(text.matches("\"rate\"").count(), 1, "{text}");
    assert!(text.contains(r#""elapsed_ms":2000"#), "{text}");
    assert!(text.contains("legacy"), "{text}");
}

#[test]
fn committed_body_beyond_one_frame_is_reassembled_into_one_replace() {
    use crate::ai::background::{MAX_SERVE_FRAME_BYTES, ServeLiveKind, serve_body_frames};

    // A body inside one atomic frame keeps the plain single-frame protocol; an
    // empty body still clears provisional text.
    assert_eq!(
        serve_body_frames("短答复"),
        vec![(ServeLiveKind::Replace, "短答复")]
    );
    assert_eq!(serve_body_frames(""), vec![(ServeLiveKind::Replace, "")]);

    // A larger body is tagged start/chunk/end; its payloads concatenate back to
    // the exact text, and no frame splits a character or breaks the atomicity
    // bound.
    let body = "长回答 with mixed 中英文 punctuation。\n".repeat(400);
    assert!(body.len() > MAX_SERVE_FRAME_BYTES);
    let plan = serve_body_frames(&body);
    assert!(plan.len() >= 3);
    assert_eq!(plan[0].0, ServeLiveKind::ReplaceStart);
    assert_eq!(plan[plan.len() - 1].0, ServeLiveKind::ReplaceEnd);
    assert!(
        plan[1..plan.len() - 1]
            .iter()
            .all(|(kind, _)| *kind == ServeLiveKind::ReplaceChunk)
    );
    assert!(
        plan.iter()
            .all(|(_, chunk)| chunk.len() <= MAX_SERVE_FRAME_BYTES)
    );
    assert_eq!(
        plan.iter().map(|(_, chunk)| *chunk).collect::<String>(),
        body
    );

    // The decoder collapses the whole sequence into one authoritative event, so
    // the client applies the full body instead of the last fragment. Read
    // boundaries are arbitrary on purpose.
    let wire = plan
        .iter()
        .map(|(kind, chunk)| test_frame(*kind, chunk.as_bytes()))
        .collect::<Vec<_>>()
        .concat();
    let mut decoder = ServeFrameDecoder::default();
    let mut events = Vec::new();
    for part in wire.chunks(997) {
        events.extend(decoder.push(part));
    }
    events.extend(decoder.finish());
    assert_eq!(events, vec![ServeLiveEvent::Replace(body.clone())]);

    // The output-complete marker still follows the reassembled replace.
    let mut full = ServeFrameDecoder::default();
    let with_tail = [wire.clone(), test_frame(ServeLiveKind::OutputComplete, b"")].concat();
    assert_eq!(
        full.push(&with_tail),
        vec![
            ServeLiveEvent::Replace(body),
            ServeLiveEvent::OutputComplete
        ]
    );

    // A sequence cut off before its end (a truncated write) emits nothing.
    let mut cut = ServeFrameDecoder::default();
    assert_eq!(cut.push(&wire[..wire.len() - 5]), vec![]);
    assert_eq!(cut.finish(), vec![]);

    // A tail or continuation whose start never arrived (a dropped frame) must
    // not surface as an authoritative fragment either.
    let mut orphan = ServeFrameDecoder::default();
    assert_eq!(
        orphan.push(&test_frame(ServeLiveKind::ReplaceEnd, b"tail")),
        vec![]
    );
    assert_eq!(
        orphan.push(&test_frame(ServeLiveKind::ReplaceChunk, b"more")),
        vec![]
    );
}

#[test]
fn chunked_replace_assembly_survives_interleaved_frames() {
    use crate::ai::background::ServeLiveKind;

    // Frames from other producer threads can land between the chunks of a
    // committed body: they are emitted as-is, and the replacement only becomes
    // visible once its end arrives.
    let wire = [
        test_frame(ServeLiveKind::ReplaceStart, b"aaaa"),
        test_frame(ServeLiveKind::Tool, br#"{"id":"c1","name":"ls"}"#),
        test_frame(ServeLiveKind::ReplaceChunk, b"bb"),
        test_frame(ServeLiveKind::Delta, b"ignored"),
        test_frame(ServeLiveKind::ReplaceEnd, b"cc"),
    ]
    .concat();
    let mut decoder = ServeFrameDecoder::default();
    assert_eq!(
        decoder.push(&wire),
        vec![
            ServeLiveEvent::Tool(r#"{"id":"c1","name":"ls"}"#.to_string()),
            ServeLiveEvent::Delta("ignored".to_string()),
            ServeLiveEvent::Replace("aaaabbcc".to_string()),
        ]
    );
}

/// Exercise FIFO-to-SSE event flow without a model process. The output-complete
/// frame ends the turn before simulated child reap; the pump then exits
/// after the child is marked done and the pipe is drained. Payload contents
/// are covered by the decoder tests.
#[cfg(unix)]
#[test]
fn live_fifo_pump_forwards_frames_and_ends_turn_early() {
    use crate::ai::background::ServeLiveKind;
    let mut fifo = setup_live_fifo("test-pump").expect("fifo setup");
    let reader = fifo.reader.take().expect("reader");
    let (tx, mut rx) = tokio::sync::mpsc::channel(128);
    let tx = TurnEventSink::new(Arc::new(SessionEventLog::default()), tx);
    let child_done = Arc::new(AtomicBool::new(false));
    let turn_done = Arc::new(AtomicBool::new(false));
    let pump_done = Arc::clone(&child_done);
    let pump_turn = Arc::clone(&turn_done);
    let handle = std::thread::spawn(move || {
        pump_live_fifo(
            reader,
            &pump_done,
            &pump_turn,
            &tx,
            super::TurnSendTiming::default(),
            std::time::Instant::now(),
            None,
            None,
        )
    });
    // Fake turn child: split a multibyte delta frame inside its header,
    // then write the remaining bytes and output-complete frame. The writer
    // closes while the simulated child is still running.
    let path = fifo.path.clone();
    std::thread::spawn(move || {
        use std::io::Write;
        let mut writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("writer open");
        let delta = test_frame(ServeLiveKind::Delta, "héllo".as_bytes());
        writer.write_all(&delta[..2]).expect("split head");
        writer.write_all(&delta[2..]).expect("split tail");
        let done = test_frame(ServeLiveKind::OutputComplete, b"");
        writer.write_all(&done).expect("output complete");
    })
    .join()
    .expect("writer thread");
    // Both the delta and the early `done` must arrive while the child is
    // still running (child_done stays false throughout this wait).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut events = 0usize;
    while events < 2 && std::time::Instant::now() < deadline {
        while rx.try_recv().is_ok() {
            events += 1;
        }
        if events < 2 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
    assert!(
        events >= 2,
        "pump must forward the delta and the early done while the child runs"
    );
    assert!(
        turn_done.load(Ordering::SeqCst),
        "output-complete frame must end the turn before child reap"
    );
    // Child reaped with a drained pipe: the pump must exit on its own.
    // (Plain `join`: a hang here is itself the failure signal.)
    child_done.store(true, Ordering::SeqCst);
    handle.join().expect("pump thread panicked");
    // The per-turn inode is still owned by `fifo` here and unlinked on drop.
    assert!(
        fifo.path.exists(),
        "fifo inode must outlive the pump for writer-drain ordering"
    );
}

/// Stopping a turn that is parked on a question: the interrupt path drops
/// the answer pipe, which unblocks the child's stdin read (EOF) and clears
/// the question, so a client's dialog disappears instead of waiting on an
/// answer nobody can give any more.
#[cfg(unix)]
#[tokio::test]
async fn interrupt_dismisses_the_pending_question_and_unblocks_the_child() {
    use axum::{
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    // Stand-in turn child: it echoes what its first stdin line turned out
    // to be. Closing the pipe makes `read` return EOF, so an empty echo is
    // the proof that the blocked read did come back.
    let mut child = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg("read line; echo \"read[$line]\"")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn stand-in child");
    let echo = child.stdout.take().map(|mut out| {
        std::thread::spawn(move || {
            use std::io::Read;
            let mut text = String::new();
            let _ = out.read_to_string(&mut text);
            text
        })
    });
    let state = lifecycle_test_state();
    state.confirms.lock().expect("confirms").insert(
        "sid".to_string(),
        Arc::new(std::sync::Mutex::new(super::ConfirmSlot {
            pending: Some(super::PendingConfirm {
                id: 1,
                prompt: "commit?".to_string(),
                kind: super::ConfirmKind::Confirm,
                token: 5,
            }),
            answers: child.stdin.take(),
        })),
    );
    // A registered turn child is what `running` reports. The entry is
    // removed before the interrupt below: this stand-in must not be
    // signalled, and the stop path is what the test is about, not the
    // signal.
    let active_pid = std::process::id();
    state
        .active_turns
        .lock()
        .expect("active turns")
        .insert("sid".to_string(), active_pid);
    let busy = super::get_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    let body = axum::body::to_bytes(busy.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["running"], true);
    assert_eq!(view["turn"].as_u64(), Some(u64::from(active_pid)));
    assert_eq!(view["pending"]["id"], 1);
    state
        .active_turns
        .lock()
        .expect("active turns")
        .remove("sid");

    let stopped = super::post_interrupt(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    assert_eq!(stopped.status(), StatusCode::OK);
    assert_eq!(
        echo.and_then(|handle| handle.join().ok()).as_deref(),
        Some("read[]\n")
    );

    let after = super::get_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
    )
    .await
    .into_response();
    let body = axum::body::to_bytes(after.into_body(), 4096)
        .await
        .expect("body");
    let view: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(view["pending"], serde_json::Value::Null);
    assert_eq!(view["running"], false);
    assert_eq!(view["turn"], 0);
    // The dismissed question can no longer be answered: the dialog a
    // client rebuilds from a stale view is refused, not silently accepted.
    let late = super::post_confirm(
        State(state.clone()),
        HeaderMap::new(),
        Path("sid".to_string()),
        axum::Json(super::ConfirmAnswerReq {
            id: 1,
            token: 5,
            allow: true,
            text: None,
        }),
    )
    .await
    .into_response();
    assert_eq!(late.status(), StatusCode::CONFLICT);
}

/// The interrupt endpoint's core: the registered pid is what receives
/// SIGINT, which is the local first-Ctrl+C semantics (cancel the streaming
/// turn), not a hard kill, and only the addressed session is signalled.
#[cfg(unix)]
#[test]
fn interrupt_active_turn_signals_the_registered_child() {
    use std::os::unix::process::ExitStatusExt;
    let mut child = std::process::Command::new("/bin/sleep")
        .arg("30")
        .spawn()
        .expect("spawn sleep");
    let active: std::sync::Mutex<std::collections::HashMap<String, u32>> = Default::default();
    active
        .lock()
        .expect("lock registry")
        .insert("s1".to_string(), child.id());
    assert!(
        super::interrupt_active_turn(&active, "s1"),
        "a registered child must be signalled"
    );
    let status = child.wait().expect("reap sleep");
    assert_eq!(status.signal(), Some(libc::SIGINT));
    assert!(
        !super::interrupt_active_turn(&active, "other"),
        "sessions without a registered child must report no interrupt"
    );
}

#[test]
fn active_turn_guard_clears_its_registry_entry() {
    let active = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    {
        let _guard = super::ActiveTurnGuard::register(&active, "s1", 4242, None);
        assert_eq!(active.lock().expect("lock").get("s1").copied(), Some(4242));
    }
    assert!(
        active.lock().expect("lock").is_empty(),
        "a reaped child must not stay interruptible"
    );
}

/// Route coverage: an idle session answers `{"interrupted": false}` (an
/// interrupt that raced the end of the stream), a malformed id is rejected
/// before any signal, and a token-protected server rejects missing auth.
#[tokio::test]
async fn interrupt_route_reports_idle_sessions_and_guards_access() {
    use axum::{
        extract::{Path, State},
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
    };
    let resp = super::post_interrupt(
        State(lifecycle_test_state()),
        HeaderMap::new(),
        Path("s1".to_string()),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("read body");
    let value: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(value["interrupted"], serde_json::Value::Bool(false));

    let mut authed = lifecycle_test_state();
    authed.token = "t".to_string();
    let resp = super::post_interrupt(State(authed), HeaderMap::new(), Path("s1".to_string()))
        .await
        .into_response();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    let resp = super::post_interrupt(
        State(lifecycle_test_state()),
        HeaderMap::new(),
        Path("bad id".to_string()),
    )
    .await
    .into_response();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

/// `send()` must forward the textarea bytes unchanged. The server stores the
/// prompt exactly as it arrives (trimming only to detect blank input), so a
/// client-side trim would make the transcript differ from what the user typed:
/// leading indentation in code blocks and trailing markdown hard breaks would
/// disappear before the turn was ever created.
#[test]
fn chat_page_forwards_prompt_bytes_unchanged() {
    let page = include_str!("app.html");
    // Only `send()` owns the posted prompt. The side-note composer and the
    // focus check legitimately test the trimmed value as a predicate, so the
    // no-trim rule is scoped to the `send()` body rather than the whole page.
    let send = page
        .split("async function send() {\n")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("send() body");
    assert!(
        send.contains(r#"const text = $("prompt").value;"#),
        "send() must read the textarea value verbatim"
    );
    assert!(
        !send.contains(r#"$("prompt").value.trim()"#),
        "send() must not trim the prompt before posting it"
    );
    assert!(
        page.contains(r#"if (!text.trim() && !pendingImages.length) return false;"#),
        "blank input is still detected on the trimmed view"
    );
}

#[test]
fn chat_page_handles_history_compression_progress() {
    let page = include_str!("app.html");
    // Live and replay share one frozen handler table, so each compression
    // event has a single handler instead of one `kind ===` comparison per source.
    let handlers = page
        .split("const EXECUTION_EVENT_HANDLERS = Object.freeze({\n")
        .nth(1)
        .and_then(|rest| rest.split("\n});\n").next())
        .expect("execution event handler table");
    assert!(handlers.contains("compression_start(event, view) {"));
    assert!(handlers.contains(r#"view.phase("Compressing history…");"#));
    assert!(handlers.contains("compression_done(event, view) {"));
    assert!(page.contains(r#"dispatchExecutionEvent(kind, payload, view, "replay");"#));
    assert!(page.contains(r#"dispatchExecutionEvent(kind, payload, liveView, "live");"#));
}

#[test]
fn reply_reference_serve_identity_survives_missing_timestamp_and_requires_committed_body() {
    let message = |role: &str, body: &str, id: i64| crate::ai::history::StoredMessage {
        message: crate::ai::history::Message {
            role: role.into(),
            content: serde_json::json!(body),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        message_id: id,
        created_at: None,
        proxy_activity: Vec::new(),
        proxy_activity_offsets: None,
        proxy_input_message_id: None,
    };
    let messages = vec![
        message("user", "question", 7),
        message("assistant", "committed answer", 9),
    ];
    let history = super::history::serve_stored_history_message(&messages[1]).unwrap();
    assert_eq!(history["message_id"], 9);
    assert!(history.get("created_at").is_none());
    let done = super::history::serve_done_metadata(&messages, Some("committed answer"));
    assert_eq!(done["message_id"], 9);
    assert_eq!(done["user_message"]["message_id"], 7);
    assert!(done.get("created_at").is_none());
    for body in [None, Some("uncommitted stream preview")] {
        assert!(
            super::history::serve_done_metadata(&messages, body)
                .get("message_id")
                .is_none()
        );
    }
}

/// The WebUI transcript is a display projection: the model-owned image digest
/// never renders there, matching the live committed body. Canonical storage
/// keeps the original bytes.
#[test]
fn serve_history_strips_image_digest_blocks_from_assistant_content() {
    let message = |role: &str, body: &str, id: i64| crate::ai::history::StoredMessage {
        message: crate::ai::history::Message {
            role: role.into(),
            content: serde_json::json!(body),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        message_id: id,
        created_at: None,
        proxy_activity: Vec::new(),
        proxy_activity_offsets: None,
        proxy_input_message_id: None,
    };
    let digest = "<<<IMAGE_DIGEST>>>\nDark-theme Changes modal\n<<<END_IMAGE_DIGEST>>>";
    let answer = format!("{digest}\n\n已修好，两个问题分开处理。");
    let served = super::history::serve_stored_history_message(&message("assistant", &answer, 9))
        .expect("assistant history serializes");
    assert_eq!(served["content"], "\n\n已修好，两个问题分开处理。");
    let digest_only =
        super::history::serve_stored_history_message(&message("assistant", digest, 11))
            .expect("digest-only assistant history serializes");
    assert_eq!(digest_only["content"], "");
    let user = super::history::serve_stored_history_message(&message("user", digest, 12))
        .expect("user history serializes");
    assert_eq!(user["content"], digest, "only assistant prose is projected");
}

/// A bare `<context_checkpoint>` memo is internal protocol text. The transcript
/// projection drops it from assistant prose (the live committed body does the
/// same), and `serve_done_metadata` still matches the committed answer to its
/// canonical conclusion. Canonical storage keeps the original bytes.
#[test]
fn serve_history_strips_bare_context_checkpoint_blocks() {
    let stored = |role: &str, body: &str, id: i64| crate::ai::history::StoredMessage {
        message: crate::ai::history::Message {
            role: role.into(),
            content: serde_json::json!(body),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        message_id: id,
        created_at: None,
        proxy_activity: Vec::new(),
        proxy_activity_offsets: None,
        proxy_input_message_id: None,
    };
    let checkpoint =
        "<context_checkpoint>\nsummary: Located the gate.\nNext: relax it.\n</context_checkpoint>";
    let answer = format!("{checkpoint}\n\n已修好。");
    let served = super::history::serve_stored_history_message(&stored("assistant", &answer, 9))
        .expect("assistant history serializes");
    assert_eq!(served["content"], "\n\n已修好。");
    let checkpoint_only =
        super::history::serve_stored_history_message(&stored("assistant", checkpoint, 11))
            .expect("checkpoint-only assistant history serializes");
    assert_eq!(checkpoint_only["content"], "");
    let user = super::history::serve_stored_history_message(&stored("user", checkpoint, 12))
        .expect("user history serializes");
    assert_eq!(
        user["content"], checkpoint,
        "only assistant prose is projected"
    );
    let messages = vec![
        stored("user", "question", 1),
        stored("assistant", &answer, 9),
    ];
    let done = super::history::serve_done_metadata(&messages, Some("已修好。"));
    assert_eq!(done["message_id"], 9);
}

/// Backpressure detaches a client permanently without delaying publication;
/// even a client that later frees a slot cannot hold the turn open again.
#[tokio::test]
async fn stalled_turn_client_is_detached_without_blocking_the_turn() {
    let (tx, mut rx) = mpsc::channel(1);
    let log = Arc::new(SessionEventLog::default());
    let sink = TurnEventSink::new(Arc::clone(&log), tx);
    sink.send(ServeSse::new("", "first"));
    sink.send(ServeSse::new("", "second"));
    assert_eq!(rx.recv().await.unwrap().unwrap().data, "first");
    sink.send(ServeSse::new("", "third"));
    assert!(rx.recv().await.is_none(), "a stalled client stays detached");
    let (events, running) = log.since(0);
    assert!(running, "client detachment does not finish a live turn");
    assert_eq!(
        events
            .iter()
            .map(|event| event.data.as_str())
            .collect::<Vec<_>>(),
        ["first", "second", "third"]
    );
    drop(sink);
    assert!(!log.since(0).1, "the final producer finishes the log");
}

/// Executed in a subprocess only; a descendant retains both write ends while
/// its parent exits with an error. It expires on its own without being killed.
#[cfg(unix)]
#[test]
fn turn_stream_pipe_child_fixture() {
    use std::io::Write;
    const FIXTURE: &str = "ai::serve::tests::turn_stream_pipe_child_fixture";
    let Ok(mode) = std::env::var("A_SERVE_PIPE_FIXTURE") else {
        return;
    };
    if mode == "descendant" {
        std::thread::sleep(std::time::Duration::from_secs(3));
        std::process::exit(0);
    }
    if mode == "proxy-backend" {
        use std::io::Read;

        background::mark_serve_child_from_env();
        background::open_serve_live_fifo_from_env();
        assert!(std::env::var_os(background::SERVE_PROXY_BACKEND_PREFIX_ENV).is_none());
        let mut stdout = std::io::stdout();
        stdout.write_all(b"observation before marker").unwrap();
        stdout.flush().unwrap();
        background::publish_serve_proxy_backend("traecli");
        std::io::stdin().read_exact(&mut [0]).unwrap_err();
        return;
    }
    let mut stdout = std::io::stdout();
    stdout.write_all("héllo\r\n".as_bytes()).unwrap();
    // Split one codepoint between writes to exercise incremental decoding.
    stdout.write_all(&[0xe4]).unwrap();
    stdout.flush().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    stdout.write_all(&[0xbd, 0xa0, b'\n']).unwrap();
    stdout.write_all(b"partial").unwrap();
    stdout.flush().unwrap();
    let mut stderr = std::io::stderr();
    stderr
        .write_all(&vec![b'x'; MAX_TURN_ERROR_CHARS * 8])
        .unwrap();
    stderr
        .write_all("原始错误: failed without newline".as_bytes())
        .unwrap();
    stderr.flush().unwrap();
    if mode == "retained" {
        let _descendant = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", FIXTURE, "--nocapture"])
            .env("A_SERVE_PIPE_FIXTURE", "descendant")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .unwrap();
    }
    std::process::exit(7);
}

#[cfg(unix)]
#[tokio::test]
async fn serve_proxy_backend_arrives_live_without_usable_fifo() {
    use crate::ai::history::{append_history_messages, proxy_transcript_message};
    use std::{
        process::{Command, Stdio},
        time::{Duration, Instant},
    };

    let state = lifecycle_test_state();
    for (id, requested_fifo) in [("proxy-no-fifo", false), ("proxy-broken-fifo", true)] {
        seed_rewind_session(&state, id, &["user", "assistant"]);
        let store = SessionStore::new(&state.history_file);
        let metadata = history::ServeTurnMetadata::new(store.clone(), id.to_owned());
        append_history_messages(
            &store.session_history_file(id),
            &[proxy_transcript_message("user", "relay this".into())],
        )
        .unwrap();

        let prefix = format!("\x1easerve-proxy:{id}:");
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "ai::serve::tests::turn_stream_pipe_child_fixture",
                "--nocapture",
            ])
            .env("A_SERVE_PIPE_FIXTURE", "proxy-backend")
            .env(
                background::SERVE_CHILD_ENV,
                background::SERVE_SSE_CHILD_VALUE,
            )
            .env(background::SERVE_PROXY_BACKEND_PREFIX_ENV, &prefix)
            .env_remove(background::SERVE_LIVE_FIFO_ENV)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if requested_fifo {
            command.env(
                background::SERVE_LIVE_FIFO_ENV,
                state.history_file.with_file_name("unavailable.fifo"),
            );
        }
        let mut child = command.spawn().unwrap();
        let log = state.events.begin(id);
        let (client, mut live) = mpsc::channel(32);
        let sink = TurnEventSink::new(Arc::clone(&log), client);
        let child_done = Arc::new(AtomicBool::new(false));
        let workers = TurnPipeWorkers::start(
            &mut child,
            &sink,
            &child_done,
            TurnSendTiming::default(),
            Instant::now(),
            TURN_PIPE_DRAIN_GRACE,
            Some((prefix.clone(), metadata)),
        );
        let event = tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(Ok(event)) = live.recv().await {
                if event.kind == "proxy_backend" {
                    return event;
                }
            }
            panic!("stream closed before the proxy backend arrived");
        })
        .await;
        let was_running = child.try_wait().unwrap().is_none();
        drop(child.stdin.take());
        let status = child.wait().unwrap();
        child_done.store(true, Ordering::SeqCst);
        let stderr = workers.join();

        assert!(status.success(), "{stderr}");
        let event = event.expect("backend confirmation must arrive before child exit");
        assert!(was_running);
        let payload: serde_json::Value = serde_json::from_str(&event.data).unwrap();
        assert_eq!(payload["backend"], "traecli");
        assert_eq!(payload["user_message"]["message_id"], 3);
        let (events, _) = log.since(0);
        assert!(
            events
                .iter()
                .any(|event| event.data == "observation before marker")
        );
        assert!(events.iter().all(|event| !event.data.contains(&prefix)));

        let response = stream_session_events(
            State(state.clone()),
            HeaderMap::new(),
            Path(id.to_owned()),
            Query(EventsQuery {
                after: 0,
                tail: Some(0),
                client: String::new(),
            }),
        )
        .await;
        assert_eq!(response.headers()["x-replay-proxy-backend"], "traecli");
    }
    let _ = std::fs::remove_dir_all(state.history_file.parent().unwrap());
}

#[cfg(unix)]
#[test]
fn turn_stream_retained_writers_finish_workers_and_event_log() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    for mode in ["eof", "retained"] {
        let (tx, mut rx) = mpsc::channel(128);
        let log = Arc::new(SessionEventLog::default());
        let sink = TurnEventSink::new(Arc::clone(&log), tx);
        let child_done = Arc::new(AtomicBool::new(false));
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ai::serve::tests::turn_stream_pipe_child_fixture",
                "--nocapture",
            ])
            .env("A_SERVE_PIPE_FIXTURE", mode)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let workers = TurnPipeWorkers::start(
            &mut child,
            &sink,
            &child_done,
            TurnSendTiming::default(),
            Instant::now(),
            Duration::from_millis(50),
            None,
        );
        assert_eq!(child.wait().unwrap().code(), Some(7));
        let reaped_at = Instant::now();
        child_done.store(true, Ordering::SeqCst);
        let stderr = workers.join();
        assert!(
            reaped_at.elapsed() < Duration::from_secs(1),
            "{mode}: inherited pipes must not delay worker joins until EOF"
        );
        assert!(
            stderr.ends_with("原始错误: failed without newline"),
            "{mode}: captured error must survive early shutdown"
        );
        assert!(
            stderr.len() <= MAX_TURN_ERROR_CHARS * 4 + 6,
            "stderr retention is bounded"
        );
        // Joining means the stdout producer was released, not abandoned.
        assert_eq!(Arc::strong_count(&sink.0), 1);
        sink.send(error_event(last_chars(&stderr, MAX_TURN_ERROR_CHARS)));
        sink.send(done_event());
        drop(sink);
        let (events, running) = log.since(0);
        assert!(
            !running,
            "{mode}: log must finish before a next turn starts"
        );
        for expected in ["héllo", "你", "partial"] {
            assert!(
                events
                    .iter()
                    .any(|event| event.event.is_empty() && event.data == expected),
                "{mode}: missing decoded stdout {expected:?}"
            );
        }
        assert!(
            events
                .iter()
                .any(|event| event.event == "error" && event.data.contains("原始错误"))
        );
        assert_eq!(events.last().unwrap().event, "done");
        while rx.try_recv().is_ok() {}
        assert!(
            matches!(rx.try_recv(), Err(mpsc::error::TryRecvError::Disconnected)),
            "{mode}: no worker retains the client sender"
        );
    }
}

#[cfg(unix)]
#[test]
fn turn_stream_continuous_fifo_drain_has_deadline() {
    use std::io::Write;
    use std::time::{Duration, Instant};
    let mut fifo = setup_live_fifo("continuous-drain").unwrap();
    let reader = fifo.reader.take().unwrap();
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&fifo.path)
        .unwrap();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let writer_thread = std::thread::spawn(move || {
        // The pipe stays saturated: the consumer below is deliberately slow.
        writer.write_all(&[b'x'; 4096]).unwrap();
        ready_tx.send(()).unwrap();
        loop {
            match writer.write_all(&[b'x'; 4096]) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => break,
                Err(err) => panic!("writer failed: {err}"),
            }
        }
    });
    ready_rx.recv().unwrap();
    let child_done = AtomicBool::new(true);
    let start = Instant::now();
    let mut bytes_read = 0;
    drain_turn_pipe(
        reader,
        &child_done,
        Duration::from_millis(50),
        true,
        |bytes| {
            bytes_read += bytes.len();
            std::thread::sleep(Duration::from_millis(2));
        },
    )
    .unwrap();
    assert!(bytes_read > 0, "buffered data is drained before shutdown");
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "a busy descendant cannot extend the deadline"
    );
    writer_thread.join().unwrap();
    // Reader ownership was released, so the writer observed BrokenPipe.
    assert!(fifo.path.exists(), "the inode outlives its joined reader");
}

#[test]
fn turn_stream_live_and_replay_order_match() {
    let (tx, mut rx) = mpsc::channel(128);
    let log = Arc::new(SessionEventLog::default());
    let sink = TurnEventSink::new(Arc::clone(&log), tx);
    let workers = (0..2)
        .map(|worker| {
            let sink = sink.clone();
            std::thread::spawn(move || {
                for index in 0..50 {
                    sink.send(ServeSse::new("delta", format!("{worker}:{index}")));
                }
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().unwrap();
    }
    let (events, running) = log.since(0);
    assert!(running, "the owner keeps the turn log running");
    assert_eq!(events.len(), 100);
    for event in events {
        let live = rx.try_recv().unwrap().unwrap();
        assert_eq!(live.kind, event.event);
        assert_eq!(
            live.data, event.data,
            "parallel publishers have identical live/replay order"
        );
    }
    drop(sink);
    assert!(!log.since(0).1);
    assert!(matches!(
        rx.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
}

#[cfg(unix)]
#[test]
fn turn_stream_fifo_retained_writer_does_not_delay_completion() {
    use crate::ai::background::ServeLiveKind;
    use std::io::Write;
    let mut fifo = setup_live_fifo("retained-writer").unwrap();
    let reader = fifo.reader.take().unwrap();
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&fifo.path)
        .unwrap();
    writer
        .write_all(&test_frame(ServeLiveKind::Delta, "你好".as_bytes()))
        .unwrap();
    writer
        .write_all(&test_frame(ServeLiveKind::OutputComplete, b""))
        .unwrap();
    let (tx, mut rx) = mpsc::channel(8);
    let log = Arc::new(SessionEventLog::default());
    let sink = TurnEventSink::new(Arc::clone(&log), tx);
    let (finished_tx, finished_rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        pump_live_fifo(
            reader,
            &AtomicBool::new(true),
            &AtomicBool::new(false),
            &sink,
            TurnSendTiming::default(),
            std::time::Instant::now(),
            None,
            None,
        );
        drop(sink);
        finished_tx.send(()).unwrap();
    });
    let finished = finished_rx.recv_timeout(std::time::Duration::from_secs(1));
    // Always release the fixture writer before joining, including on failure.
    drop(writer);
    handle.join().unwrap();
    assert!(finished.is_ok(), "a retained writer must not require EOF");
    assert!(
        !log.since(0).1,
        "the joined FIFO released the last log producer"
    );
    let delta = rx.try_recv().unwrap().unwrap();
    assert_eq!(delta.kind, "delta");
    assert!(delta.data.contains("你好"));
    assert_eq!(rx.try_recv().unwrap().unwrap().kind, "done");
    assert!(matches!(
        rx.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    ));
}
