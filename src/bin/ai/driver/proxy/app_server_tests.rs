use std::{
    ffi::OsString,
    fs,
    os::unix::fs::PermissionsExt,
    time::{Duration, Instant},
};

use serde_json::Value;

use crate::ai::{
    background::{capture_serve_frames, has_captured_serve_frame, with_serve_live_streaming_for_test},
    history::{
        ProxyDeliveryAttempt, StoredMessage, begin_proxy_delivery_attempt, proxy_input_images,
        proxy_side_note_author, read_proxy_delivery_attempt, read_proxy_delivery_reply,
        save_proxy_delivery_reply, truncate_history_messages,
    },
    provider::ReasoningEffort,
    tools::task_tools::flush_pending_usage_settlements,
};

use super::{super::side_note::*, *};

const BACKENDS: [BackendId; 2] = [BackendId::CODEX, BackendId::TRAECLI];
const INITIAL: &str = "  Initial @skills:literal\n🌱 ";
const NOTE: &str = "Identical side note";
const TEST_DEADLINE: Duration = Duration::from_secs(12);

struct Fixture {
    root: PathBuf,
    backend: BackendId,
    binary_env: &'static str,
    previous: Option<OsString>,
    _env: std::sync::MutexGuard<'static, ()>,
}

impl Fixture {
    fn new(backend: BackendId, scenario: &str) -> Self {
        let env = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("proxy-app-server-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        fs::write(
            root.join("fake_server.py"),
            include_str!("../../tools/task_tools/app_server/fake_server.py"),
        )
        .unwrap();
        fs::write(root.join("thread-id"), uuid::Uuid::new_v4().to_string()).unwrap();
        let binary = root.join(backend.as_str());
        fs::write(&binary, format!(
            "#!/bin/sh\nfixture_dir=$(dirname \"$0\")\nAPP_SERVER_FIXTURE_ENV=inherited exec python3 \"$fixture_dir/fake_server.py\" {} {scenario} \"$fixture_dir\" \"$@\"\n",
            backend.as_str(),
        )).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).unwrap();
        let binary_env = backend
            .resolve()
            .descriptor()
            .model_discovery
            .unwrap()
            .binary_env;
        let previous = std::env::var_os(binary_env);
        // Model other CLI configuration with the production binary override.
        unsafe { std::env::set_var(binary_env, binary) };
        Self {
            root,
            backend,
            binary_env,
            previous,
            _env: env,
        }
    }

    fn app(&self) -> App {
        let mut app = super::super::tests::test_app("build");
        app.config.history_file = self.root.join("history.sqlite");
        app.session_id = "serve-proxy-app-server".to_owned();
        app.session_history_file =
            SessionStore::new(&app.config.history_file).session_history_file(&app.session_id);
        app.cli.reasoning_effort_override = Some(Some(ReasoningEffort::High));
        restore_serve_mode(&mut app).unwrap();
        if app.proxy_mode.is_none() {
            enter_mode(&mut app, Some(self.backend), Some("fixture-model"), true).unwrap();
        }
        app
    }

    async fn wait_for(&self, marker: &str) {
        while !self.root.join(marker).exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn rows(&self, app: &App) -> Vec<StoredMessage> {
        SessionStore::new(&app.config.history_file)
            .read_stored_messages(&app.session_id, 0)
            .unwrap()
    }

    fn wire(&self, method: &str) -> Vec<Value> {
        fs::read_to_string(self.root.join("wire.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .filter(|message| message["method"] == method)
            .collect()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe {
            if let Some(binary) = &self.previous {
                std::env::set_var(self.binary_env, binary);
            } else {
                std::env::remove_var(self.binary_env);
            }
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn run<T>(future: impl Future<Output = T>) -> (T, Vec<(ServeLiveKind, String)>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (result, frames) = capture_serve_frames(|| {
        with_serve_live_streaming_for_test(true, || {
            runtime.block_on(async { tokio::time::timeout(TEST_DEADLINE, future).await })
        })
    });
    (
        result.unwrap_or_else(|error| panic!("{error}: {frames:?}")),
        frames,
    )
}

fn queue(history: &Path, note: &str) -> String {
    push_web_side_note(history, note).unwrap();
    list_pending_web_side_notes(history)
        .unwrap()
        .pop()
        .unwrap()
        .delivery_id
        .unwrap()
}

async fn wait_for_preview_activity() {
    while !has_captured_serve_frame(ServeLiveKind::ProxyActivity) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn submit_with_note_after_preview(app: &mut App) -> (String, Vec<(ServeLiveKind, String)>) {
    let history = app.session_history_file.clone();
    run(async {
        let enqueue = async {
            wait_for_preview_activity().await;
            queue(&history, NOTE)
        };
        let (result, delivery) = tokio::join!(submit_in_mode(app, INITIAL, true, &[]), enqueue);
        result.unwrap();
        delivery
    })
}

#[test]
fn same_turn_steers_follow_live_previews_preserve_order_and_settle_usage_once() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-live");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let attachment_dir = assets_dir_for_history(&history).join("attachments");
        fs::create_dir_all(&attachment_dir).unwrap();
        let image = attachment_dir.join("note 🦀.png");
        fs::write(&image, "fixture image").unwrap();
        let note_with_image = format!("Image note [[image:{}]]", image.display());
        let first_image = fixture.root.join("first image.png");
        fs::write(&first_image, "fixture image").unwrap();
        let uploads = [("first image.png".to_owned(), first_image.clone())];
        let (ids, frames) = run(async {
            let enqueue = async {
                wait_for_preview_activity().await;
                [NOTE, NOTE, &note_with_image].map(|text| queue(&history, text))
            };
            let (result, ids) =
                tokio::join!(submit_in_mode(&mut app, INITIAL, true, &uploads), enqueue);
            result.unwrap();
            ids
        });
        flush_pending_usage_settlements(Instant::now() + Duration::from_secs(4), false).unwrap();
        let starts = fixture.wire("turn/start");
        assert_eq!(starts.len(), 1, "{backend:?}");
        assert_eq!(starts[0]["params"]["input"][0]["text"], INITIAL);
        assert_eq!(
            starts[0]["params"]["input"][1]["path"],
            first_image.to_str().unwrap()
        );
        let steers = fixture.wire("turn/steer");
        assert_eq!(steers.len(), 3);
        for (index, (sent, text)) in steers
            .iter()
            .zip([NOTE, NOTE, "Image note "])
            .enumerate()
        {
            assert_eq!(sent["params"]["expectedTurnId"], "active-turn");
            assert_eq!(sent["params"]["input"][0]["text"], text);
            if backend == BackendId::CODEX {
                assert_eq!(sent["params"]["clientUserMessageId"], ids[index]);
            }
        }
        if backend == BackendId::TRAECLI {
            let submissions: rust_tools::commonw::FastSet<_> = steers
                .iter()
                .map(|sent| sent["params"]["submissionId"].as_str().unwrap())
                .collect();
            assert_eq!(submissions.len(), 3);
        }
        assert_eq!(
            steers[2]["params"]["input"][1]["path"],
            image.to_str().unwrap()
        );

        let rows = fixture.rows(&app);
        let text: Vec<_> = rows
            .iter()
            .map(|r| r.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            text,
            [
                INITIAL,
                "Preview 🧭",
                NOTE,
                "Reply 1 🦀",
                NOTE,
                "Reply 2 🦀",
                &note_with_image,
                "Reply 3 🦀",
            ]
        );
        for (index, id) in ids.iter().enumerate() {
            let note = &rows[index * 2 + 2];
            assert_eq!(proxy_side_note_author(&note.message), Some("user"));
            assert_eq!(
                proxy_side_note_message_id(&history, id, "user").unwrap(),
                Some(note.message_id),
            );
        }
        for pair in rows.chunks_exact(2) {
            assert_eq!(pair[1].proxy_input_message_id, Some(pair[0].message_id));
            let utf16 = pair[1]
                .message
                .content
                .as_str()
                .unwrap()
                .encode_utf16()
                .count();
            assert_eq!(
                pair[1].proxy_activity_offsets.as_deref(),
                Some([utf16].as_slice())
            );
        }
        let live_notes: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .map(|(_, data)| data.parse::<i64>().unwrap())
            .collect();
        assert_eq!(
            live_notes,
            [rows[2].message_id, rows[4].message_id, rows[6].message_id]
        );
        let first_preview = frames
            .iter()
            .position(|(kind, _)| *kind == ServeLiveKind::ProxyActivity)
            .unwrap();
        let first_note = frames
            .iter()
            .position(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .unwrap();
        assert!(first_preview < first_note);
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        let usage = app.os.lock().unwrap().llm_usage_drain_since(0);
        assert_eq!(usage.len(), 1);
        assert_eq!(
            (usage[0].prompt_tokens, usage[0].completion_tokens),
            (20, 7)
        );
        assert_eq!(
            (usage[0].cached_prompt_tokens, usage[0].reasoning_tokens),
            (3, 2)
        );
        let receipt = usage[0].attribution.receipt.as_ref().unwrap();
        assert_eq!(receipt.turn_id, "active-turn");
        assert_eq!(receipt.backend, backend.as_str());
    }
}

#[test]
fn terminal_steer_race_runs_an_unwritten_note_in_the_next_turn() {
    for (backend, scenario) in [
        (BackendId::CODEX, "serve-race"),
        (BackendId::TRAECLI, "serve-race"),
        (BackendId::CODEX, "serve-follow-up-history"),
    ] {
        let fixture = Fixture::new(backend, scenario);
        let mut app = fixture.app();
        queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        let rows = fixture.rows(&app);
        let text: Vec<_> = rows
            .iter()
            .map(|r| r.message.content.as_str().unwrap())
            .collect();
        assert_eq!(text, [INITIAL, "Preview 🧭", NOTE, "Queued reply"]);
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        if scenario == "serve-follow-up-history" {
            assert_eq!(fixture.wire("thread/read").len(), 2);
        }
        assert!(
            list_pending_web_side_notes(&app.session_history_file)
                .unwrap()
                .is_empty()
        );
        assert!(
            read_proxy_delivery_attempt(&app.session_history_file)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn proxy_accepts_steer_during_an_admitted_follow_up_turn() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-follow-up-steer");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        queue(&history, NOTE);
        let next_note = "Arrived during the follow-up";
        let (result, _) = run(async {
            let enqueue = async {
                fixture.wait_for("follow-up-preview").await;
                push_web_side_note(&history, next_note).unwrap();
            };
            let (result, ()) = tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), enqueue);
            result
        });
        result.unwrap();
        let starts = fixture.wire("turn/start");
        let steers = fixture.wire("turn/steer");
        assert_eq!(starts.len(), 2);
        assert_eq!(steers.len(), 2);
        assert_eq!(steers[1]["params"]["expectedTurnId"], "queued-turn");
        assert_eq!(steers[1]["params"]["input"][0]["text"], next_note);
        let rows = fixture.rows(&app);
        let transcript: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            transcript,
            [
                INITIAL,
                "Preview 🧭",
                NOTE,
                "Queued reply",
                next_note,
                "Steered reply",
            ]
        );
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        assert_eq!(rows[5].proxy_input_message_id, Some(rows[4].message_id));
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
    }
}

#[test]
fn proxy_missing_thread_releases_pending_delivery_and_retries_on_next_submission() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-missing-thread");
        let mut app = fixture.app();
        let old_thread = uuid::Uuid::new_v4().to_string();
        let replacement = fs::read_to_string(fixture.root.join("thread-id")).unwrap();
        let cwd = runtime_ctx::effective_cwd().unwrap();
        let identity = identity(&app).unwrap();
        save_proxy_thread(&mut app, &cwd, &identity, Some(&old_thread), true).unwrap();
        let history = app.session_history_file.clone();
        let previous = append_serve_input(&app, "Previous input", backend, &[]).unwrap();
        let delivery_id = queue(&history, NOTE);
        let attempt = ProxyDeliveryAttempt {
            backend: backend.as_str().to_owned(),
            thread_id: old_thread.clone(),
            turn_id: Some("previous-turn".to_owned()),
            delivery_id: delivery_id.clone(),
            submission_id: (backend == BackendId::TRAECLI).then(|| uuid::Uuid::new_v4().to_string()),
        };
        begin_proxy_delivery_attempt(&history, &attempt).unwrap();
        let metadata = ProxyReplyMetadata {
            input_message_id: Some(previous),
            ..Default::default()
        };
        let prefix = "Confirmed reply prefix";
        if backend == BackendId::CODEX {
            let mut draft = reply::Reply::new(Some(previous));
            draft.complete_message("prefix".to_owned(), prefix);
            draft.complete_message("unconfirmed".to_owned(), "Unconfirmed old reply");
            save_proxy_delivery_reply(
                &history,
                &attempt,
                prefix,
                metadata,
                draft.pending_draft(false).unwrap(),
            )
            .unwrap();
        } else {
            append_proxy_reply(&history, None, prefix.to_owned(), metadata).unwrap();
        }
        let prefix_id = fixture.rows(&app)[1].message_id;

        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        let rows = fixture.rows(&app);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[2].message.content, INITIAL);
        assert_eq!(rows[3].message.content, "Preview 🧭");
        assert_eq!(rows[1].message_id, prefix_id);
        assert_eq!(rows[1].message.content, prefix);
        assert_eq!(
            fixture.wire("thread/resume")[0]["params"]["threadId"],
            old_thread
        );
        assert_eq!(fixture.wire("thread/start").len(), 1);
        let starts = fixture.wire("turn/start");
        assert_eq!(starts.len(), 1);
        assert_eq!(starts[0]["params"]["threadId"], replacement);
        assert_eq!(starts[0]["params"]["input"][0]["text"], INITIAL);
        assert!(fixture.wire("turn/steer").is_empty());
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
        let notes = list_pending_web_side_notes(&history).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery_id.as_str()));
        assert_eq!(proxy_side_note_message_id(&history, &delivery_id, "user").unwrap(), None);
        assert!(frames.iter().all(|(kind, _)| *kind != ServeLiveKind::ProxySideNote));

        let mut reopened = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
        result.unwrap();
        assert_eq!(fixture.wire("thread/start").len(), 1);
        let resumes = fixture.wire("thread/resume");
        assert_eq!(resumes.len(), 2);
        assert_eq!(resumes[1]["params"]["threadId"], replacement);
        let steers = fixture.wire("turn/steer");
        assert_eq!(steers.len(), 1);
        assert_eq!(steers[0]["params"]["threadId"], replacement);
        assert_eq!(steers[0]["params"]["input"][0]["text"], NOTE);
        if let Some(old_submission) = &attempt.submission_id {
            assert_ne!(steers[0]["params"]["submissionId"], old_submission.as_str());
        } else {
            assert_eq!(steers[0]["params"]["clientUserMessageId"], delivery_id);
        }
        let rows = fixture.rows(&reopened);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            contents,
            [
                "Previous input",
                prefix,
                INITIAL,
                "Preview 🧭",
                "Continue",
                "Resumed reply",
                NOTE,
                "Accepted note 1",
            ]
        );
        assert_eq!(rows[1].message_id, prefix_id);
        assert_eq!(rows[1].proxy_input_message_id, Some(previous));
        assert_eq!(rows[7].proxy_input_message_id, Some(rows[6].message_id));
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery_id, "user").unwrap(),
            Some(rows[6].message_id)
        );
        assert_eq!(
            frames.iter().filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote).count(),
            1
        );
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
    }
}

#[test]
fn proxy_legacy_startup_relays_explicit_input_and_retains_pending_note() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-legacy");
        let mut app = fixture.app();
        let saved_thread = fs::read_to_string(fixture.root.join("thread-id")).unwrap();
        let cwd = runtime_ctx::effective_cwd().unwrap();
        let identity = identity(&app).unwrap();
        save_proxy_thread(&mut app, &cwd, &identity, Some(&saved_thread), true).unwrap();
        let delivery_id = queue(&app.session_history_file, NOTE);
        let attempt = ProxyDeliveryAttempt {
            backend: backend.as_str().to_owned(),
            thread_id: saved_thread,
            turn_id: Some("previous-turn".to_owned()),
            delivery_id: delivery_id.clone(),
            submission_id: (backend == BackendId::TRAECLI).then(|| uuid::Uuid::new_v4().to_string()),
        };
        begin_proxy_delivery_attempt(&app.session_history_file, &attempt).unwrap();

        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        let rows = fixture.rows(&app);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].message.content, INITIAL);
        assert_eq!(rows[1].message.content, "Legacy reply");
        let calls = fixture.wire("exec");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["prompt"], INITIAL);
        assert_eq!(
            read_proxy_delivery_attempt(&app.session_history_file).unwrap(),
            Some(attempt)
        );
        let notes = list_pending_web_side_notes(&app.session_history_file).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery_id.as_str()));
    }
}

#[test]
fn proxy_startup_fallback_leaves_unreserved_notes_queued() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-legacy");
        let mut app = fixture.app();
        let delivery_id = queue(&app.session_history_file, NOTE);
        let history = app.session_history_file.clone();
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());

        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        let calls = fixture.wire("exec");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["prompt"], INITIAL);
        let rows = fixture.rows(&app);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].message.content, INITIAL);
        assert_eq!(rows[1].message.content, "Legacy reply");
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        let notes = list_pending_web_side_notes(&history).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery_id.as_str()));
    }
}

#[test]
fn proxy_unwritten_follow_up_is_released_after_complete_codex_history() {
    for (scenario, held) in [
        ("serve-deferred-unwritten", false),
        ("serve-deferred-unwritten-paginated", false),
        ("serve-deferred-unwritten-partial", true),
        ("serve-deferred-unwritten-acked", false),
        ("serve-deferred-unwritten-acked-partial", true),
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let delivery = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        let history = &app.session_history_file;
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_eq!(fixture.wire("thread/resume").len(), 1);
        if scenario.ends_with("-paginated") {
            assert_eq!(fixture.wire("thread/items/list").len(), 3);
        } else {
            assert_eq!(fixture.wire("thread/read").len(), 2);
        }
        assert_eq!(
            read_proxy_delivery_attempt(history).unwrap().is_some(),
            held
        );
        assert!(
            proxy_side_note_message_id(history, &delivery, "user")
                .unwrap()
                .is_none()
        );
        let notes = list_pending_web_side_notes(history).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].delivery_id.as_deref(), Some(delivery.as_str()));
    }
}

#[test]
fn proxy_explicit_upload_persists_its_capture_and_strips_backend_placeholder() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-upload");
    let mut app = fixture.app();
    let assets = assets_dir_for_history(&app.session_history_file);
    let image = assets.join("attachments/capture/0.png");
    fs::create_dir_all(image.parent().unwrap()).unwrap();
    fs::write(&image, "fixture image").unwrap();
    fs::write(assets.join("shot.png"), "shadow image").unwrap();
    let uploads = [("shot.png".to_owned(), image.clone())];
    let prompt = "Review [[image:shot.png]]";

    run(submit_in_mode(&mut app, prompt, true, &uploads))
        .0
        .unwrap();
    let starts = fixture.wire("turn/start");
    assert_eq!(starts[0]["params"]["input"][0]["text"], "Review ");
    assert_eq!(
        starts[0]["params"]["input"][1]["path"],
        image.to_str().unwrap()
    );
    let rows = fixture.rows(&app);
    assert_eq!(rows[0].message.content, prompt);
    assert_eq!(
        proxy_input_images(&rows[0].message).unwrap(),
        [ProxyInputImage {
            name: "shot.png".to_owned(),
            asset: "attachments/capture/0.png".to_owned()
        },]
    );
}

const ADJACENT_IMAGE_PROMPT: &str = "Review [[[image:a.png]][image:b.png]] **bold**";
const ADJACENT_IMAGE_TEXT: &str = "Review [[image:b.png]] **bold**";

#[test]
fn proxy_inline_image_adjacent_brackets_use_original_marker_boundaries() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-upload");
    let assets = fixture.root.join("assets");
    let image = fixture.root.join("a.png");
    fs::write(&image, b"fixture image").unwrap();
    let prepare = |prompt| prepare_proxy_input(prompt, &[], &fixture.root, &assets).unwrap();

    let without_b = prepare(ADJACENT_IMAGE_PROMPT);
    assert_eq!(without_b.text, ADJACENT_IMAGE_TEXT);
    assert_eq!(without_b.paths, [image.clone()]);

    fs::write(fixture.root.join("b.png"), b"fixture image").unwrap();
    let with_b = prepare(ADJACENT_IMAGE_PROMPT);
    assert_eq!(with_b.text, ADJACENT_IMAGE_TEXT);
    assert_eq!(with_b.paths, [image.clone()]);

    let prompt =
        "图 [ordinary] [[literal]] [[image:a.png]][[image:./a.png]] **bold** [[image:unfinished";
    let prepared = prepare(prompt);
    assert_eq!(
        prepared.text,
        "图 [ordinary] [[literal]]  **bold** [[image:unfinished"
    );
    assert_eq!(prepared.paths, [image]);
}

#[test]
fn proxy_inline_image_adjacent_brackets_reach_app_server_and_exec_with_original_history() {
    for (scenario, b_exists) in [("serve-upload", true), ("serve-legacy", false)] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let image = fixture.root.join("a.png");
        fs::write(&image, b"fixture image").unwrap();
        if b_exists {
            fs::write(fixture.root.join("b.png"), b"fixture image").unwrap();
        }

        let (result, frames) = run(runtime_ctx::SUBAGENT_CWD.scope(
            fixture.root.clone(),
            submit_in_mode(&mut app, ADJACENT_IMAGE_PROMPT, true, &[]),
        ));
        result.unwrap();
        assert!(
            frames
                .iter()
                .all(|(kind, _)| *kind != ServeLiveKind::RequestError),
            "{scenario}: {frames:?}"
        );
        assert_eq!(fixture.rows(&app)[0].message.content, ADJACENT_IMAGE_PROMPT);

        if scenario == "serve-upload" {
            let starts = fixture.wire("turn/start");
            assert_eq!(starts.len(), 1);
            let input = starts[0]["params"]["input"].as_array().unwrap();
            assert_eq!(input[0]["text"], ADJACENT_IMAGE_TEXT);
            assert_eq!(input.len(), 2);
            assert_eq!(input[1]["type"], "localImage");
            assert_eq!(input[1]["path"], image.to_str().unwrap());
        } else {
            let calls = fixture.wire("exec");
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0]["prompt"], ADJACENT_IMAGE_TEXT);
            let args = calls[0]["argv"].as_array().unwrap();
            let images: Vec<_> = args
                .windows(2)
                .filter(|pair| pair[0] == "--image")
                .map(|pair| pair[1].as_str().unwrap())
                .collect();
            assert_eq!(images, [image.to_str().unwrap()]);
        }
    }
}

#[test]
fn proxy_inline_images_resolve_from_effective_cwd_and_assets_in_first_reference_order() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-upload");
    let mut app = fixture.app();
    let cwd = fixture.root.join("workspace");
    let assets = assets_dir_for_history(&app.session_history_file);
    let relative = cwd.join("nested/relative image.png");
    let absolute = fixture.root.join("absolute.png");
    let old_asset = assets.join("old.png");
    let bare = cwd.join("bare.png");
    fs::create_dir_all(relative.parent().unwrap()).unwrap();
    fs::create_dir_all(&assets).unwrap();
    for path in [&relative, &absolute, &old_asset, &bare] {
        fs::write(path, "fixture image").unwrap();
    }
    fs::write(assets.join("bare.png"), "shadow asset").unwrap();

    for (invalid, expected_error) in [
        ("Read [[image:nested/missing.png]]", "nested/missing.png"),
        ("Read [[image: ]] [[image:old.png]]", "empty path"),
    ] {
        let (result, frames) = run(runtime_ctx::SUBAGENT_CWD.scope(
            cwd.clone(),
            submit_in_mode(&mut app, invalid, true, &[]),
        ));
        result.unwrap();
        assert!(frames.iter().any(|(kind, detail)| {
            *kind == ServeLiveKind::RequestError && detail.contains(expected_error)
        }));
    }
    assert!(!fixture.root.join("opened").exists());
    assert!(fixture.rows(&app).is_empty());

    let asset_link = assets.join("escape.png");
    std::os::unix::fs::symlink(&absolute, &asset_link).unwrap();
    assert_eq!(
        prepare_proxy_input("[[image:escape.png]]", &[], &cwd, &assets)
            .unwrap_err()
            .kind(),
        io::ErrorKind::PermissionDenied,
    );

    let prompt = format!(
        "Read [[image:{}]] and [[image:old.png]]\n[[image:nested/relative image.png]]\
         [[image:old.png]][[image:./nested/relative image.png]][[image:bare.png]]",
        absolute.display(),
    );
    run(runtime_ctx::SUBAGENT_CWD.scope(cwd, submit_in_mode(&mut app, &prompt, true, &[])))
        .0
        .unwrap();
    let starts = fixture.wire("turn/start");
    let input = starts[0]["params"]["input"].as_array().unwrap();
    assert_eq!(input[0]["text"], "Read  and \n");
    assert_eq!(fixture.rows(&app)[0].message.content, prompt);
    let paths: Vec<_> = input[1..]
        .iter()
        .map(|value| {
            assert_eq!(value["type"], "localImage");
            Path::new(value["path"].as_str().unwrap())
        })
        .collect();
    assert_eq!(paths, [absolute, old_asset, relative, bare]);
}

#[test]
fn proxy_truncate_retries_unconfirmed_side_notes_on_the_new_thread() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-live");
    let mut app = fixture.app();
    let cwd = runtime_ctx::effective_cwd().unwrap();
    let old_thread = uuid::Uuid::new_v4().to_string();
    let identity = identity(&app).unwrap();
    save_proxy_thread(&mut app, &cwd, &identity, Some(&old_thread), true).unwrap();
    let history = app.session_history_file.clone();
    append_serve_input(&app, "Earlier confirmed input", identity.backend, &[]).unwrap();
    append_proxy_reply(
        &history,
        None,
        "Earlier answer".into(),
        ProxyReplyMetadata::default(),
    )
    .unwrap();
    let removed = append_serve_input(&app, "Discarded input", identity.backend, &[]).unwrap();
    let ids = ["retry this note", "second note", "third note"]
        .map(|text| queue(&app.session_history_file, text));
    let attempt = ProxyDeliveryAttempt {
        backend: identity.backend.as_str().to_owned(),
        thread_id: old_thread,
        turn_id: Some("discarded-turn".to_owned()),
        delivery_id: ids[0].clone(),
        submission_id: None,
    };
    begin_proxy_delivery_attempt(&history, &attempt).unwrap();
    save_proxy_delivery_reply(
        &history,
        &attempt,
        "Discarded prefix",
        ProxyReplyMetadata {
            input_message_id: Some(removed),
            ..Default::default()
        },
        Value::Null,
    )
    .unwrap();

    truncate_history_messages(&history, 2).unwrap();
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
    app.proxy_mode = None;
    restore_serve_mode(&mut app).unwrap();
    run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();

    assert_eq!(fixture.wire("thread/start").len(), 1);
    assert!(fixture.wire("thread/resume").is_empty());
    let steers = fixture.wire("turn/steer");
    assert_eq!(steers.len(), ids.len());
    for (steer, id) in steers.iter().zip(&ids) {
        assert_eq!(steer["params"]["clientUserMessageId"], id.as_str());
        assert!(
            proxy_side_note_message_id(&history, id, "user")
                .unwrap()
                .is_some()
        );
    }
    let rows = fixture.rows(&app);
    assert_eq!(rows[0].message.content, "Earlier confirmed input");
    assert_eq!(rows[1].message.content, "Earlier answer");
    assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
}

#[test]
fn proxy_stop_interrupts_the_active_turn() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-stop");
        let mut app = fixture.app();
        let cancel = app.cancel_stream.clone();
        run(async {
            let stop = async {
                fixture.wait_for("preview").await;
                cancel.store(true, Ordering::Release);
            };
            let (result, ()) = tokio::join!(submit_in_mode(&mut app, INITIAL, true, &[]), stop);
            result.unwrap();
        });
        assert_eq!(fixture.wire("turn/interrupt").len(), 1);
        assert_eq!(fixture.wire("turn/start").len(), 1);
        assert_eq!(fixture.rows(&app)[1].message.content, "Preview 🧭");
    }
}

#[test]
fn proxy_steer_auth_error_keeps_the_note_waiting() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-auth");
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        assert!(
            frames
                .iter()
                .any(|(kind, text)| *kind == ServeLiveKind::RequestError
                    && text.contains("Cannot obtain login state"))
        );
        assert_eq!(fixture.wire("turn/start").len(), 1);
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        let pending = list_pending_web_side_notes(&app.session_history_file).unwrap();
        assert_eq!(pending[0].delivery_id.as_deref(), Some(id.as_str()));
        assert!(
            read_proxy_delivery_attempt(&app.session_history_file)
                .unwrap()
                .is_none()
        );
        assert_eq!(fixture.rows(&app).len(), 2);
    }
}

#[test]
fn proxy_steer_method_rejection_releases_the_queue_for_the_next_prompt() {
    let fixture = Fixture::new(BackendId::TRAECLI, "serve-steer-method-missing");
    let mut app = fixture.app();
    let first = queue(&app.session_history_file, NOTE);
    let history = app.session_history_file.clone();
    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
    result.unwrap();
    assert!(
        frames.iter().any(|(kind, text)| {
            *kind == ServeLiveKind::RequestError && text.contains("-32601")
        })
    );
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    let queued = list_pending_web_side_notes(&history).unwrap();
    assert_eq!(queued.len(), 1);
    assert_eq!(queued[0].delivery_id.as_deref(), Some(first.as_str()));
    assert!(
        proxy_side_note_message_id(&history, &first, "user")
            .unwrap()
            .is_none()
    );

    let later_note = "A later note";
    let second = queue(&app.session_history_file, later_note);
    let mut resumed = fixture.app();
    run(submit_in_mode(&mut resumed, "Continue", true, &[]))
        .0
        .unwrap();
    let starts = fixture.wire("turn/start");
    assert_eq!(starts.len(), 2);
    assert_eq!(starts[1]["params"]["input"][0]["text"], "Continue");
    let steers = fixture.wire("turn/steer");
    assert_eq!(steers.len(), 3);
    assert_eq!(steers[1]["params"]["input"][0]["text"], NOTE);
    assert_eq!(steers[2]["params"]["input"][0]["text"], later_note);
    assert!(list_pending_web_side_notes(&history).unwrap().is_empty());
    assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
    for id in [first, second] {
        assert!(
            proxy_side_note_message_id(&history, &id, "user")
                .unwrap()
                .is_some()
        );
    }
}

#[test]
fn proxy_codex_history_owns_reply_and_activity_on_each_side_of_the_steer() {
    for scenario in [
        "serve-history-output",
        "serve-disconnect-output",
        "serve-disconnect-output-paginated",
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();

        let rows = fixture.rows(&app);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            contents,
            [
                INITIAL,
                "Preview 🧭\n\nBefore admission",
                NOTE,
                "After steer 🚀",
            ],
            "{scenario}"
        );
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(rows[1].proxy_activity, ["[codex] command: printf preview"]);
        assert_eq!(rows[1].proxy_activity_offsets, Some(vec![10]));
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        assert_eq!(rows[3].proxy_activity, ["[codex] command: printf after"]);
        assert_eq!(rows[3].proxy_activity_offsets, Some(vec![14]));
        assert_eq!(
            proxy_side_note_message_id(&app.session_history_file, &id, "user").unwrap(),
            Some(rows[2].message_id),
        );
        assert!(
            list_pending_web_side_notes(&app.session_history_file)
                .unwrap()
                .is_empty()
        );
        assert_eq!(fixture.wire("turn/steer").len(), 1);
    }
}

#[test]
fn proxy_codex_disconnect_preserves_the_preceding_reply_delta() {
    for scenario in [
        "serve-disconnect-output-delta",
        "serve-disconnect-output-delta-paginated",
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();

        let rows = fixture.rows(&app);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(
            contents,
            [INITIAL, "Preview 🧭\n\nBefore admission", NOTE, "After steer 🚀"],
            "{scenario}"
        );
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(rows[1].proxy_activity_offsets, Some(vec![10]));
        assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
        assert_eq!(
            proxy_side_note_message_id(&app.session_history_file, &id, "user").unwrap(),
            Some(rows[2].message_id)
        );
        assert_eq!(fixture.wire("thread/resume").len(), 1);
    }
}

#[test]
fn proxy_codex_summary_with_note_does_not_assign_the_buffered_suffix() {
    for scenario in [
        "serve-history-output-partial",
        "serve-disconnect-output-partial",
    ] {
        let fixture = Fixture::new(BackendId::CODEX, scenario);
        let mut app = fixture.app();
        let (id, frames) = submit_with_note_after_preview(&mut app);

        let rows = fixture.rows(&app);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        assert_eq!(contents, [INITIAL, "Preview 🧭"], "{scenario}");
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(rows[1].proxy_activity, ["[codex] command: printf preview"]);
        let history = &app.session_history_file;
        let pending = list_pending_web_side_notes(history).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].delivery_id.as_deref(), Some(id.as_str()));
        assert_eq!(
            read_proxy_delivery_attempt(history).unwrap().unwrap().delivery_id,
            id
        );
        assert_eq!(proxy_side_note_message_id(history, &id, "user").unwrap(), None);
        assert!(frames.iter().any(|(kind, text)| {
            *kind == ServeLiveKind::RequestError && text.contains("awaiting delivery confirmation")
        }));
        assert_eq!(fixture.wire("turn/start").len(), 1);
        assert_eq!(fixture.wire("thread/read").len(), 1);
    }
}

#[test]
fn proxy_codex_recovery_replaces_all_commands_under_the_original_input() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-disconnect-output-command-only");
    let mut app = fixture.app();
    let delivery = queue(&app.session_history_file, NOTE);
    let (result, frames) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
    result.unwrap();

    let rows = fixture.rows(&app);
    let contents: Vec<_> = rows
        .iter()
        .map(|row| row.message.content.as_str().unwrap())
        .collect();
    assert_eq!(contents, [INITIAL, "", NOTE, ""]);
    assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
    assert!(rows[1].proxy_activity.is_empty());
    assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
    assert_eq!(rows[3].proxy_activity, ["[codex] command: printf after"]);
    assert_eq!(rows[3].proxy_activity_offsets, Some(vec![0]));

    let preview = frames
        .iter()
        .find(|(kind, _)| *kind == ServeLiveKind::ProxyActivity)
        .unwrap();
    let preview: Value = serde_json::from_str(&preview.1).unwrap();
    assert_eq!(preview["proxy_input_message_id"], rows[0].message_id);
    assert_eq!(preview["text"], rows[3].proxy_activity[0]);
    let notes: Vec<_> = frames
        .iter()
        .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
        .map(|(_, data)| data.parse::<i64>().unwrap())
        .collect();
    assert_eq!(notes, [rows[2].message_id]);
    assert_eq!(
        proxy_side_note_message_id(&app.session_history_file, &delivery, "user").unwrap(),
        Some(rows[2].message_id),
    );
    assert_eq!(fixture.wire("turn/steer").len(), 1);
}

#[test]
fn proxy_codex_recovery_restores_both_replies_after_summary_history() {
    for repeated_summary in [false, true] {
        let fixture = Fixture::new(BackendId::CODEX, "serve-disconnect-output-summary-to-full");
        let mut app = fixture.app();
        let history = app.session_history_file.clone();
        let (delivery, _) = submit_with_note_after_preview(&mut app);
        let prefix = fixture.rows(&app);
        assert_eq!(prefix.len(), 2);
        assert_eq!(prefix[1].message.content, "Preview 🧭");
        assert_eq!(
            prefix[1].proxy_activity,
            ["[codex] command: printf preview"]
        );
        assert_eq!(prefix[1].proxy_activity_offsets, Some(vec![10]));
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            None
        );
        assert_eq!(
            read_proxy_delivery_attempt(&history)
                .unwrap()
                .unwrap()
                .delivery_id,
            delivery
        );
        drop(app);

        fs::write(fixture.root.join("next-submission"), "").unwrap();
        if repeated_summary {
            let mut pending = fixture.app();
            run(submit_in_mode(&mut pending, "Still pending", true, &[]))
                .0
                .unwrap();
            assert_eq!(fixture.rows(&pending)[1].message.content, "Preview 🧭");
            assert_eq!(
                read_proxy_delivery_attempt(&history)
                    .unwrap()
                    .unwrap()
                    .delivery_id,
                delivery
            );
            assert_eq!(list_pending_web_side_notes(&history).unwrap().len(), 1);
            assert_eq!(
                proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
                None
            );
        }
        fs::write(fixture.root.join("full-history"), "").unwrap();
        let mut reopened = fixture.app();
        let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
        result.unwrap();

        let rows = fixture.rows(&reopened);
        let contents: Vec<_> = rows
            .iter()
            .map(|row| row.message.content.as_str().unwrap())
            .collect();
        let mut expected = vec![INITIAL, "Preview 🧭\n\nBefore admission"];
        if repeated_summary {
            expected.extend(["Still pending", "Resumed reply"]);
        }
        let note_index = expected.len();
        expected.extend([NOTE, "After steer 🚀", "Continue", "Resumed reply"]);
        assert_eq!(contents, expected);
        assert_eq!(rows[1].message_id, prefix[1].message_id);
        assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
        assert_eq!(
            rows[1].proxy_activity,
            [
                "[codex] command: printf preview",
                "[codex] command: printf before",
            ]
        );
        assert_eq!(rows[1].proxy_activity_offsets, Some(vec![10, 28]));
        let note = &rows[note_index];
        let following = &rows[note_index + 1];
        assert_eq!(following.proxy_input_message_id, Some(note.message_id));
        assert_eq!(following.proxy_activity, ["[codex] command: printf after"]);
        assert_eq!(following.proxy_activity_offsets, Some(vec![14]));
        let confirmations: Vec<_> = frames
            .iter()
            .filter(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
            .map(|(_, data)| data.parse::<i64>().unwrap())
            .collect();
        assert_eq!(confirmations, [note.message_id]);
        assert_eq!(
            proxy_side_note_message_id(&history, &delivery, "user").unwrap(),
            Some(note.message_id)
        );
        assert!(read_proxy_delivery_attempt(&history).unwrap().is_none());
        assert!(read_proxy_delivery_reply(&history).unwrap().is_none());
        assert!(list_pending_web_side_notes(&history).unwrap().is_empty());

        let (result, frames) = run(submit_in_mode(&mut reopened, "After recovery", true, &[]));
        result.unwrap();
        assert!(
            !frames
                .iter()
                .any(|(kind, _)| *kind == ServeLiveKind::ProxySideNote)
        );
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        assert_eq!(
            fixture.wire("thread/read").len(),
            2 + usize::from(repeated_summary)
        );
        let starts = fixture.wire("turn/start");
        let prompts: Vec<_> = starts
            .iter()
            .map(|start| start["params"]["input"][0]["text"].as_str().unwrap())
            .collect();
        let mut expected = vec![INITIAL];
        if repeated_summary {
            expected.push("Still pending");
        }
        expected.extend(["Continue", "After recovery"]);
        assert_eq!(prompts, expected);
    }
}

#[test]
fn proxy_disconnect_reconciles_codex_and_preserves_unconfirmed_traecli() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-disconnect");
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        let (result, _) = run(submit_in_mode(&mut app, INITIAL, true, &[]));
        result.unwrap();
        let history = &app.session_history_file;
        if backend == BackendId::CODEX {
            assert_eq!(fixture.wire("thread/resume").len(), 1);
            assert_eq!(fixture.wire("thread/read").len(), 1);
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_some()
            );
            assert!(read_proxy_delivery_attempt(history).unwrap().is_none());
            assert!(list_pending_web_side_notes(history).unwrap().is_empty());
        } else {
            let mut reopened = fixture.app();
            let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
            result.unwrap();
            assert!(
                frames
                    .iter()
                    .any(|(kind, text)| *kind == ServeLiveKind::RequestError
                        && text.contains("awaiting delivery confirmation"))
            );
            let attempt = read_proxy_delivery_attempt(history).unwrap().unwrap();
            assert_eq!(attempt.delivery_id, id);
            assert!(attempt.submission_id.is_some());
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_none()
            );
            assert_eq!(list_pending_web_side_notes(history).unwrap().len(), 1);
            assert_eq!(fixture.wire("thread/resume").len(), 1);
        }
        assert_eq!(fixture.wire("turn/steer").len(), 1);
    }
}

#[test]
fn proxy_traecli_keeps_completed_reply_when_steer_receipt_is_missing() {
    let fixture = Fixture::new(BackendId::TRAECLI, "serve-steer-missing-submission-result");
    let mut app = fixture.app();
    let history = app.session_history_file.clone();
    let (_, frames) = submit_with_note_after_preview(&mut app);
    assert!(frames.iter().any(|(kind, text)| {
        *kind == ServeLiveKind::RequestError
            && text.contains("app-server returned a different submission ID")
    }));
    assert!(
        frames
            .iter()
            .all(|(kind, _)| *kind != ServeLiveKind::ProxySideNote)
    );

    let pending = list_pending_web_side_notes(&history).unwrap();
    assert_eq!(pending.len(), 1);
    let delivery = pending[0].delivery_id.as_deref().unwrap();
    let attempt = read_proxy_delivery_attempt(&history).unwrap().unwrap();
    assert_eq!(attempt.delivery_id, delivery);
    assert!(attempt.submission_id.is_some());
    assert_eq!(
        proxy_side_note_message_id(&history, delivery, "user").unwrap(),
        None
    );

    let original = fixture.rows(&app);
    assert_eq!(original.len(), 2);
    assert_eq!(original[0].message.content, INITIAL);
    assert_eq!(original[1].message.content, "Preview 🧭\n\nFinal");
    assert_eq!(
        original[1].proxy_input_message_id,
        Some(original[0].message_id)
    );
    drop(app);

    let mut reopened = fixture.app();
    let (result, frames) = run(submit_in_mode(&mut reopened, "Continue", true, &[]));
    result.unwrap();
    assert!(frames.iter().any(|(kind, text)| {
        *kind == ServeLiveKind::RequestError && text.contains("awaiting delivery confirmation")
    }));
    assert!(
        frames
            .iter()
            .all(|(kind, _)| *kind != ServeLiveKind::ProxySideNote)
    );

    let rows = fixture.rows(&reopened);
    let contents: Vec<_> = rows
        .iter()
        .map(|row| row.message.content.as_str().unwrap())
        .collect();
    assert_eq!(
        contents,
        [INITIAL, "Preview 🧭\n\nFinal", "Continue", "Resumed reply"]
    );
    assert_eq!(rows[1].message_id, original[1].message_id);
    assert_eq!(rows[1].proxy_input_message_id, Some(rows[0].message_id));
    assert_eq!(rows[3].proxy_input_message_id, Some(rows[2].message_id));
    let pending = list_pending_web_side_notes(&history).unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].delivery_id.as_deref(), Some(delivery));
    assert_eq!(
        read_proxy_delivery_attempt(&history).unwrap().as_ref(),
        Some(&attempt)
    );
    assert_eq!(
        proxy_side_note_message_id(&history, delivery, "user").unwrap(),
        None
    );

    let starts = fixture.wire("turn/start");
    assert_eq!(starts.len(), 2);
    assert_eq!(starts[0]["params"]["input"][0]["text"], INITIAL);
    assert_eq!(starts[1]["params"]["input"][0]["text"], "Continue");
    let steers = fixture.wire("turn/steer");
    assert_eq!(steers.len(), 1);
    assert_eq!(steers[0]["params"]["input"][0]["text"], NOTE);
    assert_eq!(
        steers[0]["params"]["submissionId"].as_str(),
        attempt.submission_id.as_deref()
    );
    assert_eq!(fixture.wire("thread/resume").len(), 1);
}

#[test]
fn proxy_deferred_turn_disconnect_uses_the_same_delivery_recovery() {
    for backend in BACKENDS {
        let fixture = Fixture::new(backend, "serve-deferred-disconnect");
        let mut app = fixture.app();
        let id = queue(&app.session_history_file, NOTE);
        run(submit_in_mode(&mut app, INITIAL, true, &[])).0.unwrap();
        let history = &app.session_history_file;
        assert_eq!(fixture.wire("turn/start").len(), 2);
        assert_eq!(fixture.wire("turn/steer").len(), 1);
        if backend == BackendId::CODEX {
            assert_eq!(fixture.wire("thread/read").len(), 2);
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_some()
            );
            assert!(list_pending_web_side_notes(history).unwrap().is_empty());
            assert!(read_proxy_delivery_attempt(history).unwrap().is_none());
        } else {
            let attempt = read_proxy_delivery_attempt(history).unwrap().unwrap();
            assert_eq!(attempt.delivery_id, id);
            assert!(attempt.turn_id.is_none());
            assert!(attempt.submission_id.is_some());
            assert!(
                proxy_side_note_message_id(history, &id, "user")
                    .unwrap()
                    .is_none()
            );
        }
    }
}

#[test]
fn proxy_restart_recovers_a_codex_note_before_starting_a_new_turn() {
    let fixture = Fixture::new(BackendId::CODEX, "serve-reopen");
    let mut app = fixture.app();
    let delivery = queue(&app.session_history_file, NOTE);
    run(async {
        tokio::select! {
            _ = submit_in_mode(&mut app, INITIAL, true, &[]) => panic!("turn unexpectedly completed"),
            _ = fixture.wait_for("submitted") => {},
        }
    });
    assert!(
        read_proxy_delivery_attempt(&app.session_history_file)
            .unwrap()
            .is_some()
    );
    let mut reopened = fixture.app();
    run(submit_in_mode(&mut reopened, "Continue", true, &[]))
        .0
        .unwrap();
    let rows = fixture.rows(&reopened);
    let text: Vec<_> = rows
        .iter()
        .map(|r| r.message.content.as_str().unwrap())
        .collect();
    assert_eq!(text, [INITIAL, NOTE, "Continue", "Resumed reply"]);
    assert_eq!(fixture.wire("turn/steer").len(), 1);
    assert_eq!(fixture.wire("thread/resume").len(), 1);
    assert_eq!(
        proxy_side_note_message_id(&reopened.session_history_file, &delivery, "user").unwrap(),
        Some(rows[1].message_id),
    );
    assert!(
        list_pending_web_side_notes(&reopened.session_history_file)
            .unwrap()
            .is_empty()
    );
}
