use std::{fs, time::Duration};

use super::super::backend::ExecutionIdentity;
use super::events::{AppServerCompaction, AppServerEvent, AppServerEventKind};
use super::*;

const THREAD_ID: &str = "019b53f0-4331-7f61-b447-d1f86679d9e7";
const TEST_TIMEOUT: Duration = Duration::from_secs(10);

struct TestWorkspace {
    root: PathBuf,
    cwd: PathBuf,
}

impl TestWorkspace {
    fn new() -> Self {
        let root = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("app-server-test-{}", Uuid::new_v4()));
        let cwd = root.join("working dir");
        fs::create_dir_all(&cwd).unwrap();
        fs::create_dir(root.join("extra root")).unwrap();
        fs::write(root.join("thread-id"), THREAD_ID).unwrap();
        Self { root, cwd }
    }

    fn fixture_command(&self, backend: BackendId, scenario: &str) -> Command {
        let mut command = Command::new("python3");
        command
            .args([
                "-I",
                "-u",
                "-c",
                include_str!("fake_server.py"),
                backend.as_str(),
                scenario,
            ])
            .arg(&self.root)
            .env("APP_SERVER_FIXTURE_ENV", "inherited");
        command
    }

    async fn server(&self, backend: BackendId, scenario: &str) -> (AppServer, AppServerEvents) {
        let profile = backend.resolve().app_server_profile().unwrap();
        let mut command = self.fixture_command(backend, scenario);
        profile.configure(&mut command, &self.cwd);
        AppServer::initialize(backend, profile, self.cwd.clone(), command)
            .await
            .unwrap()
    }
}

impl Drop for TestWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn identity(backend: BackendId, model: Option<&str>) -> ExecutionIdentity {
    ExecutionIdentity {
        backend,
        model: model.unwrap_or("CLI default").to_owned(),
        worker_model_override: model.map(str::to_owned),
        reasoning_effort: Some("high".to_owned()),
        selection_explanation: String::new(),
    }
}

#[tokio::test]
async fn embedded_serve_fixture_reads_the_explicit_fixture_directory() {
    let workspace = TestWorkspace::new();
    let backend = BackendId::CODEX;
    let (server, _events) = workspace.server(backend, "serve-upload").await;
    let id = identity(backend, Some("fixture-model"));
    let launch = ProxyLaunch {
        cwd: &workspace.cwd,
        writable_roots: &[],
        images: &[],
        session_id: None,
        identity: &id,
    };
    let opened = tokio::time::timeout(TEST_TIMEOUT, server.open_thread(&launch, None))
        .await
        .unwrap()
        .unwrap();
    let AppServerThreadOpen::Ready(thread) = opened else {
        panic!("expected a fresh thread");
    };
    assert_eq!(thread.id, THREAD_ID);
    assert!(workspace.root.join("opened").is_file());

    let legacy = workspace
        .fixture_command(backend, "serve-legacy")
        .arg("exec")
        .output()
        .unwrap();
    assert!(
        legacy.status.success(),
        "{}",
        String::from_utf8_lossy(&legacy.stderr)
    );
    let frames = String::from_utf8(legacy.stdout).unwrap();
    let start: Value = serde_json::from_str(frames.lines().next().unwrap()).unwrap();
    assert_eq!(start["thread_id"], THREAD_ID);
}

async fn next(server: &AppServer, events: &mut AppServerEvents) -> AppServerEvent {
    events
        .next()
        .await
        .unwrap_or_else(|error| panic!("{error}\n{}", server.stderr_tail()))
}

async fn exercise_same_turn(backend: BackendId, scenario: &str) {
    use AppServerEventKind::*;
    let workspace = TestWorkspace::new();
    let (server, mut events) = workspace.server(backend, scenario).await;
    let extra_roots = [
        workspace.root.join("extra root"),
        workspace.cwd.join("inside"),
    ];
    let images = [workspace.cwd.join("initial image.png")];
    let note_images = [workspace.cwd.join("note 🦀.png")];
    let default = identity(backend, None);
    let launch = ProxyLaunch {
        cwd: &workspace.cwd,
        writable_roots: &extra_roots,
        images: &images,
        session_id: None,
        identity: &default,
    };
    let policy = json!("on-request");
    let AppServerThreadOpen::Ready(fresh) =
        server.open_thread(&launch, Some(&policy)).await.unwrap()
    else {
        panic!("expected a fresh thread");
    };
    assert_eq!(fresh.id, THREAD_ID);
    assert_eq!(fresh.model, "fixture-default");
    assert_eq!(fresh.usage_baseline, Some(events::zero_usage()));

    let chosen = identity(backend, Some("fixture-model"));
    let launch = ProxyLaunch {
        session_id: Some(&fresh.id),
        identity: &chosen,
        ..launch
    };
    let AppServerThreadOpen::Ready(thread) =
        server.open_thread(&launch, Some(&policy)).await.unwrap()
    else {
        panic!("expected a resumed thread");
    };
    assert_eq!(thread.id, fresh.id);
    assert_eq!(thread.model, "fixture-model");
    assert_eq!(
        thread.usage_baseline.and_then(|usage| usage.prompt_tokens),
        (backend == BackendId::TRAECLI).then_some(10),
    );
    let start = server.start_turn(
        &thread.id,
        "  first prompt\n🌱 ",
        launch.images,
        chosen.reasoning_effort.as_deref(),
        None,
    );
    let relay = async {
        let started = next(&server, &mut events).await;
        assert!(matches!(started.kind, TurnStarted));
        let active = started.turn;
        assert_eq!(active.thread_id, thread.id);
        let preview = next(&server, &mut events).await;
        assert_eq!(preview.turn, active);
        assert!(
            matches!(preview.kind, MessageDelta { item_id, delta } if item_id == "agent" && delta == "Draft 🦀")
        );

        for (item, expected, failed) in [
            ("cmd", "command: printf preview", false),
            ("cmd", "command: printf preview", true),
            ("file", "file change:", false),
            ("mcp", "tool fixture.read", true),
        ] {
            let event = next(&server, &mut events).await;
            assert_eq!(event.turn, active);
            assert!(matches!(
                event.kind,
                Activity { item_id, text, failed: actual }
                    if item_id == item && text.starts_with(expected) && actual == failed
            ));
        }

        // Both notes reach the already active turn, including when the
        // Codex turn/start response is still pending.
        for (index, images) in [(1, &[][..]), (2, note_images.as_slice())] {
            let delivery_id = format!("delivery-{index}");
            let id = server.new_steer_id(&delivery_id);
            let (ack, item) = tokio::join!(
                server.steer_turn(&active, "duplicate text", images, &id),
                next(&server, &mut events),
            );
            assert_eq!(ack.unwrap(), SteerOutcome::Acknowledged);
            assert_eq!(item.turn, active);
            let UserMessageStarted { item_id, client_id } = item.kind else {
                panic!("expected user item: {item:?}");
            };
            assert_eq!(item_id, format!("user-{index}"));
            assert_eq!(
                client_id,
                (backend == BackendId::CODEX).then_some(delivery_id)
            );
        }
        active
    };
    let (start, active) = tokio::join!(start, relay);
    let start = start.unwrap();
    assert_eq!(start.id, active);
    assert_eq!(start.status, AppServerTurnStatus::InProgress);

    let mut compaction = Vec::new();
    let mut reply = None;
    let mut previous = thread.usage_baseline;
    let mut deltas = Vec::new();
    let mut foreign_completions = 0;
    let mut retried = false;
    loop {
        let event = next(&server, &mut events).await;
        if event.turn != active {
            assert!(matches!(event.kind, TurnCompleted { .. }));
            foreign_completions += 1;
            continue;
        }
        match event.kind {
            Compaction(state) => compaction.push(state),
            Error {
                message,
                will_retry,
            } => {
                assert_eq!(message, "fixture transient error");
                retried = will_retry;
            }
            MessageCompleted { item_id, text } => {
                assert_eq!(item_id, "agent");
                reply = Some(text);
            }
            Usage(usage) => {
                if let Some(previous) = previous {
                    let delta = usage.delta_since(previous);
                    assert_eq!(delta, usage.last);
                    deltas.push((delta.prompt_tokens, delta.completion_tokens));
                }
                previous = Some(usage.total);
            }
            TurnCompleted { status, error } => {
                assert_eq!(status, AppServerTurnStatus::Completed);
                assert_eq!(error, None);
                break;
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(foreign_completions, 2);
    assert!(retried);
    assert_eq!(reply.as_deref(), Some("Final 🌱"));
    let mut expected_compaction = if backend == BackendId::TRAECLI {
        vec![AppServerCompaction::Waiting, AppServerCompaction::Ready]
    } else {
        Vec::new()
    };
    expected_compaction.extend([AppServerCompaction::Started, AppServerCompaction::Completed]);
    assert_eq!(compaction, expected_compaction);
    let expected_deltas = if backend == BackendId::TRAECLI {
        vec![(Some(10), Some(2)), (Some(12), Some(5))]
    } else {
        vec![(Some(12), Some(5))]
    };
    assert_eq!(deltas, expected_deltas);

    if backend == BackendId::CODEX {
        for index in [1, 2] {
            let item = server
                .steer_history(&thread, Some(&active.turn_id), &format!("delivery-{index}"))
                .await
                .unwrap();
            let following_items = if index == 1 {
                ["user-2".to_owned()].into_iter().collect()
            } else {
                FastSet::default()
            };
            assert_eq!(
                item,
                SteerHistory::Written {
                    item_id: format!("user-{index}"),
                    following_items,
                }
            );
        }
        assert_eq!(
            server
                .steer_history(&thread, Some(&active.turn_id), "wrong-turn")
                .await
                .unwrap(),
            SteerHistory::NotWritten
        );
        if scenario == "same-turn-paginated" {
            assert!(matches!(
                server.steer_history(&thread, Some(&active.turn_id), "missing").await,
                Err(AppServerError::Protocol(message)) if message.contains("cursor repeated"),
            ));
        }
    }

    assert!(matches!(
        server
            .start_turn(
                &thread.id,
                "unused",
                &[PathBuf::from("relative.png")],
                None,
                None
            )
            .await,
        Err(AppServerError::InvalidInput(_)),
    ));
    let second = server
        .start_turn(&thread.id, "interrupt me", &[], None, None)
        .await
        .unwrap();
    assert_eq!(second.id.turn_id, "second-turn");
    let started = next(&server, &mut events).await;
    assert_eq!(started.turn, second.id);
    assert!(matches!(started.kind, TurnStarted));
    server.interrupt_turn(&second.id).await.unwrap();
    let interrupted = next(&server, &mut events).await;
    assert_eq!(interrupted.turn, second.id);
    assert!(matches!(
        interrupted.kind,
        TurnCompleted {
            status: AppServerTurnStatus::Interrupted,
            ..
        }
    ));

    while !server.stderr_tail().contains("stderr-only diagnostic") {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn codex_steers_same_active_turn() {
    tokio::time::timeout(
        TEST_TIMEOUT,
        exercise_same_turn(BackendId::CODEX, "same-turn"),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn codex_steer_item_is_visible_in_paginated_history() {
    tokio::time::timeout(
        TEST_TIMEOUT,
        exercise_same_turn(BackendId::CODEX, "same-turn-paginated"),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn traecli_steers_same_active_turn() {
    tokio::time::timeout(
        TEST_TIMEOUT,
        exercise_same_turn(BackendId::TRAECLI, "same-turn"),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn resume_only_reports_missing_on_explicit_lookup_failure() {
    tokio::time::timeout(TEST_TIMEOUT, async {
        for backend in [BackendId::CODEX, BackendId::TRAECLI] {
            let workspace = TestWorkspace::new();
            let (server, _events) = workspace.server(backend, "resume-errors").await;
            let launch = ProxyLaunch {
                cwd: &workspace.cwd,
                writable_roots: &[],
                images: &[],
                session_id: Some(THREAD_ID),
                identity: &identity(backend, None),
            };
            assert!(matches!(
                server.open_thread(&launch, None).await,
                Ok(AppServerThreadOpen::Missing(_))
            ));
            let Err(AppServerError::Remote(auth)) = server.open_thread(&launch, None).await else {
                panic!("expected an authentication error");
            };
            assert_eq!(auth.code, -32600);
            for message in [
                "different thread",
                "different thread cwd",
                "host-access thread",
                "durable",
            ] {
                assert!(matches!(
                    server.open_thread(&launch, None).await,
                    Err(AppServerError::Protocol(actual)) if actual.contains(message),
                ));
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn rpc_terminal_error_wakes_pending_requests_and_event_reader() {
    tokio::time::timeout(TEST_TIMEOUT, async {
        for scenario in ["eof", "malformed"] {
            let workspace = TestWorkspace::new();
            let (server, mut events) = workspace.server(BackendId::CODEX, scenario).await;
            let (first, second, event) = tokio::join!(
                biased;
                server.rpc.request("first", json!({})),
                server.rpc.request("second", json!({})),
                events.next(),
            );
            let check = |error| match (scenario, error) {
                ("eof", AppServerError::Transport(message)) => assert_eq!(message, "stdout closed"),
                ("malformed", AppServerError::Protocol(message)) => {
                    assert!(message.contains("invalid JSON on stdout"))
                }
                (_, other) => panic!("unexpected {scenario} error: {other:?}"),
            };
            check(first.unwrap_err());
            check(second.unwrap_err());
            check(event.unwrap_err());
            check(server.rpc.request("first", json!({})).await.unwrap_err());
        }
    })
    .await
    .unwrap();
}

#[test]
fn steer_rejection_uses_reason_and_message_instead_of_error_code() {
    use SteerRejection::*;
    for (message, data, expected) in [
        ("no active turn to steer", Value::Null, Some(NoActiveTurn)),
        (
            "expected active turn id 'old' but found 'new'",
            Value::Null,
            Some(ExpectedTurnMismatch),
        ),
        ("cannot steer a review turn", Value::Null, Some(ReviewTurn)),
        (
            "cannot steer a compact turn",
            Value::Null,
            Some(CompactTurn),
        ),
        (
            "input rejected",
            json!({"rejectionKind": "noActiveTurn"}),
            Some(NoActiveTurn),
        ),
        (
            "input rejected",
            json!({"reason": "expectedTurnMismatch"}),
            Some(ExpectedTurnMismatch),
        ),
        (
            "input rejected",
            json!({"reason": "activeTurnNotSteerable", "turnKind": "compact"}),
            Some(CompactTurn),
        ),
        ("Cannot obtain login state", Value::Null, None),
        ("no active turn to steer", json!({"status": 403}), None),
        ("invalid input", Value::Null, None),
    ] {
        let error = RpcFailure {
            code: -32600,
            message: message.to_owned(),
            data,
        };
        assert_eq!(steer_rejection(&error), expected, "{error:?}");
    }
}

#[test]
fn steer_responses_correlate_submission_outcome_and_turn() {
    let turn = AppServerTurnId {
        thread_id: THREAD_ID.to_owned(),
        turn_id: "active".to_owned(),
    };
    let codex = BackendId::CODEX.resolve().app_server_profile().unwrap();
    assert!(matches!(
        codex.steer_outcome(
            json!({"turnId": "different"}),
            &turn,
            &codex.steer_id("delivery")
        ),
        Err(AppServerError::Protocol(_)),
    ));
    let trae = BackendId::TRAECLI.resolve().app_server_profile().unwrap();
    let id = trae.steer_id("delivery");
    assert_ne!(id, trae.steer_id("delivery"));
    let SteerId::SubmissionId(attempt) = id else {
        panic!("expected TraeCLI submission ID");
    };
    let valid = json!({
        "turnId": "active",
        "submissionResult": {"submissionId": attempt.to_string(), "turnId": "active", "outcome": "steered"},
    });
    assert_eq!(
        trae.steer_outcome(valid.clone(), &turn, &id).unwrap(),
        SteerOutcome::Acknowledged
    );
    for (field, wrong) in [
        ("/turnId", json!("different")),
        ("/submissionResult", Value::Null),
        (
            "/submissionResult/submissionId",
            json!(Uuid::new_v4().to_string()),
        ),
        ("/submissionResult/turnId", json!("different")),
        ("/submissionResult/outcome", json!("error")),
    ] {
        let mut result = valid.clone();
        *result.pointer_mut(field).unwrap() = wrong;
        assert!(
            matches!(
                trae.steer_outcome(result, &turn, &id),
                Err(AppServerError::Protocol(_))
            ),
            "{field}"
        );
    }
    let rejected = json!({
        "turnId": "active",
        "submissionResult": {"submissionId": attempt.to_string(), "outcome": "rejected", "rejectionKind": "noActiveTurn"},
    });
    assert_eq!(
        trae.steer_outcome(rejected, &turn, &id).unwrap(),
        SteerOutcome::Rejected(SteerRejection::NoActiveTurn),
    );
}
