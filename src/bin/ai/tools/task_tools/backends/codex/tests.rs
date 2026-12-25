use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, atomic::AtomicBool};
use std::time::{Duration, Instant};

use serde_json::json;

use crate::ai::{
    driver::{runtime_ctx, side_note},
    history::{
        CodexTaskLaunch, read_codex_task_launch, write_codex_task_launch,
        write_traecli_task_sandbox,
    },
    request::LlmUsageAccount,
    tools::task_tools::{
        BackendSandbox, CLI_DEFAULT_MODEL_LABEL, ExternalSubagentSpec, HOST_SANDBOX,
        exec::{ExecOutcome, ExecTimeouts},
        model_catalog::{CACHE_TTL, FAILURE_CACHE_TTL, ModelCache},
    },
};

use super::*;

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!("codex-backend-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root).unwrap();
        Self {
            root: root.canonicalize().unwrap(),
        }
    }

    fn history(&self) -> PathBuf {
        self.root.join("session.sqlite")
    }

    fn executable(&self, body: &str) -> PathBuf {
        let path = self.root.join("fake codex");
        fs::write(&path, format!("#!/bin/sh\nset -eu\n{body}\n")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
        path
    }

    fn spec(&self) -> ExternalSubagentSpec {
        ExternalSubagentSpec {
            prompt: "Task prompt.".to_owned(),
            cwd: self.root.clone(),
            workspace_allowed: true,
            agent_team_mode: false,
            parent_history: Some(self.history()),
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
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn thread_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

fn completed_turn(thread: &str) -> String {
    format!(
        r#"printf '%s\n' '{{"type":"thread.started","thread_id":"{thread}"}}' \
          '{{"type":"turn.started"}}' \
          '{{"type":"item.completed","item":{{"type":"agent_message","text":"done"}}}}' \
          '{{"type":"turn.completed","usage":{{"input_tokens":10,"cached_input_tokens":4,"output_tokens":6,"reasoning_output_tokens":2}}}}'"#
    )
}

async fn run(spec: &ExternalSubagentSpec, binary: &Path) -> Result<ExecOutcome, String> {
    exec::run_with_session(
        &PROFILE,
        spec,
        Arc::new(AtomicBool::new(false)),
        binary.to_str().unwrap(),
        ExecTimeouts::default(),
        None,
        None,
        None,
    )
    .await
}

#[tokio::test]
async fn codex_exec_argv_and_stdin_preserve_prompt() {
    let fixture = Fixture::new();
    let mut spec = fixture.spec();
    let cwd = fixture.root.join("cwd with spaces");
    fs::create_dir(&cwd).unwrap();
    spec.cwd = cwd.clone();
    spec.workspace_allowed = true;
    spec.agent_team_mode = true;
    spec.backend_sandbox = Some(BackendSandbox::WorkspaceWrite);
    spec.prompt = "Prompt with \"quotes\"\nand a literal \\n.\n".to_owned() + &"x".repeat(140_000);
    spec.skills = Some("<skill_instructions>Use task context.</skill_instructions>".to_owned());
    spec.agent_prompt = Some("Follow the selected agent instructions.".to_owned());
    spec.image_files = vec!["/tmp/image with spaces.png".to_owned()];
    spec.model = Some("vendor/model".to_owned());
    spec.reasoning_effort = Some("minimal".to_owned());
    spec.session_history_file = Some(fixture.root.join("store with spaces.sqlite"));
    spec.phase_slot = Some(runtime_ctx::new_subagent_progress_slot());
    let id = thread_id();
    let binary = fixture.executable(&format!(
        "printf '%s\\n' \"$@\" > args.txt\ncat > prompt.txt\n{}",
        completed_turn(&id)
    ));

    assert_eq!(run(&spec, &binary).await.unwrap().result, "done");
    let argv = fs::read_to_string(cwd.join("args.txt")).unwrap();
    let argv: Vec<_> = argv.lines().collect();
    assert_eq!(
        &argv[..5],
        [
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--sandbox",
            "workspace-write"
        ]
    );
    assert!(
        argv.windows(2)
            .any(|args| args == ["--cd", cwd.to_str().unwrap()])
    );
    assert!(
        argv.windows(2)
            .any(|args| args == ["--image", "/tmp/image with spaces.png"])
    );
    for flag in [
        "--no-subagents",
        "multi_agent",
        "multi_agent_v2",
        "--model=vendor/model",
        "--effort=minimal",
    ] {
        assert!(argv.contains(&flag), "{argv:?}");
    }
    assert!(
        argv.windows(2)
            .any(|args| args[0] == "-c" && args[1].contains("store with spaces.sqlite"))
    );
    assert_eq!(argv.last(), Some(&"-"));
    let stdin = fs::read_to_string(cwd.join("prompt.txt")).unwrap();
    assert_eq!(stdin, exec::args::prompt_payload(&spec));
    assert!(stdin.contains(&spec.prompt));
    assert!(stdin.contains(spec.skills.as_deref().unwrap()));
    assert!(stdin.contains(spec.agent_prompt.as_deref().unwrap()));
    assert!(stdin.contains("<context_checkpoint>"));
    assert_eq!(
        read_codex_task_launch(&fixture.history(), &id, true)
            .unwrap()
            .unwrap()
            .cwd,
        cwd
    );
}

#[tokio::test]
async fn codex_resume_keeps_sandbox_and_private_cwd() {
    let fixture = Fixture::new();
    let mut spec = fixture.spec();
    spec.workspace_allowed = false;
    spec.backend_sandbox = Some(BackendSandbox::WorkspaceWrite);
    let thread = thread_id();
    let output = completed_turn(&thread);
    let missing = fixture.root.join("not installed");
    assert!(
        run(&spec, &missing)
            .await
            .unwrap_err()
            .starts_with("failed to spawn codex:")
    );
    assert_eq!(
        fs::read_dir(fixture.root.join("session.assets/tmp/codex"))
            .unwrap()
            .count(),
        0
    );
    let bin = fixture.executable(&format!("cat >/dev/null\n{output}"));
    run(&spec, &bin).await.unwrap();
    let recorded = read_codex_task_launch(&fixture.history(), &thread.to_ascii_uppercase(), false)
        .unwrap()
        .unwrap();
    assert!(recorded.private_cwd);
    assert!(
        recorded
            .cwd
            .starts_with(fixture.root.join("session.assets/tmp/codex"))
    );
    assert!(recorded.cwd.is_dir());
    assert_eq!(recorded.sandbox, "workspace-write");

    spec.backend_sandbox = None;
    spec.resume_session = Some(thread.to_ascii_uppercase());
    spec.cwd = fixture.root.join("deleted old scratch");
    spec.skills = Some("initial skills".to_owned());
    spec.image_files = vec!["/tmp/original image.png".to_owned()];
    let bin = fixture.executable(&format!(
        "printf '%s\\n' \"$@\" > resumed-args.txt\ncat > follow-up.txt\n{output}"
    ));
    run(&spec, &bin).await.unwrap();
    let argv = fs::read_to_string(recorded.cwd.join("resumed-args.txt")).unwrap();
    assert!(argv.contains("--sandbox\nworkspace-write\n"), "{argv}");
    assert!(
        argv.ends_with(&format!("resume\n--all\n{thread}\n-\n")),
        "{argv}"
    );
    assert!(!argv.contains("--cd"), "{argv}");
    let follow_up = fs::read_to_string(recorded.cwd.join("follow-up.txt")).unwrap();
    assert!(follow_up.contains("/tmp/original image.png"));
    assert!(!follow_up.contains("initial skills"));

    let slot = Arc::new(Mutex::new(None));
    let guard =
        backend_session::BackendRunGuard::start(BackendId::CODEX, &thread, slot, Some(&thread))
            .unwrap();
    let case_variant = thread.to_ascii_uppercase();
    assert!(
        CodexBackend
            .continuation(&ContinueContext {
                continue_from: Some(&case_variant),
                parent_history: &fixture.history(),
                prompt: "Follow up",
            })
            .unwrap_err()
            .contains("active run")
    );
    drop(guard);

    fs::remove_dir_all(&recorded.cwd).unwrap();
    let error = run(&spec, &bin).await.unwrap_err();
    assert!(
        error.contains("private working directory is missing"),
        "{error}"
    );
}

#[test]
fn codex_team_resume_requires_its_own_launch_record() {
    let fixture = Fixture::new();
    let mut spec = fixture.spec();
    let thread = thread_id();
    spec.agent_team_mode = true;
    spec.resume_session = Some(thread.clone());
    write_traecli_task_sandbox(&fixture.history(), &thread, "workspace-write", true).unwrap();
    let launch = CodexTaskLaunch {
        sandbox: HOST_SANDBOX.to_owned(),
        cwd: fixture.root.clone(),
        private_cwd: false,
    };
    write_codex_task_launch(&fixture.history(), &thread, &launch, false).unwrap();
    assert!(
        launch::prepare(&spec)
            .err()
            .unwrap()
            .contains("no compatible sandbox record")
    );
    write_codex_task_launch(&fixture.history(), &thread, &launch, true).unwrap();
    assert_eq!(launch::prepare(&spec).unwrap().sandbox, HOST_SANDBOX);
    spec.agent_team_mode = false;
    assert!(
        launch::prepare(&spec)
            .err()
            .unwrap()
            .contains("host filesystem access")
    );

    let other = Fixture::new();
    let mut foreign = launch;
    let mut new_spec = other.spec();
    new_spec.workspace_allowed = false;
    let other_launch = launch::prepare(&new_spec).unwrap();
    foreign.cwd = other_launch.cwd.clone();
    foreign.private_cwd = true;
    foreign.sandbox = "read-only".to_owned();
    write_codex_task_launch(&fixture.history(), &thread, &foreign, true).unwrap();
    assert!(
        launch::prepare(&spec)
            .err()
            .unwrap()
            .contains("belongs to another session")
    );
}

#[tokio::test]
async fn codex_side_notes_survive_failed_spawn_and_consume_after_spawn() {
    let fixture = Fixture::new();
    let mut spec = fixture.spec();
    let thread = thread_id();
    let task_id = uuid::Uuid::new_v4().simple().to_string();
    backend_session::record_session(BackendId::CODEX, &task_id, Some(thread.clone()));
    let queue = side_note::side_note_file(&fixture.history(), Some(&task_id));
    fs::create_dir_all(queue.parent().unwrap()).unwrap();
    fs::write(
        &queue,
        format!(
            "{}\n{}\n",
            json!({"from":"user","content":"second note","ts":2,"target":task_id}),
            json!({"from":"user","content":"first note","ts":1,"target":task_id}),
        ),
    )
    .unwrap();
    let continuation = CodexBackend
        .continuation(&ContinueContext {
            continue_from: Some(&thread.to_ascii_uppercase()),
            parent_history: &fixture.history(),
            prompt: &spec.prompt,
        })
        .unwrap();
    (spec.resume_session, spec.prompt, spec.side_note_files) = continuation.into_parts();
    assert!(spec.prompt.find("first note") < spec.prompt.find("second note"));
    assert_eq!(spec.side_note_files, [queue.clone()]);
    let error = run(&spec, &fixture.root.join("missing executable"))
        .await
        .unwrap_err();
    assert!(error.starts_with("failed to spawn codex:"), "{error}");
    assert!(queue.is_file());

    let binary = fixture.executable(&format!("cat > resumed.txt\n{}", completed_turn(&thread)));
    run(&spec, &binary).await.unwrap();
    assert!(!queue.exists());
    assert_eq!(
        fs::read_to_string(fixture.root.join("resumed.txt")).unwrap(),
        spec.prompt
    );
    backend_session::forget_session(BackendId::CODEX, &task_id);
}

#[tokio::test]
async fn codex_completed_turn_with_retry_notice_delivers_prompt_once() {
    for exit_code in [0, 1] {
        let fixture = Fixture::new();
        let spec = fixture.spec();
        let thread = thread_id();
        let binary = fixture.executable(&format!(
            r#"
            cat >> prompts.txt
            printf '%s\n' '{{"type":"thread.started","thread_id":"{thread}"}}' \
              '{{"type":"turn.started"}}' \
              '{{"type":"error","message":"connection reset; retrying"}}' \
              '{{"type":"item.completed","item":{{"type":"agent_message","text":"recovered answer"}}}}' \
              '{{"type":"turn.completed"}}'
            exit {exit_code}
            "#,
        ));
        let result = run(&spec, &binary).await;
        assert_eq!(
            fs::read_to_string(fixture.root.join("prompts.txt")).unwrap(),
            spec.prompt,
            "exit {exit_code}: the runner sent the prompt more than once"
        );
        if exit_code == 0 {
            let outcome = result.unwrap();
            assert!(!outcome.is_error);
            assert_eq!(outcome.result, "recovered answer");
            assert_eq!(outcome.messages, ["recovered answer"]);
        } else {
            let error = result.unwrap_err();
            assert!(error.starts_with("codex exited with status"), "{error}");
            assert!(error.contains("connection reset; retrying"), "{error}");
        }
    }
}

#[tokio::test]
async fn codex_retries_transient_error_without_a_completed_turn() {
    let fixture = Fixture::new();
    let spec = fixture.spec();
    let thread = thread_id();
    let binary = fixture.executable(&format!(
        r#"
        if [ ! -e prompts.txt ]; then
            cat > prompts.txt
            printf '%s\n' '{{"type":"thread.started","thread_id":"{thread}"}}' \
              '{{"type":"turn.started"}}' \
              '{{"type":"error","message":"connection reset; retrying"}}'
            exit 0
        fi
        cat >> prompts.txt
        {}
        "#,
        completed_turn(&thread)
    ));
    let outcome = run(&spec, &binary).await.unwrap();
    assert_eq!(outcome.result, "done");
    assert_eq!(
        fs::read_to_string(fixture.root.join("prompts.txt")).unwrap(),
        spec.prompt.repeat(2)
    );
}

#[tokio::test]
async fn codex_failed_turn_keeps_partial_messages_and_usage() {
    let fixture = Fixture::new();
    let mut spec = fixture.spec();
    spec.phase_slot = Some(runtime_ctx::new_subagent_progress_slot());
    let thread = thread_id();
    let binary = fixture.executable(&format!(r#"
        printf '%s\n' started >> attempts.txt
        cat >/dev/null
        {}
        printf '%s\n' '{{"type":"turn.started"}}' \
          '{{"type":"error","message":"connection reset; retrying"}}' \
          '{{"type":"item.completed","item":{{"type":"agent_message","text":"last partial answer"}}}}' \
          '{{"type":"turn.failed","error":{{"message":"model rejected follow-up: service unavailable"}}}}'
        "#, completed_turn(&thread)));
    let os = crate::ai::driver::new_local_kernel();
    let pid = os
        .lock()
        .unwrap()
        .begin_foreground("billing".to_owned(), String::new(), 10, 8, None);
    let evidence = Arc::new(Mutex::new(None));
    let events = Events {
        phase_slot: spec.phase_slot.clone(),
        session_slot: Some(Arc::new(Mutex::new(None))),
        usage_account: Some(LlmUsageAccount::new(os.clone(), pid)),
    };
    let result = exec::run_with_session(
        &PROFILE,
        &spec,
        Arc::new(AtomicBool::new(false)),
        binary.to_str().unwrap(),
        ExecTimeouts::default(),
        events.session_slot.clone(),
        Some(evidence.clone()),
        events.usage_account.clone(),
    )
    .await;
    let outcome = exec::execution_outcome(
        BackendId::CODEX,
        result,
        evidence.lock().unwrap().take(),
        &events,
    );
    assert_eq!(
        outcome.execution_error.as_deref(),
        Some("codex turn failed: model rejected follow-up: service unavailable")
    );
    assert_eq!(
        fs::read_to_string(fixture.root.join("attempts.txt")).unwrap(),
        "started\n"
    );
    assert!(outcome.parent_payload.contains("done"));
    assert_eq!(outcome.validation_body, "last partial answer");
    assert_eq!(outcome.backend_session.as_deref(), Some(thread.as_str()));

    let records = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let records = os.lock().unwrap().llm_usage_drain_since(0);
            if records.len() >= 2 {
                return records;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(records.len(), 2);
    assert!(
        records
            .iter()
            .all(|record| record.attribution.source == Some("subagent:codex")
                && record.attribution.receipt.is_none())
    );
    let usage = records
        .iter()
        .find(|record| record.prompt_tokens == 10)
        .unwrap();
    assert_eq!(
        (
            usage.completion_tokens,
            usage.cached_prompt_tokens,
            usage.reasoning_tokens
        ),
        (6, 4, 2)
    );
    assert!(
        records
            .iter()
            .any(|record| record.prompt_tokens == 0 && record.unreported_token_fields != 0)
    );
}

#[tokio::test]
async fn codex_idle_timeout_does_not_replay_prompt() {
    let fixture = Fixture::new();
    let spec = fixture.spec();
    let thread = thread_id();
    let binary = fixture.executable(&format!(r#"
        printf 'launch\n' >> attempts.txt
        cat >/dev/null
        printf '%s\n' '{{"type":"thread.started","thread_id":"{thread}"}}' '{{"type":"turn.started"}}'
        sleep 30 &
        wait
        "#));
    let started = Instant::now();
    let error = exec::run_with_session(
        &PROFILE,
        &spec,
        Arc::new(AtomicBool::new(false)),
        binary.to_str().unwrap(),
        ExecTimeouts {
            startup: Duration::from_secs(2),
            idle: Duration::from_millis(100),
        },
        None,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert!(error.starts_with("codex emitted no events for"), "{error}");
    assert!(started.elapsed() < Duration::from_secs(3));
    assert_eq!(
        fs::read_to_string(fixture.root.join("attempts.txt")).unwrap(),
        "launch\n"
    );
    assert!(
        read_codex_task_launch(&fixture.history(), &thread, false)
            .unwrap()
            .is_some()
    );
}

#[test]
fn codex_model_precedence_preserves_cli_default_without_model_arg() {
    for (explicit, session, env, config, expected) in [
        (
            Some("explicit"),
            Some("session"),
            Some("env"),
            Some("config"),
            Some("explicit"),
        ),
        (
            Some(" "),
            Some("session"),
            Some("env"),
            Some("config"),
            Some("session"),
        ),
        (None, None, Some("env"), Some("config"), Some("env")),
        (None, None, None, Some(" config "), Some("config")),
        (None, None, None, None, None),
    ] {
        assert_eq!(
            models::resolve_model(explicit, session, env, config).as_deref(),
            expected
        );
    }
    let fixture = Fixture::new();
    let identity = CodexBackend.attribution(&ModelContext {
        kernel_model: "kernel",
        worker_model: WorkerModelInput::Resolved(None),
        kernel_reasoning_effort: None,
        backend_reasoning_effort: Some("none"),
        selection_explanation: "agent_reason=explicit",
    });
    assert_eq!(identity.model, CLI_DEFAULT_MODEL_LABEL);
    let mut spec = fixture.spec();
    spec.model = identity.worker_model_override;
    spec.reasoning_effort = identity.reasoning_effort;
    let args = launch::args(&spec, &launch::prepare(&spec).unwrap(), &[]);
    assert!(args.contains(&"--effort=none".to_owned()));
    assert!(!args.iter().any(|arg| arg.starts_with("--model")));
}

#[test]
fn codex_catalog_paginates_and_recovers_from_timeout() {
    let fixture = Fixture::new();
    let catalog = r#"
        test "$*" = 'app-server --listen stdio://'
        IFS= read -r request
        case "$request" in *'"method":"initialize"'*) ;; *) exit 1;; esac
        printf '%s\n' '{"id":0,"result":{}}'
        IFS= read -r request
        case "$request" in *'"method":"initialized"'*) ;; *) exit 2;; esac
        IFS= read -r request
        case "$request" in *'"method":"model/list"'*'"cursor":null'*) ;; *) exit 3;; esac
        printf '%s\n' '{"method":"server/notification"}'
        printf '%s\n' '{"id":1,"result":{"data":[{"model":"provider/a"},{"model":"not a model"}],"nextCursor":"page-2"}}'
        IFS= read -r request
        case "$request" in *'"method":"model/list"'*'"cursor":"page-2"'*) ;; *) exit 4;; esac
        printf '%s\n' '{"id":2,"result":{"data":[{"model":"provider/a"},{"model":"provider/B"}],"nextCursor":null}}'
    "#;
    let binary = fixture.executable(catalog);
    let binary = binary.to_str().unwrap();
    let now = Instant::now();
    let mut cache = ModelCache::default();
    let discover = || models::discover(binary, Duration::from_secs(2));
    assert_eq!(
        cache.get_or_refresh(binary, now, discover),
        ["provider/a", "provider/B"]
    );

    fixture.executable("sleep 20 & wait");
    let start = Instant::now();
    assert_eq!(
        cache.get_or_refresh(binary, now + CACHE_TTL, || {
            models::discover(binary, Duration::from_millis(120))
        }),
        ["provider/a", "provider/B"]
    );
    assert!(start.elapsed() < Duration::from_secs(2));

    fixture.executable(&catalog.replace("provider/B", "provider/C"));
    assert_eq!(
        cache.get_or_refresh(binary, now + CACHE_TTL + FAILURE_CACHE_TTL, discover),
        ["provider/a", "provider/C"]
    );
}

#[test]
fn codex_catalog_reaps_lingering_probe() {
    let handshake = r#"
        printf '%s\n' "$$" > "${0%/*}/probe.pid"
        IFS= read -r request
        printf '%s\n' '{"id":0,"result":{}}'
        IFS= read -r request
        IFS= read -r request
    "#;
    for (mode, response, expected) in [
        (
            "success",
            r#"printf '%s\n' '{"id":1,"result":{"data":[{"model":"provider/a"}]}}'"#,
            &["provider/a"][..],
        ),
        (
            "error",
            r#"printf '%s\n' '{"id":1,"error":{"code":-32603,"message":"probe error"}}'"#,
            &[],
        ),
        ("timeout", "", &[]),
    ] {
        let fixture = Fixture::new();
        let binary = fixture.executable(&format!("{handshake}\n{response}\nexec sleep 20"));
        let start = Instant::now();
        let models = models::discover(binary.to_str().unwrap(), Duration::from_secs(1));
        let elapsed = start.elapsed();
        let pid: libc::pid_t = fs::read_to_string(fixture.root.join("probe.pid"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(pid > 0);
        for target in [pid, -pid] {
            let status = unsafe { libc::kill(target, 0) };
            let error = std::io::Error::last_os_error();
            assert_eq!(status, -1, "{mode}: probe target {target} still exists");
            assert_eq!(error.raw_os_error(), Some(libc::ESRCH), "{mode}: {error}");
        }
        assert_eq!(models, expected, "{mode}");
        assert!(elapsed < Duration::from_secs(3), "{mode}: {elapsed:?}");
    }
}
