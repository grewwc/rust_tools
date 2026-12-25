use std::{
    io::{self, BufRead, BufReader, Read},
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Instant,
};

use serde_json::Value;

use crate::ai::background::{self, ServeLiveKind};
use crate::ai::driver::{
    commands::print_command_output,
    print::{print_line, sanitize_for_terminal},
};
use crate::ai::request::LlmUsageAccount;
use crate::ai::stream::side_note_input::print_output_stderr_line;

use super::super::backend::{
    Admission, Backend, BackendUsageAccounting, ProxyLaunch, UsageSettlement,
};
use super::super::exec::{
    EXEC_POLL_INTERVAL,
    diagnostics::{is_auth_error_value, is_auth_message},
    events::{completed_agent_message, item_activity, thread_started_id},
    process::{EXEC_STDOUT_DRAIN_GRACE, ExecChildGuard, spawn_exec_stdout, write_exec_prompt},
};

const OUTPUT_QUEUE_SIZE: usize = 64;
const MAX_ACTIVITY_ITEMS: usize = 2_048;
const MAX_ACTIVITY_JSON_BYTES: usize = 128 * 1024;

#[derive(Default)]
pub(crate) enum ProxyOutputMode {
    #[default]
    Terminal,
    Streaming(i64),
    Quiet,
    Buffered {
        delivery_id: String,
    },
}

#[derive(Default)]
pub(crate) struct ProxyOutcome {
    pub(crate) session_id: Option<String>,
    pub(crate) thread_confirmed: bool,
    pub(crate) turn_started: bool,
    pub(crate) resume_rejected: bool,
    pub(crate) answer: String,
    pub(crate) activity: Vec<String>,
    pub(crate) activity_offsets: Vec<usize>,
    pub(crate) failure: Option<String>,
    buffered_output: Vec<ProxyOutput>,
}

impl ProxyOutcome {
    pub(crate) fn publish_buffered_output(self, input_message_id: Option<i64>) {
        for event in self.buffered_output {
            event.publish(input_message_id);
        }
    }
}

enum ProxyOutput {
    Answer {
        separator: &'static str,
        text: String,
    },
    Activity {
        text: String,
        failed: bool,
        index: usize,
    },
}

impl ProxyOutput {
    fn publish(self, input_message_id: Option<i64>) {
        let live = background::serve_live_streaming();
        match self {
            Self::Answer { separator, text } => {
                if live {
                    if !separator.is_empty() {
                        background::publish_serve_proxy_delta(separator, input_message_id);
                    }
                    background::publish_serve_proxy_delta(&text, input_message_id);
                } else if !background::is_serve_sse_child() {
                    print_line(&text);
                }
            }
            Self::Activity {
                text,
                failed,
                index,
            } => {
                if live {
                    if let Some(input_message_id) = input_message_id {
                        let payload = serde_json::json!({
                            "text": text,
                            "proxy_input_message_id": input_message_id,
                            "proxy_activity_index": index,
                        });
                        background::publish_serve_frame(
                            ServeLiveKind::ProxyActivity,
                            &payload.to_string(),
                        );
                    } else {
                        print_command_output(&text);
                    }
                } else if failed {
                    print_output_stderr_line(&text);
                } else {
                    print_line(&text);
                }
            }
        }
    }
}

pub(crate) async fn run_proxy_turn(
    launch: ProxyLaunch<'_>,
    prompt: &str,
    cancel: Arc<AtomicBool>,
    usage_account: LlmUsageAccount,
    output_mode: ProxyOutputMode,
) -> io::Result<ProxyOutcome> {
    let identity = launch.identity;
    let backend = identity.backend.resolve();
    if launch.session_id.is_none() {
        backend
            .preflight(&Admission {
                external_spec: None,
            })
            .map_err(io::Error::other)?;
    }
    let mut command = backend.proxy_command(&launch)?;
    command
        .current_dir(launch.cwd)
        // Inherit the host environment and apply the native user-only grant guard.
        .env(crate::ai::write_roots::AGENT_COMMAND_ENV, "1");
    let prompt = prompt.to_string();
    let usage_source = backend.proxy_usage_source();
    let settlement = UsageSettlement::new(usage_account, identity.model.clone(), usage_source)
        .ok_or_else(|| io::Error::other("proxy turn cancelled during shutdown"))?;
    let usage = backend.usage_accounting(settlement, launch.session_id);
    let session_id = launch.session_id.map(str::to_owned);
    tokio::task::spawn_blocking(move || {
        run_proxy_exec(
            backend.as_ref(),
            command,
            prompt,
            session_id.as_deref(),
            &cancel,
            usage,
            output_mode,
        )
    })
    .await
    .map_err(io::Error::other)?
}

fn run_proxy_exec(
    backend: &dyn Backend,
    mut command: Command,
    prompt: String,
    resume_id: Option<&str>,
    cancel: &AtomicBool,
    mut usage: Option<Box<dyn BackendUsageAccounting>>,
    output_mode: ProxyOutputMode,
) -> io::Result<ProxyOutcome> {
    if cancel.load(Ordering::Acquire) {
        return Ok(ProxyOutcome::default());
    }
    let descriptor = backend.descriptor();
    let name = descriptor.text.display_name;
    let mut child = ExecChildGuard::spawn(&mut command, true)?;
    let (send, receive) = mpsc::sync_channel(OUTPUT_QUEUE_SIZE);
    let stdout_send = send.clone();
    let stdout = spawn_exec_stdout(
        child.stdout.take().expect("piped stdout"),
        descriptor.id.as_str(),
        move |line| {
            if let Some(accounting) = usage.as_mut() {
                accounting.record_event(&line);
            }
            // The display can finish before the reader reaches EOF. Settle
            // any remaining usage even if there is no display consumer.
            let _ = stdout_send.send(OutputLine::Stdout(line));
        },
    );
    read_lines(child.stderr.take().expect("piped stderr"), move |line| {
        send.send(OutputLine::Stderr(line)).is_ok()
    });
    let _stdin_writer = write_exec_prompt(&mut child, prompt);

    let mut trace = ExecTrace {
        transcript: ProxyTranscript::new(output_mode),
        ..Default::default()
    };
    let status = loop {
        if trace.wrong_thread {
            break Some(child.stop()?);
        }
        if cancel.load(Ordering::Acquire) {
            let _ = child.stop();
            break None;
        }
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        match receive.recv_timeout(EXEC_POLL_INTERVAL) {
            Ok(line) => trace.render(line, backend, resume_id),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                std::thread::sleep(EXEC_POLL_INTERVAL);
            }
        }
    };

    // A descendant may hold an inherited pipe open after the CLI has exited.
    // Drain buffered events without leaving the REPL waiting for that process.
    drop(stdout);
    let deadline = Instant::now() + EXEC_STDOUT_DRAIN_GRACE;
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        let Ok(line) = receive.recv_timeout(remaining) else {
            break;
        };
        trace.render(line, backend, resume_id);
    }
    for line in receive.try_iter().take(OUTPUT_QUEUE_SIZE) {
        trace.render(line, backend, resume_id);
    }

    if trace.wrong_thread {
        return Err(io::Error::other(format!(
            "{name} returned an unexpected thread ID"
        )));
    }
    let resume_rejected = resume_id.is_some()
        && status.is_some()
        && !trace.auth_error
        && !trace.turn_started
        && trace.session_lookup_failed
        && (trace.error.is_some() || status.is_some_and(|status| !status.success()));
    let mut failure = None;
    if let Some(status) = status {
        if !resume_rejected {
            if !status.success() {
                let message = format!("[proxy] {name} exited with {status}.");
                if !background::serve_live_streaming() {
                    print_output_stderr_line(&message);
                }
                failure = Some(match trace.error {
                    Some(detail) => format!("{message} {detail}"),
                    None => message,
                });
            } else {
                failure = if !trace.turn_completed && trace.error.is_some() {
                    trace.error
                } else if trace.transcript.answer.trim().is_empty()
                    && (!trace.turn_completed || !trace.saw_tool_activity)
                {
                    Some(format!("[proxy] {name} exited without an assistant reply."))
                } else {
                    None
                };
            }
        }
    } else if background::serve_live_streaming() {
        print_command_output(&format!("[proxy] {name} interrupted."));
    } else {
        print_output_stderr_line(&format!("[proxy] {name} interrupted."));
    }
    Ok(ProxyOutcome {
        session_id: trace.session_id,
        thread_confirmed: !trace.auth_error
            && (trace.turn_completed || !trace.transcript.answer.trim().is_empty() || trace.saw_tool_activity),
        turn_started: trace.turn_started,
        resume_rejected,
        answer: trace.transcript.answer,
        activity: trace.transcript.activity,
        activity_offsets: trace.transcript.activity_offsets,
        failure,
        buffered_output: trace.transcript.buffered_output,
    })
}

enum OutputLine {
    Stdout(String),
    Stderr(String),
}

fn read_lines(
    pipe: impl Read + Send + 'static,
    mut consume: impl FnMut(String) -> bool + Send + 'static,
) {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(pipe);
        let mut line = Vec::new();
        while reader.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
            let text = String::from_utf8_lossy(&line);
            if !consume(text.trim_end_matches(['\r', '\n']).to_string()) {
                break;
            }
            line.clear();
        }
    });
}

#[derive(Default)]
pub(crate) struct ProxyTranscript {
    pub(crate) answer: String,
    answer_utf16_len: usize,
    pub(crate) activity: Vec<String>,
    pub(crate) activity_offsets: Vec<usize>,
    activity_json_bytes: usize,
    activity_limit_reached: bool,
    output_mode: ProxyOutputMode,
    buffered_output: Vec<ProxyOutput>,
}

impl ProxyTranscript {
    pub(crate) fn new(output_mode: ProxyOutputMode) -> Self {
        Self { output_mode, ..Default::default() }
    }

    pub(crate) fn bind_live_input(&mut self, id: i64) {
        if background::serve_live_streaming() {
            self.output_mode = ProxyOutputMode::Streaming(id);
        }
    }

    pub(crate) fn push_answer(&mut self, separator: &'static str, text: String) {
        self.answer.push_str(separator);
        self.answer.push_str(&text);
        // JavaScript slices the persisted answer in UTF-16 code units.
        self.answer_utf16_len += separator.len() + text.encode_utf16().count();
        self.output(ProxyOutput::Answer { separator, text });
    }

    fn output(&mut self, event: ProxyOutput) {
        match &self.output_mode {
            ProxyOutputMode::Buffered { .. } => self.buffered_output.push(event),
            ProxyOutputMode::Streaming(input_id) => event.publish(Some(*input_id)),
            ProxyOutputMode::Quiet => {}
            ProxyOutputMode::Terminal => event.publish(None),
        }
    }

    pub(crate) fn record_activity(&mut self, backend: &str, text: String, failed: bool) {
        if self.activity_limit_reached {
            return;
        }
        // Reserve the marker, list delimiters and separators. Budget the
        // encoded preview so control-character escaping counts toward the limit.
        let bytes = serde_json::to_string(&text)
            .expect("a string serializes to JSON")
            .len()
            + 1;
        let marker = format!("[{backend}] Additional activity omitted (preview limit reached).");
        let marker_bytes = marker.len() + 3;
        self.activity_limit_reached = self.activity.len() + 1 >= MAX_ACTIVITY_ITEMS
            || self.activity_json_bytes + bytes + marker_bytes + 2 > MAX_ACTIVITY_JSON_BYTES;
        let (text, failed) = if self.activity_limit_reached {
            (marker, false)
        } else {
            self.activity_json_bytes += bytes;
            (text, failed)
        };
        let index = self.activity.len();
        self.activity.push(text.clone());
        self.activity_offsets.push(self.answer_utf16_len);
        self.output(ProxyOutput::Activity {
            text,
            failed,
            index,
        });
    }
}

#[derive(Default)]
struct ExecTrace {
    session_id: Option<String>,
    turn_started: bool,
    turn_completed: bool,
    saw_tool_activity: bool,
    waiting_for_compaction: bool,
    error: Option<String>,
    session_lookup_failed: bool,
    auth_error: bool,
    wrong_thread: bool,
    transcript: ProxyTranscript,
}

impl ExecTrace {
    fn render(&mut self, line: OutputLine, backend: &dyn Backend, resume_id: Option<&str>) {
        if self.wrong_thread {
            return;
        }
        let tag = backend.descriptor().id.as_str();
        let line = match line {
            OutputLine::Stderr(line) => {
                self.session_lookup_failed |= is_session_lookup_failure(&line);
                self.auth_error |= is_auth_message(&line);
                print_output_stderr_line(&sanitize_for_terminal(&line));
                return;
            }
            OutputLine::Stdout(line) => line,
        };
        let Ok(event) = serde_json::from_str::<Value>(&line) else {
            self.session_lookup_failed |= is_session_lookup_failure(&line);
            self.auth_error |= is_auth_message(&line);
            print_line(&sanitize_for_terminal(&line));
            return;
        };
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
        if let Some(id) = thread_started_id(&event) {
            let id = backend.normalize_proxy_thread_id(id.trim());
            if id.is_none()
                || resume_id.is_some_and(|expected| id.as_deref() != Some(expected))
                || self
                    .session_id
                    .as_ref()
                    .is_some_and(|started| id.as_ref() != Some(started))
            {
                self.wrong_thread = true;
                return;
            }
            self.session_id = id;
        }
        let started =
            matches!(kind, "turn.started" | "turn.completed") || kind.starts_with("item.");
        if started
            && !self.turn_started
            && let ProxyOutputMode::Buffered { delivery_id } = &self.transcript.output_mode
        {
            background::publish_serve_frame(ServeLiveKind::ProxySideNoteStarted, delivery_id);
        }
        self.turn_started |= started;
        self.turn_completed |= kind == "turn.completed";
        if kind == "turn.started" {
            self.waiting_for_compaction = false;
        }
        if let Some(text) = completed_agent_message(&event) {
            let text = sanitize_for_terminal(text);
            let separator = if self.transcript.answer.is_empty() { "" } else { "\n\n" };
            self.transcript.push_answer(separator, text);
        } else if matches!(kind, "error" | "turn.failed") {
            let message = exec_error_message(&event).unwrap_or("The backend reported an error.");
            self.auth_error |= is_auth_error_value(&event) || is_auth_error_value(&event["error"]);
            self.session_lookup_failed |= is_session_lookup_failure(message);
            let message = format!("[{tag}] {}", sanitize_for_terminal(message));
            if !background::serve_live_streaming() {
                print_output_stderr_line(&message);
            }
            self.error = Some(message);
        } else if kind == "queue.status" && event["operation"] == "context_compaction" {
            match event["state"].as_str() {
                Some("queued" | "waiting") if !self.waiting_for_compaction => {
                    self.waiting_for_compaction = true;
                    let text = format!("[{tag}] Waiting to compact context.");
                    self.transcript.record_activity(tag, text, false);
                }
                Some("ready") => self.waiting_for_compaction = false,
                _ => {}
            }
        } else if let Some(item) = event.get("item")
            && let Some(
                item_type @ ("command_execution" | "tool_call" | "tool_use" | "mcp_tool_call"),
            ) = item["type"].as_str()
        {
            let failed = kind == "item.failed"
                || (kind == "item.completed"
                    && (item["exit_code"].as_i64().is_some_and(|code| code != 0)
                        || (item_type == "mcp_tool_call" && item["status"] == "failed")));
            if kind == "item.started" || failed {
                self.saw_tool_activity = true;
                let status = if failed { "Failed — " } else { "" };
                let text = sanitize_for_terminal(&item_activity(item));
                self.transcript.record_activity(tag, format!("[{tag}] {status}{text}"), failed);
            }
        }
    }
}

fn is_session_lookup_failure(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    // A login session can also expire. Only identify missing conversation state here.
    [
        "no session found to resume",
        "no saved session found with id",
        "no rollout found for conversation id",
        "no rollout found for thread id",
        "no thread with id:",
        "session not found",
        "thread not found",
        "invalid session id",
        "invalid thread id",
        "thread has expired",
        "conversation has expired",
    ]
    .iter()
    .any(|marker| text.contains(marker))
}

fn exec_error_message(event: &Value) -> Option<&str> {
    event.get("message").and_then(Value::as_str).or_else(|| {
        let error = event.get("error")?;
        error
            .as_str()
            .or_else(|| error.get("message").and_then(Value::as_str))
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::super::super::backend::BackendId;
    use super::*;
    use crate::ai::background::{
        ServeLiveKind, capture_serve_frames, with_serve_live_streaming_for_test,
    };
    use std::time::Duration;

    #[test]
    fn serve_proxy_exec_passes_raw_text_and_emits_assistant_and_failure() {
        let file = std::env::temp_dir().join(format!("a-proxy-prompt-{}", uuid::Uuid::new_v4()));
        let prompt = "  prompt\n@skills:raw [[image:example.png]]  \n";
        let mut command = Command::new("sh");
        command
            .args([
                "-c",
                r#"cat > "$1"
printf '%s\n' '{"type":"thread.started","thread_id":"thread-1"}'
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"assistant text"}}'
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"more text"}}'
printf '%s\n' '{"type":"turn.failed","error":{"message":"fixture failed"}}'
exit 7"#,
                "proxy-fixture",
            ])
            .arg(&file);
        let (outcome, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    BackendId::TRAECLI.resolve().as_ref(),
                    command,
                    prompt.to_owned(),
                    None,
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Terminal,
                )
            })
        });
        let sent = std::fs::read_to_string(&file).unwrap();
        std::fs::remove_file(&file).unwrap();
        assert_eq!(sent, prompt);
        let outcome = outcome.unwrap();
        assert_eq!(outcome.session_id.as_deref(), Some("thread-1"));
        assert_eq!(outcome.answer, "assistant text\n\nmore text");
        assert!(!outcome.resume_rejected);
        assert!(outcome.failure.unwrap().contains("fixture failed"));
        assert_eq!(
            frames,
            vec![
                (ServeLiveKind::Delta, "assistant text".to_owned()),
                (ServeLiveKind::Delta, "\n\n".to_owned()),
                (ServeLiveKind::Delta, "more text".to_owned()),
            ]
        );
    }

    #[test]
    fn serve_proxy_exec_distinguishes_rejected_resume_from_started_turn_failure() {
        for (started, error, resume_rejected) in [
            ("", r#"{"type":"error","message":"thread not found"}"#, true),
            (
                r#"{"type":"turn.started"}"#,
                r#"{"type":"error","message":"thread not found"}"#,
                false,
            ),
            (
                r#"{"type":"thread.started","thread_id":"thread-1"}"#,
                r#"{"type":"error","code":401,"message":"thread not found"}"#,
                false,
            ),
        ] {
            let mut command = Command::new("sh");
            command.args([
                "-c",
                r#"cat >/dev/null
printf '%s\n' "$1" "$2"
exit 1"#,
                "proxy-fixture",
                started,
                error,
            ]);
            let outcome = with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    BackendId::TRAECLI.resolve().as_ref(),
                    command,
                    "test".to_owned(),
                    Some("thread-1"),
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Terminal,
                )
            })
            .unwrap();
            assert_eq!(outcome.resume_rejected, resume_rejected);
            assert_eq!(outcome.failure.is_none(), resume_rejected);
            assert!(!outcome.thread_confirmed);
        }
    }

    #[test]
    fn codex_proxy_rejects_a_different_thread_before_publishing_the_reply() {
        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"cat >/dev/null
printf '%s\n' '{"type":"thread.started","thread_id":"12131cdd-3911-44e0-9bef-578000000013"}'
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"wrong thread reply"}}'
printf '%s\n' '{"type":"turn.completed"}'"#,
        ]);
        let (outcome, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    BackendId::CODEX.resolve().as_ref(),
                    command,
                    "test".to_owned(),
                    Some("12131cdd-3911-44e0-9bef-578000000014"),
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Streaming(1),
                )
            })
        });
        assert!(
            outcome
                .err()
                .unwrap()
                .to_string()
                .contains("unexpected thread ID")
        );
        assert!(frames.is_empty());
    }

    #[test]
    fn serve_proxy_exec_stops_when_cancelled() {
        struct SignalStarted(mpsc::Sender<()>);

        impl BackendUsageAccounting for SignalStarted {
            fn record_event(&mut self, line: &str) {
                if line.contains("thread.started") {
                    let _ = self.0.send(());
                }
            }
        }

        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"cat >/dev/null
printf '%s\n' '{"type":"thread.started","thread_id":"thread-1"}'
sleep 30"#,
        ]);
        let cancel = AtomicBool::new(false);
        let (started, ready) = mpsc::channel();
        let (outcome, frames) = std::thread::scope(|scope| {
            let cancel = &cancel;
            let turn = scope.spawn(move || {
                capture_serve_frames(|| {
                    with_serve_live_streaming_for_test(true, || {
                        run_proxy_exec(
                            BackendId::TRAECLI.resolve().as_ref(),
                            command,
                            "test".to_owned(),
                            None,
                            cancel,
                            Some(Box::new(SignalStarted(started))),
                            ProxyOutputMode::Terminal,
                        )
                    })
                })
            });
            let ready = ready.recv_timeout(Duration::from_secs(2));
            cancel.store(true, Ordering::Release);
            ready.unwrap();
            turn.join().unwrap()
        });
        assert!(outcome.unwrap().failure.is_none());
        assert!(frames.iter().any(|(kind, text)| {
            *kind == ServeLiveKind::CommandOutput && text.contains("interrupted")
        }));
    }

    #[test]
    fn serve_proxy_resume_buffers_prose_and_activity_until_commit() {
        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"cat >/dev/null
printf '%s\n' '{"type":"turn.started"}'
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"first"}}'
printf '%s\n' '{"type":"item.started","item":{"type":"command_execution","command":"fixture"}}'
printf '%s\n' '{"type":"item.failed","item":{"type":"tool_use","name":"sample"}}'
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"second"}}'
printf '%s\n' '{"type":"turn.completed"}'"#,
        ]);
        let (outcome, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    BackendId::TRAECLI.resolve().as_ref(),
                    command,
                    "test".into(),
                    Some("thread-1"),
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Buffered {
                        delivery_id: "pending-note".into(),
                    },
                )
            })
        });
        let outcome = outcome.unwrap();
        assert!(outcome.failure.is_none());
        assert_eq!(
            frames,
            [(ServeLiveKind::ProxySideNoteStarted, "pending-note".into())]
        );
        assert_eq!(outcome.answer, "first\n\nsecond");
        let activity = [
            "[traecli] command: fixture".to_owned(),
            "[traecli] Failed — tool sample".to_owned(),
        ];
        assert_eq!(outcome.activity, activity);
        let (_, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || outcome.publish_buffered_output(Some(37)))
        });
        assert_eq!(frames[0], (ServeLiveKind::ProxyDelta, "37\nfirst".into()));
        for (index, (kind, payload)) in frames[1..3].iter().enumerate() {
            assert_eq!(*kind, ServeLiveKind::ProxyActivity);
            let value: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(value["text"], activity[index]);
            assert_eq!(value["proxy_input_message_id"], 37);
            assert_eq!(value["proxy_activity_index"], index);
        }
        assert_eq!(
            frames[3..],
            [
                (ServeLiveKind::ProxyDelta, "37\n\n\n".into()),
                (ServeLiveKind::ProxyDelta, "37\nsecond".into()),
            ]
        );
    }

    #[test]
    fn serve_proxy_exec_accepts_a_completed_activity_only_reply() {
        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"cat >/dev/null
printf '%s\n' '{"type":"item.started","item":{"type":"command_execution"}}' '{"type":"turn.completed"}'"#,
        ]);
        let (outcome, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    BackendId::TRAECLI.resolve().as_ref(),
                    command,
                    "test".into(),
                    None,
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Streaming(41),
                )
            })
        });
        let outcome = outcome.unwrap();
        assert!(outcome.failure.is_none());
        assert!(outcome.answer.is_empty());
        assert_eq!(outcome.activity, ["[traecli] command started"]);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].0, ServeLiveKind::ProxyActivity);
        let value: Value = serde_json::from_str(&frames[0].1).unwrap();
        assert_eq!(value["text"], outcome.activity[0]);
        assert_eq!(value["proxy_input_message_id"], 41);
        assert_eq!(value["proxy_activity_index"], 0);
    }

    #[test]
    fn serve_proxy_traecli_shows_one_hint_per_compaction_queue() {
        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"cat >/dev/null
cat <<'JSONL'
{"type":"thread.started","thread_id":"thread-1"}
{"type":"turn.started"}
{"type":"queue.status","state":"queued","position":7}
{"type":"queue.status","state":"queued","operation":"context_compaction","position":4}
{"type":"queue.status","state":"waiting","operation":"context_compaction","position":2}
{"type":"queue.status","state":"ready","operation":null}
{"type":"queue.status","state":"waiting","operation":"context_compaction","position":1}
{"type":"queue.status","state":"ready","operation":"context_compaction"}
{"type":"queue.status","state":"waiting","operation":"context_compaction"}
{"type":"item.completed","item":{"type":"agent_message","text":"fixture reply"}}
{"type":"turn.completed"}
JSONL"#,
        ]);
        let (outcome, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    BackendId::TRAECLI.resolve().as_ref(),
                    command,
                    "prompt".to_owned(),
                    Some("thread-1"),
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Streaming(41),
                )
            })
        });
        let outcome = outcome.unwrap();
        let hint = "[traecli] Waiting to compact context.";
        assert_eq!(outcome.activity, [hint, hint]);
        assert_eq!(outcome.answer, "fixture reply");
        assert!(outcome.failure.is_none());
        assert_eq!(frames.len(), 3);
        for (index, (kind, payload)) in frames[..2].iter().enumerate() {
            assert_eq!(*kind, ServeLiveKind::ProxyActivity);
            let event: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(event["text"], hint);
            assert_eq!(event["proxy_input_message_id"], 41);
            assert_eq!(event["proxy_activity_index"], index);
        }
        assert_eq!(
            frames[2],
            (ServeLiveKind::ProxyDelta, "41\nfixture reply".to_owned())
        );
    }

    #[test]
    fn serve_proxy_compaction_queue_hint_is_not_an_assistant_reply() {
        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"cat >/dev/null
printf '%s\n' '{"type":"turn.started"}'
printf '%s\n' '{"type":"queue.status","state":"queued","operation":"context_compaction"}'
printf '%s\n' '{"type":"turn.completed"}'"#,
        ]);
        let outcome = with_serve_live_streaming_for_test(true, || {
            run_proxy_exec(
                BackendId::TRAECLI.resolve().as_ref(),
                command,
                "test".to_owned(),
                None,
                &AtomicBool::new(false),
                None,
                ProxyOutputMode::Streaming(1),
            )
        })
        .unwrap();
        assert_eq!(outcome.activity, ["[traecli] Waiting to compact context."]);
        assert!(outcome.answer.is_empty());
        assert!(
            outcome
                .failure
                .unwrap()
                .contains("without an assistant reply")
        );
    }

    #[test]
    fn serve_proxy_codex_mcp_jsonl_reaches_activity_frames_and_history() {
        let mut command = Command::new("sh");
        command.args([
            "-c",
            r#"cat >/dev/null
cat <<'JSONL'
{"type":"item.started","item":{"id":"item_0","type":"mcp_tool_call","server":"workspace","tool":"lookup","arguments":{"query":"fixture"},"status":"in_progress"}}
{"type":"item.completed","item":{"id":"item_0","type":"mcp_tool_call","server":"workspace","tool":"lookup","status":"completed"}}
{"type":"item.started","item":{"id":"item_1","type":"mcp_tool_call","server":"workspace","tool":"read","status":"in_progress"}}
{"type":"item.completed","item":{"id":"item_1","type":"mcp_tool_call","server":"workspace","tool":"read","status":"failed","error":{"message":"fixture error"}}}
{"type":"turn.completed"}
JSONL"#,
        ]);
        let (outcome, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    BackendId::CODEX.resolve().as_ref(),
                    command,
                    "prompt".to_owned(),
                    None,
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Streaming(41),
                )
            })
        });
        let outcome = outcome.unwrap();
        assert!(outcome.failure.is_none());
        assert_eq!(
            outcome.activity,
            [
                "[codex] tool workspace.lookup",
                "[codex] tool workspace.read",
                "[codex] Failed — tool workspace.read",
            ]
        );
        assert_eq!(frames.len(), outcome.activity.len());
        for (index, ((kind, payload), text)) in frames.iter().zip(&outcome.activity).enumerate() {
            assert_eq!(*kind, ServeLiveKind::ProxyActivity);
            let value: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(value["text"].as_str(), Some(text.as_str()));
            assert_eq!(value["proxy_input_message_id"], 41);
            assert_eq!(value["proxy_activity_index"], index);
        }
    }

    #[test]
    fn serve_proxy_activity_offsets_follow_the_emitted_utf16_prose() {
        let preview =
            serde_json::json!({"type":"item.started", "item":{"type":"tool_use", "name":"read"}});
        let answer = |text: &str| serde_json::json!({"type":"item.completed", "item":{"type":"agent_message", "text":text}});
        for backend in [BackendId::CODEX, BackendId::TRAECLI] {
            let backend = backend.resolve();
            let mut trace = ExecTrace {
                transcript: ProxyTranscript::new(ProxyOutputMode::Buffered {
                    delivery_id: "note".into(),
                }),
                ..Default::default()
            };
            for event in [
                preview.clone(),
                answer(" 段🧭"),
                preview.clone(),
                preview.clone(),
                answer("🚀 next"),
                preview.clone(),
            ] {
                trace.render(
                    OutputLine::Stdout(event.to_string()),
                    backend.as_ref(),
                    None,
                );
            }
            assert_eq!(trace.transcript.answer, " 段🧭\n\n🚀 next");
            assert_eq!(trace.transcript.activity_offsets, [0, 4, 4, 13]);
            let mut streamed_answer = String::new();
            for event in &trace.transcript.buffered_output {
                match event {
                    ProxyOutput::Answer { separator, text } => {
                        streamed_answer.push_str(separator);
                        streamed_answer.push_str(text);
                    }
                    ProxyOutput::Activity { index, .. } => {
                        assert_eq!(
                            trace.transcript.activity_offsets[*index],
                            streamed_answer.encode_utf16().count()
                        );
                    }
                }
            }
            assert_eq!(streamed_answer, trace.transcript.answer);
        }
    }

    #[test]
    fn serve_proxy_activity_replay_owns_every_chunk_of_a_unicode_delta() {
        let text = "🧭\n".repeat(background::MAX_SERVE_FRAME_BYTES);
        let (_, frames) = capture_serve_frames(|| {
            with_serve_live_streaming_for_test(true, || {
                background::publish_serve_proxy_delta(&text, Some(37));
            })
        });
        assert!(frames.len() > 1);
        let mut output = String::new();
        for (kind, payload) in frames {
            assert_eq!(kind, ServeLiveKind::ProxyDelta);
            assert!(payload.len() <= background::MAX_SERVE_FRAME_BYTES);
            output.push_str(payload.strip_prefix("37\n").unwrap());
        }
        assert_eq!(output, text);
    }

    #[test]
    fn serve_proxy_activity_previews_are_bounded_and_report_omissions() {
        for (name, count_bound) in [("read".to_owned(), true), ("界".repeat(4_000), false)] {
            let event = serde_json::json!({"type":"item.started", "item":{"type":"tool_use", "name": name}});
            let line = event.to_string();
            let mut trace = ExecTrace {
                transcript: ProxyTranscript::new(ProxyOutputMode::Buffered {
                    delivery_id: "pending-note".into(),
                }),
                ..Default::default()
            };
            for _ in 0..MAX_ACTIVITY_ITEMS + 2 {
                trace.render(
                    OutputLine::Stdout(line.clone()),
                    BackendId::TRAECLI.resolve().as_ref(),
                    None,
                );
            }
            assert_eq!(
                trace.transcript.activity.last().unwrap(),
                "[traecli] Additional activity omitted (preview limit reached)."
            );
            assert_eq!(trace.transcript.activity.len() == MAX_ACTIVITY_ITEMS, count_bound);
            assert_eq!(trace.transcript.buffered_output.len(), trace.transcript.activity.len());
            assert_eq!(trace.transcript.activity_offsets, vec![0; trace.transcript.activity.len()]);
            assert!(serde_json::to_vec(&trace.transcript.activity).unwrap().len() <= MAX_ACTIVITY_JSON_BYTES);
            let (_, frames) = capture_serve_frames(|| {
                with_serve_live_streaming_for_test(true, || {
                    for event in trace.transcript.buffered_output {
                        event.publish(Some(50));
                    }
                })
            });
            assert!(
                frames
                    .iter()
                    .all(|(kind, text)| *kind == ServeLiveKind::ProxyActivity
                        && text.len() <= background::MAX_SERVE_FRAME_BYTES)
            );
            assert_eq!(frames.len(), trace.transcript.activity.len());
        }
    }

    #[test]
    fn serve_proxy_sse_without_fifo_leaves_the_reply_to_history() {
        const CHILD: &str = "A_TEST_PROXY_STDOUT";
        if std::env::var_os(CHILD).is_some() {
            background::mark_serve_child_from_env();
            assert!(!background::serve_live_streaming());
            let mut command = Command::new("sh");
            command.args([
                "-c",
                r#"cat >/dev/null
printf '%s\n' '{"type":"queue.status","state":"queued","operation":"context_compaction"}'
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"fixture reply"}}'
printf '%s\n' '{"type":"turn.completed"}'"#,
            ]);
            let outcome = run_proxy_exec(
                BackendId::TRAECLI.resolve().as_ref(),
                command,
                "test".into(),
                None,
                &AtomicBool::new(false),
                None,
                ProxyOutputMode::Terminal,
            )
            .unwrap();
            assert_eq!(outcome.answer, "fixture reply");
            return;
        }
        let module = module_path!().split_once("::").unwrap().1;
        let test = format!("{module}::serve_proxy_sse_without_fifo_leaves_the_reply_to_history");
        for (kind, reply_on_stdout) in [("1", true), (background::SERVE_SSE_CHILD_VALUE, false)] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"])
                .env(CHILD, "1")
                .env(background::SERVE_CHILD_ENV, kind)
                .env_remove(background::SERVE_LIVE_FIFO_ENV)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.contains("1 passed"), "{stdout}");
            assert_eq!(
                stdout.contains("fixture reply"),
                reply_on_stdout,
                "{stdout}"
            );
            if reply_on_stdout {
                assert!(
                    stdout.contains("[traecli] Waiting to compact context."),
                    "{stdout}"
                );
            }
        }
    }
}
