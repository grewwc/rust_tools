use std::{
    io::{self, BufRead, BufReader, Read},
    path::{Path, PathBuf},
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
    BackendId, BackendUsageAccounting, ExecutionIdentity, TRAECLI_HOST_SANDBOX, UsageSettlement,
};
use super::{
    EXEC_STDOUT_DRAIN_GRACE, TRAECLI_POLL_INTERVAL, TraeCliChildGuard, build_exec_args,
    completed_agent_message, spawn_exec_stdout, thread_started_id, traecli_binary,
    traecli_item_activity, write_exec_prompt,
};

const OUTPUT_QUEUE_SIZE: usize = 64;
const MAX_ACTIVITY_ITEMS: usize = 2_048;
const MAX_ACTIVITY_JSON_BYTES: usize = 128 * 1024;
const ACTIVITY_LIMIT_MARKER: &str =
    "[traecli] Additional activity omitted (preview limit reached).";

#[derive(Default)]
pub(crate) enum ProxyOutputMode {
    #[default]
    Terminal,
    Streaming(i64),
    Buffered { delivery_id: String },
}

#[derive(Default)]
pub(crate) struct TraeCliProxyOutcome {
    pub(crate) session_id: Option<String>,
    pub(crate) turn_started: bool,
    pub(crate) resume_rejected: bool,
    pub(crate) answer: String,
    pub(crate) activity: Vec<String>,
    pub(crate) failure: Option<String>,
    buffered_output: Vec<ProxyOutput>,
}

impl TraeCliProxyOutcome {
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
                        background::publish_serve_delta(separator);
                    }
                    background::publish_serve_delta(&text);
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

pub(crate) async fn run_traecli_proxy_turn(
    cwd: &Path,
    writable_roots: &[PathBuf],
    session_id: Option<&str>,
    identity: &ExecutionIdentity,
    prompt: &str,
    cancel: Arc<AtomicBool>,
    usage_account: LlmUsageAccount,
    output_mode: ProxyOutputMode,
) -> io::Result<TraeCliProxyOutcome> {
    let mut command = Command::new(traecli_binary());
    command
        .args(build_exec_args(
            cwd,
            session_id,
            identity.model.clone(),
            identity.reasoning_effort.as_deref(),
            TRAECLI_HOST_SANDBOX,
            writable_roots,
        ))
        // Exec reads the prompt through EOF and has no user-input or approval
        // request/reply channel. Display assistant questions as text and send
        // the user's next reply in a resume turn.
        .arg("-")
        .current_dir(cwd)
        // Inherit the host environment and apply the native user-only grant guard.
        .env(crate::ai::write_roots::AGENT_COMMAND_ENV, "1");
    let prompt = prompt.to_string();
    let resuming = session_id.is_some();
    let settlement = UsageSettlement::new(usage_account, identity.model.clone(), "proxy:traecli")
        .ok_or_else(|| io::Error::other("proxy turn cancelled during shutdown"))?;
    let usage = BackendId::TRAECLI
        .resolve()
        .usage_accounting(settlement, session_id);
    tokio::task::spawn_blocking(move || {
        run_proxy_exec(command, prompt, resuming, &cancel, usage, output_mode)
    })
    .await
    .map_err(io::Error::other)?
}

fn run_proxy_exec(
    mut command: Command,
    prompt: String,
    resuming: bool,
    cancel: &AtomicBool,
    mut usage: Option<Box<dyn BackendUsageAccounting>>,
    output_mode: ProxyOutputMode,
) -> io::Result<TraeCliProxyOutcome> {
    if cancel.load(Ordering::Acquire) {
        return Ok(TraeCliProxyOutcome::default());
    }
    let mut child = TraeCliChildGuard::spawn(&mut command, true)?;
    let (send, receive) = mpsc::sync_channel(OUTPUT_QUEUE_SIZE);
    let stdout_send = send.clone();
    let stdout = spawn_exec_stdout(child.stdout.take().expect("piped stdout"), move |line| {
        if let Some(accounting) = usage.as_mut() {
            accounting.record_event(&line);
        }
        // The display can finish before the reader reaches EOF. Settle
        // any remaining usage even if there is no display consumer.
        let _ = stdout_send.send(OutputLine::Stdout(line));
    });
    read_lines(child.stderr.take().expect("piped stderr"), move |line| {
        send.send(OutputLine::Stderr(line)).is_ok()
    });
    let _stdin_writer = write_exec_prompt(&mut child, prompt);

    let mut trace = ExecTrace {
        output_mode,
        ..Default::default()
    };
    let status = loop {
        if cancel.load(Ordering::Acquire) {
            child.stop();
            break None;
        }
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        match receive.recv_timeout(TRAECLI_POLL_INTERVAL) {
            Ok(line) => trace.render(line),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                std::thread::sleep(TRAECLI_POLL_INTERVAL);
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
        trace.render(line);
    }
    for line in receive.try_iter().take(OUTPUT_QUEUE_SIZE) {
        trace.render(line);
    }

    let resume_rejected = resuming
        && status.is_some()
        && !trace.turn_started
        && trace.session_lookup_failed
        && (trace.error.is_some() || status.is_some_and(|status| !status.success()));
    let mut failure = None;
    if let Some(status) = status {
        if !resume_rejected {
            if !status.success() {
                let message = format!("[proxy] TraeCLI exited with {status}.");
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
                } else if trace.answer.trim().is_empty()
                    && (!trace.turn_completed || trace.activity.is_empty())
                {
                    Some("[proxy] TraeCLI exited without an assistant reply.".to_owned())
                } else {
                    None
                };
            }
        }
    } else if background::serve_live_streaming() {
        print_command_output("[proxy] TraeCLI interrupted.");
    } else {
        print_output_stderr_line("[proxy] TraeCLI interrupted.");
    }
    Ok(TraeCliProxyOutcome {
        session_id: trace.session_id,
        turn_started: trace.turn_started,
        resume_rejected,
        answer: trace.answer,
        activity: trace.activity,
        failure,
        buffered_output: trace.buffered_output,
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
struct ExecTrace {
    session_id: Option<String>,
    turn_started: bool,
    turn_completed: bool,
    answer: String,
    activity: Vec<String>,
    activity_json_bytes: usize,
    activity_limit_reached: bool,
    error: Option<String>,
    session_lookup_failed: bool,
    output_mode: ProxyOutputMode,
    buffered_output: Vec<ProxyOutput>,
}

impl ExecTrace {
    fn output(&mut self, event: ProxyOutput) {
        match &self.output_mode {
            ProxyOutputMode::Buffered { .. } => self.buffered_output.push(event),
            ProxyOutputMode::Streaming(input_id) => event.publish(Some(*input_id)),
            ProxyOutputMode::Terminal => event.publish(None),
        }
    }

    fn record_activity(&mut self, text: String, failed: bool) {
        if self.activity_limit_reached {
            return;
        }
        // Reserve the marker, list delimiters and separators. Budget the
        // encoded preview so control-character escaping counts toward the limit.
        let bytes = serde_json::to_string(&text)
            .expect("a string serializes to JSON")
            .len()
            + 1;
        let marker_bytes = ACTIVITY_LIMIT_MARKER.len() + 3;
        self.activity_limit_reached = self.activity.len() + 1 >= MAX_ACTIVITY_ITEMS
            || self.activity_json_bytes + bytes + marker_bytes + 2 > MAX_ACTIVITY_JSON_BYTES;
        let (text, failed) = if self.activity_limit_reached {
            (ACTIVITY_LIMIT_MARKER.to_owned(), false)
        } else {
            self.activity_json_bytes += bytes;
            (text, failed)
        };
        let index = self.activity.len();
        self.activity.push(text.clone());
        self.output(ProxyOutput::Activity {
            text,
            failed,
            index,
        });
    }

    fn render(&mut self, line: OutputLine) {
        let line = match line {
            OutputLine::Stderr(line) => {
                self.session_lookup_failed |= is_session_lookup_failure(&line);
                print_output_stderr_line(&sanitize_for_terminal(&line));
                return;
            }
            OutputLine::Stdout(line) => line,
        };
        let Ok(event) = serde_json::from_str::<Value>(&line) else {
            self.session_lookup_failed |= is_session_lookup_failure(&line);
            print_line(&sanitize_for_terminal(&line));
            return;
        };
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
        if let Some(id) = thread_started_id(&event)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            self.session_id = Some(id.to_string());
        }
        let started =
            matches!(kind, "turn.started" | "turn.completed") || kind.starts_with("item.");
        if started && !self.turn_started
            && let ProxyOutputMode::Buffered { delivery_id } = &self.output_mode
        {
            background::publish_serve_frame(ServeLiveKind::ProxySideNoteStarted, delivery_id);
        }
        self.turn_started |= started;
        self.turn_completed |= kind == "turn.completed";
        if let Some(text) = completed_agent_message(&event) {
            let text = sanitize_for_terminal(text);
            let separator = if self.answer.is_empty() { "" } else { "\n\n" };
            self.answer.push_str(separator);
            self.answer.push_str(&text);
            self.output(ProxyOutput::Answer { separator, text });
        } else if matches!(kind, "error" | "turn.failed") {
            let message = exec_error_message(&event).unwrap_or("TraeCLI reported an error.");
            self.session_lookup_failed |= is_session_lookup_failure(message);
            let message = format!("[traecli] {}", sanitize_for_terminal(message));
            if !background::serve_live_streaming() {
                print_output_stderr_line(&message);
            }
            self.error = Some(message);
        } else if matches!(kind, "item.started" | "item.failed")
            && let Some(item) = event.get("item")
            && matches!(
                item.get("type").and_then(Value::as_str),
                Some("command_execution" | "tool_call" | "tool_use")
            )
        {
            let failed = kind == "item.failed";
            let status = if failed { "Failed — " } else { "" };
            let text = sanitize_for_terminal(&traecli_item_activity(item));
            self.record_activity(format!("[traecli] {status}{text}"), failed);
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
    use super::*;
    use std::time::Duration;
    use crate::ai::background::{
        ServeLiveKind, capture_serve_frames, with_serve_live_streaming_for_test,
    };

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
                    command,
                    prompt.to_owned(),
                    false,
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
        for (started, resume_rejected) in [("", true), (r#"{"type":"turn.started"}"#, false)] {
            let mut command = Command::new("sh");
            command.args([
                "-c",
                r#"cat >/dev/null
printf '%s\n' "$1" '{"type":"error","message":"thread not found"}'
exit 1"#,
                "proxy-fixture",
                started,
            ]);
            let outcome = with_serve_live_streaming_for_test(true, || {
                run_proxy_exec(
                    command,
                    "test".to_owned(),
                    true,
                    &AtomicBool::new(false),
                    None,
                    ProxyOutputMode::Terminal,
                )
            })
            .unwrap();
            assert_eq!(outcome.resume_rejected, resume_rejected);
            assert_eq!(outcome.failure.is_none(), resume_rejected);
        }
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
                            command,
                            "test".to_owned(),
                            false,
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
                    command,
                    "test".into(),
                    true,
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
        assert_eq!(frames[0], (ServeLiveKind::Delta, "first".into()));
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
                (ServeLiveKind::Delta, "\n\n".into()),
                (ServeLiveKind::Delta, "second".into()),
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
                    command,
                    "test".into(),
                    false,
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
    fn serve_proxy_activity_previews_are_bounded_and_report_omissions() {
        for (name, count_bound) in [("read".to_owned(), true), ("界".repeat(4_000), false)] {
            let event = serde_json::json!({"type":"item.started", "item":{"type":"tool_use", "name": name}});
            let line = event.to_string();
            let mut trace = ExecTrace {
                output_mode: ProxyOutputMode::Buffered {
                    delivery_id: "pending-note".into(),
                },
                ..Default::default()
            };
            for _ in 0..MAX_ACTIVITY_ITEMS + 2 {
                trace.render(OutputLine::Stdout(line.clone()));
            }
            assert_eq!(trace.activity.last().unwrap(), ACTIVITY_LIMIT_MARKER);
            assert_eq!(trace.activity.len() == MAX_ACTIVITY_ITEMS, count_bound);
            assert_eq!(trace.buffered_output.len(), trace.activity.len());
            assert!(serde_json::to_vec(&trace.activity).unwrap().len() <= MAX_ACTIVITY_JSON_BYTES);
            let (_, frames) = capture_serve_frames(|| {
                with_serve_live_streaming_for_test(true, || {
                    for event in trace.buffered_output {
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
            assert_eq!(frames.len(), trace.activity.len());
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
printf '%s\n' '{"type":"item.completed","item":{"type":"agent_message","text":"fixture reply"}}'
printf '%s\n' '{"type":"turn.completed"}'"#,
            ]);
            let outcome = run_proxy_exec(
                command,
                "test".into(),
                false,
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
        }
    }
}
