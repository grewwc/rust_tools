//! Remote confirmation and text input for serve turn children.
//!
//! A serve turn child has no terminal. When a tool needs explicit confirmation
//! or a free-text answer, the child publishes a request frame on the serve live
//! FIFO. The daemon relays it to the client and writes one answer line into the
//! child's stdin, which this module reads.
//!
//! Frame payloads are JSON: `{"id":<u64>,"prompt":"..."}` for the request and
//! `{"id":<u64>}` for the resolution. The stdin line carries the request id
//! and an answer (`yes`, `no`, input text, or null on input cancellation).
//! The id prevents a late answer to a canceled request from deciding a later one.

use std::io::BufRead;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::ai::{
    background::{self, ServeLiveKind},
    driver::runtime_ctx,
};

/// Confirmation requests issued by this process, monotonic per turn child.
static NEXT_CONFIRM_ID: AtomicU64 = AtomicU64::new(1);

#[derive(serde::Deserialize, serde::Serialize)]
pub(in crate::ai) struct ServeAnswer {
    pub(in crate::ai) id: u64,
    pub(in crate::ai) answer: Option<String>,
}

// The process reader owns stdin independently of any pending question.
static ANSWERS: OnceLock<Option<Arc<AnswerChannel>>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_ANSWERS: std::cell::RefCell<Option<(Arc<AnswerChannel>, Duration)>> =
        const { std::cell::RefCell::new(None) };
}

const WORKER_CONFIRMATION_TIMEOUT: Duration = Duration::from_secs(120);
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Starting budget for the prompt text inside one frame's payload.
const MAX_PROMPT_BYTES: usize = 1500;

/// Ceiling for the whole payload. The publisher splits an oversized payload
/// into fragments of the same kind, which a reader cannot reassemble into one
/// `{"id","prompt"}` object, so the question must fit in a single frame.
const MAX_PAYLOAD_BYTES: usize = background::MAX_SERVE_FRAME_BYTES - 64;

/// Marker that turns an ordinary input question into a phone-action request.
/// The client strips it, runs the action through the Android bridge, and
/// answers with one JSON line; the child reads that line as the tool result.
pub(crate) const NATIVE_PREFIX: &str = "@@aserve-native ";

/// Whether this turn child should route confirmation prompts to the serve
/// client instead of the local terminal. False in every non-serve process.
pub(crate) fn active() -> bool {
    #[cfg(test)]
    if TEST_ANSWERS.with(|answers| answers.borrow().is_some()) {
        return true;
    }
    background::serve_confirm_channel()
}

/// Use the current turn's cancellation flags when a synchronous tool asks.
pub(crate) fn confirm(prompt: &str) -> Option<bool> {
    let context = runtime_ctx::try_current();
    let unset = AtomicBool::new(false);
    let (cancel, shutdown) = context.as_ref().map_or((&unset, &unset), |context| {
        (&*context.app_proto.cancel_stream, &*context.app_proto.shutdown)
    });
    confirm_with_cancellation(
        prompt,
        cancel,
        shutdown,
        runtime_ctx::current_subagent_depth() > 0,
    )
}

/// The tool round drives middleware synchronously. Task timeout and cancellation
/// set the worker's flag before aborting, so check it while queued and waiting.
pub(super) fn confirm_with_cancellation(
    prompt: &str,
    cancel: &AtomicBool,
    shutdown: &AtomicBool,
    worker: bool,
) -> Option<bool> {
    let channel = answer_channel()?;
    let worker_timeout = WORKER_CONFIRMATION_TIMEOUT;
    #[cfg(test)]
    let worker_timeout = TEST_ANSWERS.with(|answers| {
        answers.borrow().as_ref().map_or(worker_timeout, |(_, timeout)| *timeout)
    });
    let wait = ConfirmationWait {
        cancel,
        shutdown,
        deadline: worker.then(|| Instant::now() + worker_timeout),
    };
    let ask = || {
        parse_confirmation(channel.exchange(
            prompt,
            ServeLiveKind::ConfirmRequest,
            ServeLiveKind::ConfirmDone,
            Some(&wait),
            background::publish_serve_frame,
        ))
    };
    // Keep the runtime available for the task timeout and other workers while
    // a Serve client decides. The channel also works without a Tokio runtime.
    if tokio::runtime::Handle::try_current()
        .is_ok_and(|handle| handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
    {
        tokio::task::block_in_place(ask)
    } else {
        ask()
    }
}

struct ConfirmationWait<'a> {
    cancel: &'a AtomicBool,
    shutdown: &'a AtomicBool,
    deadline: Option<Instant>,
}

impl ConfirmationWait<'_> {
    fn interrupted(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
            || self.shutdown.load(Ordering::Acquire)
            || self
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
    }

    fn interval(&self) -> Duration {
        self.deadline.map_or(CANCEL_POLL_INTERVAL, |deadline| {
            CANCEL_POLL_INTERVAL.min(deadline.saturating_duration_since(Instant::now()))
        })
    }
}

/// Ask the Android client to perform one phone action, blocking until it
/// answers. The response is a single-line JSON object (`{"ok":bool,...}`), so
/// it can travel through the same stdin channel as a free-text answer.
pub(crate) fn native(request: &serde_json::Value) -> Option<String> {
    if !active() {
        return None;
    }
    let prompt = format!("{NATIVE_PREFIX}{request}");
    if prompt.len() > MAX_PAYLOAD_BYTES {
        return None;
    }
    answer_channel()?.exchange(
        &prompt,
        ServeLiveKind::InputRequest,
        ServeLiveKind::InputDone,
        None,
        background::publish_serve_frame,
    )
}

fn answer_channel() -> Option<Arc<AnswerChannel>> {
    #[cfg(test)]
    if let Some(channel) = TEST_ANSWERS.with(|answers| {
        answers.borrow().as_ref().map(|(channel, _)| channel.clone())
    }) {
        return Some(channel);
    }
    if !active() {
        return None;
    }
    ANSWERS
        .get_or_init(|| {
            let channel = Arc::new(AnswerChannel::default());
            let reader = channel.clone();
            std::thread::Builder::new()
                .name("serve-answers".into())
                .spawn(move || {
                    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                        if let Ok(answer) = serde_json::from_str(&line) {
                            reader.deliver(answer);
                        }
                    }
                    reader.close();
                })
                .ok()?;
            Some(channel)
        })
        .clone()
}

#[derive(Default)]
struct AnswerChannel {
    state: Mutex<AnswerState>,
    changed: Condvar,
}

#[derive(Default)]
struct AnswerState {
    question: Option<u64>,
    answer: Option<ServeAnswer>,
    closed: bool,
}

impl AnswerChannel {
    fn lock(&self) -> MutexGuard<'_, AnswerState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn deliver(&self, answer: ServeAnswer) {
        let mut state = self.lock();
        if state.question == Some(answer.id) {
            state.answer = Some(answer);
            self.changed.notify_all();
        }
    }

    fn close(&self) {
        self.lock().closed = true;
        self.changed.notify_all();
    }

    fn wait<'a>(
        &self,
        state: MutexGuard<'a, AnswerState>,
        confirmation: Option<&ConfirmationWait<'_>>,
    ) -> MutexGuard<'a, AnswerState> {
        if let Some(confirmation) = confirmation {
            self.changed
                .wait_timeout(state, confirmation.interval())
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0
        } else {
            self.changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }
    }

    fn exchange(
        &self,
        prompt: &str,
        request_kind: ServeLiveKind,
        done_kind: ServeLiveKind,
        confirmation: Option<&ConfirmationWait<'_>>,
        publish: impl Fn(ServeLiveKind, &str),
    ) -> Option<String> {
        let interrupted = || confirmation.is_some_and(ConfirmationWait::interrupted);
        let mut state = self.lock();
        while state.question.is_some() && !state.closed && !interrupted() {
            state = self.wait(state, confirmation);
        }
        if state.closed || interrupted() {
            return None;
        }
        let id = NEXT_CONFIRM_ID.fetch_add(1, Ordering::Relaxed);
        let payload = match request_kind {
            ServeLiveKind::InputRequest => {
                serde_json::json!({ "id": id, "prompt": prompt }).to_string()
            }
            _ => request_payload(id, prompt),
        };
        if payload.len() > MAX_PAYLOAD_BYTES {
            return None;
        }
        state.question = Some(id);
        publish(request_kind, &payload);
        let answer = loop {
            if interrupted() {
                break None;
            }
            if let Some(reply) = state.answer.take() {
                break reply.answer;
            }
            if state.closed {
                break None;
            }
            state = self.wait(state, confirmation);
        };
        publish(done_kind, &serde_json::json!({ "id": id }).to_string());
        state.question = None;
        state.answer = None;
        self.changed.notify_all();
        answer
    }
}

fn parse_confirmation(answer: Option<String>) -> Option<bool> {
    match answer.as_deref() {
        Some("yes") => Some(true),
        Some("no") => Some(false),
        _ => None,
    }
}

/// Build the request payload, shrinking the prompt until the whole JSON fits
/// one frame. JSON escaping can expand a byte sixfold (control characters), so
/// a byte budget on the raw text is only a starting estimate.
fn request_payload(id: u64, prompt: &str) -> String {
    let mut budget = MAX_PROMPT_BYTES;
    loop {
        let payload = serde_json::json!({
            "id": id,
            "prompt": clamp_prompt(prompt, budget),
        })
        .to_string();
        if payload.len() <= MAX_PAYLOAD_BYTES || budget == 0 {
            return payload;
        }
        budget /= 2;
    }
}

/// Truncate `text` to `budget` bytes on a char boundary.
fn clamp_prompt(text: &str, budget: usize) -> &str {
    if text.len() <= budget {
        return text;
    }
    let mut end = budget;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::mpsc::{self, Sender};
    use std::thread;

    fn test_exchange(
        answers: &AnswerChannel,
        frames: &Sender<(u8, u64)>,
        cancel: &AtomicBool,
        timeout: Duration,
    ) -> Option<bool> {
        let shutdown = AtomicBool::new(false);
        let wait = ConfirmationWait {
            cancel,
            shutdown: &shutdown,
            deadline: Some(Instant::now() + timeout),
        };
        parse_confirmation(answers.exchange(
            "Allow tool?",
            ServeLiveKind::ConfirmRequest,
            ServeLiveKind::ConfirmDone,
            Some(&wait),
            |kind, payload| {
                let payload: serde_json::Value = serde_json::from_str(payload).unwrap();
                frames
                    .send((kind as u8, payload["id"].as_u64().unwrap()))
                    .unwrap();
            },
        ))
    }

    #[test]
    fn permission_confirmation_timeout_releases_channel_and_ignores_late_reply() {
        let answers = AnswerChannel::default();
        let (publish, frames) = mpsc::channel();
        let cancel = AtomicBool::new(false);
        assert_eq!(
            test_exchange(&answers, &publish, &cancel, Duration::from_millis(20)),
            None
        );
        let (kind, expired) = frames.try_recv().unwrap();
        assert_eq!(kind, ServeLiveKind::ConfirmRequest as u8);
        assert_eq!(
            frames.try_recv().unwrap(),
            (ServeLiveKind::ConfirmDone as u8, expired)
        );

        thread::scope(|scope| {
            let worker =
                scope.spawn(|| test_exchange(&answers, &publish, &cancel, Duration::from_secs(2)));
            let (_, id) = frames.recv_timeout(Duration::from_secs(1)).unwrap();
            assert_ne!(expired, id);
            answers.deliver(ServeAnswer {
                id: expired,
                answer: Some("yes".into()),
            });
            answers.deliver(ServeAnswer {
                id,
                answer: Some("no".into()),
            });
            assert_eq!(worker.join().unwrap(), Some(false));
        });
    }

    #[test]
    fn permission_confirmation_cancel_while_queued_does_not_publish() {
        let answers = AnswerChannel::default();
        answers.lock().question = Some(u64::MAX);
        let (publish, frames) = mpsc::channel();
        let cancel = AtomicBool::new(false);

        thread::scope(|scope| {
            let worker =
                scope.spawn(|| test_exchange(&answers, &publish, &cancel, Duration::from_secs(2)));
            cancel.store(true, Ordering::Release);
            assert_eq!(worker.join().unwrap(), None);
        });
        assert!(frames.try_recv().is_err());
        assert_eq!(answers.lock().question, Some(u64::MAX));
    }

    #[test]
    fn permission_confirmation_worker_cancel_releases_channel_and_stop_delivers_eof() {
        let answers = AnswerChannel::default();
        let (publish, frames) = mpsc::channel();
        let cancel = AtomicBool::new(false);

        thread::scope(|scope| {
            // The production tool round drives the port with this synchronous executor.
            let worker = scope.spawn(|| {
                futures_executor::block_on(async {
                    test_exchange(&answers, &publish, &cancel, Duration::from_secs(2))
                })
            });
            let (_, first) = frames.recv_timeout(Duration::from_secs(1)).unwrap();
            cancel.store(true, Ordering::Release);
            assert_eq!(
                frames.recv_timeout(Duration::from_secs(1)).unwrap(),
                (ServeLiveKind::ConfirmDone as u8, first)
            );
            assert_eq!(worker.join().unwrap(), None);

            cancel.store(false, Ordering::Release);
            let next =
                scope.spawn(|| test_exchange(&answers, &publish, &cancel, Duration::from_secs(2)));
            let (kind, id) = frames.recv_timeout(Duration::from_secs(1)).unwrap();
            assert_eq!(kind, ServeLiveKind::ConfirmRequest as u8);
            assert_ne!(first, id);
            answers.close();
            assert_eq!(
                frames.recv_timeout(Duration::from_secs(1)).unwrap(),
                (ServeLiveKind::ConfirmDone as u8, id)
            );
            assert_eq!(next.join().unwrap(), None);
        });
    }

    #[test]
    fn git_confirmation_cancel_timeout_and_stop_release_the_sync_command() {
        use crate::ai::{mcp::McpClient, tools::command_tools::execute_command};

        for cause in ["cancel", "timeout", "stop"] {
            let answers = Arc::new(AnswerChannel::default());
            let cancel = Arc::new(AtomicBool::new(false));
            let (done, result) = mpsc::channel();
            thread::scope(|scope| {
                let worker_answers = answers.clone();
                let worker_cancel = cancel.clone();
                let worker = scope.spawn(move || {
                    let timeout = if cause == "timeout" {
                        Duration::from_millis(100)
                    } else {
                        Duration::from_secs(10)
                    };
                    TEST_ANSWERS.with(|slot| *slot.borrow_mut() = Some((worker_answers, timeout)));
                    let app = crate::ai::tests::test_app_with_cancel_stream(worker_cancel);
                    let context = runtime_ctx::DriverContext::new(
                        app,
                        Arc::new(Mutex::new(McpClient::new())),
                        Arc::new(Vec::new()),
                        Arc::new(Vec::new()),
                    );
                    let exchange = background::capture_serve_frames(|| {
                        background::with_serve_live_streaming_for_test(true, || {
                            runtime_ctx::DRIVER_CTX.sync_scope(context, || {
                                runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
                                    futures_executor::block_on(async {
                                        execute_command(&serde_json::json!({
                                            "command": "git commit -m 'fixture approval'"
                                        }))
                                    })
                                })
                            })
                        })
                    });
                    done.send(exchange).unwrap();
                });
                if cause != "timeout" {
                    let deadline = Instant::now() + Duration::from_secs(2);
                    while answers.lock().question.is_none() && Instant::now() < deadline {
                        thread::sleep(Duration::from_millis(2));
                    }
                    if answers.lock().question.is_none() {
                        answers.close();
                        panic!("Git question did not open for {cause}");
                    }
                    if cause == "stop" {
                        // Stop closes the answer pipe, which reports EOF on this channel.
                        answers.close();
                    } else {
                        cancel.store(true, Ordering::Release);
                    }
                }
                let exchange = result.recv_timeout(Duration::from_secs(2));
                answers.close();
                worker.join().unwrap();
                let (result, frames) = exchange.expect("the Git command stopped waiting");
                assert_eq!(
                    result.unwrap_err(),
                    "git commit canceled by user (Ctrl+C)",
                    "{cause}"
                );
                let [(ServeLiveKind::ConfirmRequest, request), (ServeLiveKind::ConfirmDone, done)] =
                    frames.as_slice()
                else {
                    panic!("expected a Git confirmation and its close frame")
                };
                let request: serde_json::Value = serde_json::from_str(request).unwrap();
                let done: serde_json::Value = serde_json::from_str(done).unwrap();
                assert!(request["prompt"].as_str().unwrap().contains("Confirm git commit"));
                assert_eq!(request["id"], done["id"]);
                assert!(answers.lock().question.is_none());
            });
        }
    }

    /// A prompt full of control characters still yields one frame's worth of
    /// JSON: a larger payload would be published as fragments the daemon
    /// cannot reassemble, leaving the question unanswerable while this process
    /// waits on stdin.
    #[test]
    fn request_payload_always_fits_one_frame() {
        let heavy = "\u{1}".repeat(20_000);
        let payload = request_payload(7, &heavy);
        assert!(
            payload.len() <= MAX_PAYLOAD_BYTES,
            "payload is {} bytes",
            payload.len()
        );
        let value: serde_json::Value = serde_json::from_str(&payload).expect("valid json");
        assert_eq!(value["id"], 7);
        // A normal prompt travels untruncated.
        let plain = request_payload(1, "Confirm git commit: git commit -m x");
        assert!(plain.contains("Confirm git commit"));
        assert!(!plain.contains("truncated"));
    }
}
