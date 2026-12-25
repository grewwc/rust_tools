//! Line-delimited JSON-RPC over the pipes of an owned app-server process.

use std::{
    fmt, io,
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use rust_tools::commonw::FastMap;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{ChildStderr, ChildStdin, ChildStdout},
    sync::{mpsc, oneshot},
    task::JoinHandle,
    time::timeout,
};

use super::super::{exec::process::ExecChildGuard, registry::lock_unpoisoned};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_MESSAGE_BYTES: usize = 32 * 1024 * 1024;
const OUTBOUND_CAPACITY: usize = 64;
const NOTIFICATION_CAPACITY: usize = 4_096;
const STDERR_TAIL_BYTES: usize = 16 * 1024;

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RpcFailure {
    pub(crate) code: i64,
    pub(crate) message: String,
    #[serde(default)]
    pub(crate) data: Value,
}

#[derive(Clone, Debug)]
pub(crate) enum AppServerError {
    Unsupported(String),
    Transport(String),
    Protocol(String),
    InvalidInput(String),
    InputRejected(String),
    Timeout(&'static str),
    Remote(RpcFailure),
}

impl fmt::Display for AppServerError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(message) => write!(output, "app-server unavailable: {message}"),
            Self::Transport(message) => write!(output, "app-server transport: {message}"),
            Self::Protocol(message) => write!(output, "app-server protocol: {message}"),
            Self::InvalidInput(message) => write!(output, "app-server input: {message}"),
            Self::InputRejected(message) => write!(output, "app-server rejected input: {message}"),
            Self::Timeout(method) => write!(output, "app-server request {method} timed out"),
            Self::Remote(error) => {
                write!(output, "app-server error {}: {}", error.code, error.message)
            }
        }
    }
}

impl std::error::Error for AppServerError {}

impl From<io::Error> for AppServerError {
    fn from(error: io::Error) -> Self {
        Self::Transport(error.to_string())
    }
}

pub(super) type Response = Result<Value, AppServerError>;
type ServerRequestHandler = fn(&str) -> Option<Value>;

pub(super) enum Notification {
    Event { method: String, params: Value },
    SteerResponse { id: u64, response: Response },
}

enum PendingResponse {
    Request(oneshot::Sender<Response>),
    Steer,
}

struct State {
    pending: FastMap<u64, PendingResponse>,
    notifications: Option<mpsc::Sender<Notification>>,
    failure: Option<AppServerError>,
}

struct Shared {
    state: Mutex<State>,
    stderr_tail: Mutex<Vec<u8>>,
}

impl Shared {
    fn close(&self, error: AppServerError) {
        let mut state = lock_unpoisoned(&self.state);
        if state.failure.is_none() {
            state.failure = Some(error.clone());
            state.notifications.take();
            for (_, pending) in state.pending.drain() {
                if let PendingResponse::Request(pending) = pending {
                    let _ = pending.send(Err(error.clone()));
                }
            }
        }
    }

    fn failure(&self) -> AppServerError {
        lock_unpoisoned(&self.state)
            .failure
            .clone()
            .unwrap_or_else(|| AppServerError::Transport("connection closed".into()))
    }
}

pub(super) struct RpcNotifications {
    receiver: mpsc::Receiver<Notification>,
    shared: Arc<Shared>,
}

impl RpcNotifications {
    pub(super) async fn next(&mut self) -> Result<Notification, AppServerError> {
        self.receiver
            .recv()
            .await
            .ok_or_else(|| self.shared.failure())
    }
}

pub(super) struct RpcClient {
    child: ExecChildGuard,
    io_tasks: [JoinHandle<()>; 3],
    outgoing: mpsc::Sender<Vec<u8>>,
    next_id: AtomicU64,
    shared: Arc<Shared>,
}

impl RpcClient {
    pub(super) fn spawn(
        mut command: Command,
        on_server_request: ServerRequestHandler,
    ) -> Result<(Self, RpcNotifications), AppServerError> {
        let mut child = ExecChildGuard::spawn(&mut command, true)?;
        let stdin = ChildStdin::from_std(child.stdin.take().expect("piped stdin"))?;
        let stdout = ChildStdout::from_std(child.stdout.take().expect("piped stdout"))?;
        let stderr = ChildStderr::from_std(child.stderr.take().expect("piped stderr"))?;
        let (outgoing, writes) = mpsc::channel(OUTBOUND_CAPACITY);
        let (notifications, receiver) = mpsc::channel(NOTIFICATION_CAPACITY);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                pending: FastMap::default(),
                notifications: Some(notifications),
                failure: None,
            }),
            stderr_tail: Mutex::new(Vec::new()),
        });
        let io_tasks = [
            tokio::spawn(read_stdout(
                stdout,
                outgoing.clone(),
                shared.clone(),
                on_server_request,
            )),
            tokio::spawn(write_stdin(stdin, writes, shared.clone())),
            tokio::spawn(read_stderr(stderr, shared.clone())),
        ];
        Ok((
            Self {
                child,
                io_tasks,
                outgoing,
                next_id: AtomicU64::new(1),
                shared: shared.clone(),
            },
            RpcNotifications { receiver, shared },
        ))
    }

    /// A timeout or cancelled caller may have already sent the request.
    pub(super) async fn request(&self, method: &'static str, params: Value) -> Response {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (respond, response) = oneshot::channel();
        {
            let mut state = lock_unpoisoned(&self.shared.state);
            if let Some(error) = &state.failure {
                return Err(error.clone());
            }
            state.pending.insert(id, PendingResponse::Request(respond));
        }
        let _pending = PendingRequest {
            shared: &self.shared,
            id,
        };
        timeout(REQUEST_TIMEOUT, async {
            self.send(json!({"id": id, "method": method, "params": params}))
                .await?;
            response
                .await
                .unwrap_or_else(|_| Err(self.shared.failure()))
        })
        .await
        .map_err(|_| AppServerError::Timeout(method))?
    }

    /// Deliver steer acknowledgements in wire order with user items and prose.
    pub(super) fn request_steer(&self, params: Value) -> Result<u64, AppServerError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut state = lock_unpoisoned(&self.shared.state);
        if let Some(error) = &state.failure {
            return Err(error.clone());
        }
        self.outgoing
            .try_send(encode(
                &json!({"id": id, "method": "turn/steer", "params": params}),
            ))
            .map_err(|error| AppServerError::Transport(format!("cannot enqueue steer: {error}")))?;
        state.pending.insert(id, PendingResponse::Steer);
        Ok(id)
    }

    pub(super) fn forget_steer(&self, id: u64) {
        lock_unpoisoned(&self.shared.state).pending.remove(&id);
    }

    pub(super) async fn notify(&self, method: &'static str) -> Result<(), AppServerError> {
        timeout(REQUEST_TIMEOUT, self.send(json!({"method": method})))
            .await
            .map_err(|_| AppServerError::Timeout(method))?
    }

    async fn send(&self, value: Value) -> Result<(), AppServerError> {
        self.outgoing
            .send(encode(&value))
            .await
            .map_err(|_| self.shared.failure())
    }

    pub(super) fn stderr_tail(&self) -> String {
        String::from_utf8_lossy(&lock_unpoisoned(&self.shared.stderr_tail)).into_owned()
    }

    pub(super) async fn startup_stderr(&mut self) -> String {
        // Stdout can close before the independent stderr reader has run.
        let _ = timeout(Duration::from_millis(150), &mut self.io_tasks[2]).await;
        self.stderr_tail()
    }
}

impl Drop for RpcClient {
    fn drop(&mut self) {
        self.shared
            .close(AppServerError::Transport("connection closed".into()));
        for task in &self.io_tasks {
            task.abort();
        }
        // Stop the entire group while the unreaped child still reserves its PID.
        let _ = self.child.stop();
    }
}

struct PendingRequest<'a> {
    shared: &'a Shared,
    id: u64,
}

impl Drop for PendingRequest<'_> {
    fn drop(&mut self) {
        lock_unpoisoned(&self.shared.state).pending.remove(&self.id);
    }
}

fn encode(value: &Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(value).expect("a JSON value is serializable");
    bytes.push(b'\n');
    bytes
}

async fn write_stdin(
    mut stdin: ChildStdin,
    mut writes: mpsc::Receiver<Vec<u8>>,
    shared: Arc<Shared>,
) {
    while let Some(bytes) = writes.recv().await {
        if let Err(error) = stdin.write_all(&bytes).await {
            shared.close(error.into());
            return;
        }
    }
}

async fn read_stderr(mut stderr: ChildStderr, shared: Arc<Shared>) {
    let mut buffer = [0; 4096];
    while let Ok(size @ 1..) = stderr.read(&mut buffer).await {
        let mut tail = lock_unpoisoned(&shared.stderr_tail);
        let excess = (tail.len() + size).saturating_sub(STDERR_TAIL_BYTES);
        tail.drain(..excess);
        tail.extend_from_slice(&buffer[..size]);
    }
}

async fn read_stdout(
    stdout: ChildStdout,
    outgoing: mpsc::Sender<Vec<u8>>,
    shared: Arc<Shared>,
    on_server_request: ServerRequestHandler,
) {
    let mut reader = BufReader::new(stdout);
    let mut line = Vec::new();
    let error = loop {
        line.clear();
        match (&mut reader)
            .take((MAX_MESSAGE_BYTES + 1) as u64)
            .read_until(b'\n', &mut line)
            .await
        {
            Ok(0) => break AppServerError::Transport("stdout closed".into()),
            Ok(size) if size > MAX_MESSAGE_BYTES => {
                break AppServerError::Protocol("stdout message exceeded the size limit".into());
            }
            Ok(_) => {}
            Err(error) => break error.into(),
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let message = match serde_json::from_slice(&line) {
            Ok(message) => message,
            Err(error) => {
                break AppServerError::Protocol(format!("invalid JSON on stdout: {error}"));
            }
        };
        if let Err(error) = dispatch(message, &outgoing, &shared, on_server_request) {
            break error;
        }
    };
    shared.close(error);
}

fn dispatch(
    message: Value,
    outgoing: &mpsc::Sender<Vec<u8>>,
    shared: &Shared,
    on_server_request: ServerRequestHandler,
) -> Result<(), AppServerError> {
    let Value::Object(mut message) = message else {
        return Err(AppServerError::Protocol(
            "expected a JSON-RPC object".into(),
        ));
    };
    let id = message.remove("id");
    if let Some(id) = &id
        && !(id.is_string() || id.is_i64() || id.is_u64())
    {
        return Err(AppServerError::Protocol("invalid JSON-RPC id".into()));
    }
    if let Some(method) = message.remove("method") {
        let Value::String(method) = method else {
            return Err(AppServerError::Protocol("invalid JSON-RPC method".into()));
        };
        if let Some(id) = id {
            let response = match on_server_request(&method) {
                Some(result) => json!({"id": id, "result": result}),
                None => {
                    json!({"id": id, "error": {"code": -32601, "message": "No handler for this server request"}})
                }
            };
            outgoing.try_send(encode(&response)).map_err(|_| {
                AppServerError::Transport("could not send a reply to the server".into())
            })?;
        } else {
            let state = lock_unpoisoned(&shared.state);
            enqueue_notification(
                &state,
                Notification::Event {
                    method,
                    params: message.remove("params").unwrap_or(Value::Null),
                },
            )?;
        }
        return Ok(());
    }
    let id = id.ok_or_else(|| AppServerError::Protocol("response is missing its id".into()))?;
    let response = match (message.remove("result"), message.remove("error")) {
        (Some(result), None) => Ok(result),
        (None, Some(error)) => Err(AppServerError::Remote(
            serde_json::from_value(error)
                .map_err(|_| AppServerError::Protocol("invalid JSON-RPC error object".into()))?,
        )),
        _ => {
            return Err(AppServerError::Protocol(
                "expected a JSON-RPC result or error".into(),
            ));
        }
    };
    if let Some(id) = id.as_u64() {
        let mut state = lock_unpoisoned(&shared.state);
        match state.pending.remove(&id) {
            Some(PendingResponse::Request(pending)) => {
                let _ = pending.send(response);
            }
            Some(PendingResponse::Steer) => {
                enqueue_notification(&state, Notification::SteerResponse { id, response })?;
            }
            None => {}
        }
    }
    Ok(())
}

fn enqueue_notification(state: &State, event: Notification) -> Result<(), AppServerError> {
    if let Some(notifications) = &state.notifications
        && let Err(mpsc::error::TrySendError::Full(_)) = notifications.try_send(event)
    {
        return Err(AppServerError::Transport(
            "notification queue is full".into(),
        ));
    }
    Ok(())
}
