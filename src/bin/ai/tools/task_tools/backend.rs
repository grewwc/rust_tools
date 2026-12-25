//! Shared subagent backend contract. Backends register their capabilities and
//! execution adapters in `backends`; legacy names remain compatibility aliases.

use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Command;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use aios_kernel::primitives::{LlmReportedTokens, LlmUsageAttribution, LlmUsageReceipt};
use serde_json::Value;
use tokio::runtime::Handle;

use crate::ai::driver::runtime_ctx::{self, SubagentPhaseSlot, SubagentProgressSnapshot};
use crate::ai::request::LlmUsageAccount;

use super::backend_session::{DeferredNotes, SessionSlot};

/// Canonical registration key. Aliases belong to descriptors, never to this key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BackendId(&'static str);

impl BackendId {
    pub(crate) const KERNEL: Self = Self::new("kernel");
    pub(crate) const TRAECLI: Self = Self::new("traecli");
    pub(crate) const CODEX: Self = Self::new("codex");

    // Keep source compatibility for the existing runner and focused tests.
    #[allow(non_upper_case_globals)]
    pub(crate) const Kernel: Self = Self::KERNEL;
    #[allow(non_upper_case_globals)]
    pub(crate) const TraeCli: Self = Self::TRAECLI;

    pub(crate) const fn id(self) -> Self {
        self
    }

    pub(crate) const fn new(canonical: &'static str) -> Self {
        Self(canonical)
    }

    pub(crate) const fn as_str(self) -> &'static str {
        self.0
    }

    pub(crate) fn resolve(self) -> Arc<dyn Backend> {
        super::backends::backend_registry()
            .get(self)
            .expect("selected subagent backend must be registered")
    }

    pub(crate) fn parse_optional(value: Option<&Value>) -> Result<Option<Self>, String> {
        super::backends::backend_registry().parse_optional(value)
    }

    pub(crate) fn parse(value: Option<&Value>) -> Result<Self, String> {
        Ok(Self::parse_optional(value)?.unwrap_or(Self::KERNEL))
    }

    /// Stored values are canonical IDs. Absent, empty, and unknown values fall
    /// back to the kernel backend, an ordinary in-process conversation; the
    /// TraeCLI preference belongs to the client picker, not to this resolver.
    pub(crate) fn from_stored(value: Option<&str>) -> Self {
        Self::canonical_stored(value).unwrap_or(Self::KERNEL)
    }

    /// Resolve a stored value only when it names a registered canonical ID.
    pub(crate) fn canonical_stored(value: Option<&str>) -> Option<Self> {
        value.and_then(|name| super::backends::backend_registry().canonical_id(name))
    }

    /// Preserve explicit choices independently of the session default.
    pub(crate) fn stored_value(self) -> Option<String> {
        Some(self.as_str().to_string())
    }

    #[cfg(test)]
    pub(crate) fn is_traecli(self) -> bool {
        self == Self::TRAECLI
    }
}

impl Default for BackendId {
    fn default() -> Self {
        Self::KERNEL
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SideNoteMode {
    Live,
    DeferredContinuation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecutionMode {
    KernelDriver,
    External,
}

/// Backend-specific wording and schema fragments used by shared consumers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BackendText {
    pub(crate) display_name: &'static str,
    pub(crate) default_progress: &'static str,
    pub(crate) worker_model_label: Option<&'static str>,
    pub(crate) model_reason: Option<&'static str>,
    pub(crate) preflight_error: Option<&'static str>,
    pub(crate) continue_target_error: Option<&'static str>,
    pub(crate) session_footer: Option<&'static str>,
    pub(crate) worker_model_schema: Option<&'static str>,
    pub(crate) continuation_schema: Option<&'static str>,
    /// Description of the per-call `backend_sandbox` field.
    pub(crate) sandbox_schema: Option<&'static str>,
}

/// Shell completion discovers models lazily, independently of registration.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ModelDiscoveryKind {
    Command(&'static [&'static str]),
    Runtime,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ModelDiscovery {
    pub(crate) binary: &'static str,
    pub(crate) binary_env: &'static str,
    pub(crate) kind: ModelDiscoveryKind,
    /// Retains existing shell cache variable names for compatibility.
    pub(crate) cache_key: &'static str,
}

/// Static metadata. Constructing the registry must not launch model discovery.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Descriptor {
    pub(crate) id: BackendId,
    /// Includes the canonical name and every accepted task-field alias.
    pub(crate) task_names: &'static [&'static str],
    /// Includes every accepted `/use` name, independently of task-field aliases.
    pub(crate) use_names: &'static [&'static str],
    /// Whether `/use` and `/subagent` accept a model pick for this backend:
    /// a worker model for an external backend, the kernel model for the kernel
    /// backend.
    pub(crate) supports_model_pick: bool,
    pub(crate) supports_worker_model: bool,
    pub(crate) supports_resume: bool,
    /// Whether the backend maps the per-call `backend_sandbox` field onto its
    /// own isolation control; other backends reject the field.
    pub(crate) supports_sandbox: bool,
    pub(crate) supports_proxy: bool,
    /// The backend manages its own private working directory for resumable threads.
    pub(crate) manages_private_cwd: bool,
    pub(crate) side_notes: SideNoteMode,
    pub(crate) display_order: u16,
    pub(crate) use_order: u16,
    pub(crate) model_discovery: Option<ModelDiscovery>,
    pub(crate) text: BackendText,
}

pub(crate) struct Admission<'a> {
    /// Backend-independent depth, permissions, and task limits remain upstream.
    pub(crate) external_spec: Option<&'a ExternalSubagentSpec>,
}

pub(crate) struct ModelContext<'a> {
    pub(crate) kernel_model: &'a str,
    pub(crate) worker_model: WorkerModelInput<'a>,
    /// Already-resolved kernel display label and external wire effort.
    pub(crate) kernel_reasoning_effort: Option<&'a str>,
    pub(crate) backend_reasoning_effort: Option<&'a str>,
    pub(crate) selection_explanation: &'a str,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum WorkerModelInput<'a> {
    Select {
        explicit: Option<&'a str>,
        session: Option<&'a str>,
    },
    /// The launch decision, including a CLI-managed default, is already frozen.
    Resolved(Option<&'a str>),
}

pub(crate) const CLI_DEFAULT_MODEL_LABEL: &str = "CLI default";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExecutionIdentity {
    pub(crate) backend: BackendId,
    pub(crate) model: String,
    pub(crate) worker_model_override: Option<String>,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) selection_explanation: String,
}

pub(crate) struct ProxyLaunch<'a> {
    pub(crate) cwd: &'a Path,
    pub(crate) writable_roots: &'a [PathBuf],
    pub(crate) images: &'a [PathBuf],
    pub(crate) session_id: Option<&'a str>,
    pub(crate) identity: &'a ExecutionIdentity,
}

impl ProxyLaunch<'_> {
    pub(super) fn push_prompt_args(&self, command: &mut Command) {
        for image in self.images {
            command.arg("--image").arg(image);
        }
        // Fresh exec accepts multiple values after --image. End the option
        // list before the stdin prompt placeholder so it stays positional.
        if !self.images.is_empty() {
            command.arg("--");
        }
        command.arg("-");
    }
}

pub(super) fn external_identity(
    descriptor: &Descriptor,
    context: &ModelContext<'_>,
    worker_model_override: Option<String>,
    normalize_effort: fn(&str) -> Option<&str>,
) -> ExecutionIdentity {
    let model = worker_model_override
        .as_deref()
        .unwrap_or(CLI_DEFAULT_MODEL_LABEL)
        .to_owned();
    let agent_reason = context
        .selection_explanation
        .split_once('\n')
        .map_or(context.selection_explanation, |(agent, _)| agent);
    let model_reason = descriptor
        .text
        .model_reason
        .unwrap_or("model_reason=backend model '{model}'")
        .replace("{model}", &model);
    ExecutionIdentity {
        backend: descriptor.id,
        model,
        worker_model_override,
        reasoning_effort: context
            .backend_reasoning_effort
            .and_then(normalize_effort)
            .map(str::to_owned),
        selection_explanation: format!("{agent_reason}\n{model_reason}"),
    }
}

pub(crate) struct ContinueContext<'a> {
    pub(crate) continue_from: Option<&'a str>,
    pub(crate) parent_history: &'a std::path::Path,
    pub(crate) prompt: &'a str,
}

#[derive(Debug, Clone)]
pub(crate) struct Continuation {
    pub(crate) session_id: Option<String>,
    pub(crate) prompt: String,
    pub(crate) deferred_notes: DeferredNotes,
}

impl Continuation {
    pub(crate) fn fresh(prompt: &str) -> Self {
        Self {
            session_id: None,
            prompt: prompt.to_string(),
            deferred_notes: DeferredNotes::default(),
        }
    }

    pub(crate) fn into_parts(self) -> (Option<String>, String, Vec<PathBuf>) {
        (self.session_id, self.prompt, self.deferred_notes.files)
    }
}

pub(crate) type BackendFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// The callback owns App, MCP, skills, history, and the driver's scoped turn
/// inputs. Keeping their setup in the driver preserves both kernel execution
/// paths while allowing either one to route through the same backend contract.
pub(crate) type KernelRun =
    Box<dyn FnOnce(Events, Arc<AtomicBool>) -> BackendFuture<'static, Outcome> + Send>;

pub(crate) enum RunContext {
    Kernel(KernelRun),
    External(ExternalSubagentSpec),
}

impl RunContext {
    pub(crate) fn kernel(
        run: impl FnOnce(Events, Arc<AtomicBool>) -> BackendFuture<'static, Outcome> + Send + 'static,
    ) -> Self {
        Self::Kernel(Box::new(run))
    }
}

/// Explicit handles also work on blocking workers, which lack task-local slots.
#[derive(Clone, Default)]
pub(crate) struct Events {
    pub(crate) phase_slot: Option<SubagentPhaseSlot>,
    pub(crate) session_slot: Option<SessionSlot>,
    /// Billing owner captured by the driver for external runs.
    pub(crate) usage_account: Option<LlmUsageAccount>,
}

/// Interprets streamed usage events for one backend invocation.
pub(crate) trait BackendUsageAccounting: Send {
    fn record_event(&mut self, event: &str);
}

/// Queues normalized usage against the billing owner captured for the task.
#[derive(Clone)]
pub(crate) struct UsageSettlement {
    account: LlmUsageAccount,
    requested_model: String,
    source: &'static str,
    runtime: Handle,
    _reader: Arc<SettlementCompletion>,
}

impl UsageSettlement {
    pub(crate) fn new(
        account: LlmUsageAccount,
        requested_model: String,
        source: &'static str,
    ) -> Option<Self> {
        // Register before dispatching the runner. The last observer keeps
        // this registration alive even after the runner has stopped draining.
        let reader = PENDING_SETTLEMENTS.register_reader()?;
        Some(Self {
            account,
            requested_model,
            source,
            runtime: Handle::current(),
            _reader: Arc::new(reader),
        })
    }

    pub(crate) fn report(
        &self,
        model: Option<&str>,
        tokens: LlmReportedTokens,
        receipt: Option<LlmUsageReceipt>,
    ) {
        let model = model.unwrap_or(&self.requested_model).to_owned();
        let account = self.account.clone();
        let receipt_bearing = receipt.is_some()
            && crate::ai::tools::storage::token_usage_store::is_enabled();
        let attribution = LlmUsageAttribution { source: Some(self.source), receipt };
        PENDING_SETTLEMENTS.dispatch_with_receipt(&self.runtime, receipt_bearing, move || {
            account.record_reported_tokens(&model, tokens, attribution)
        });
    }
}

static PENDING_SETTLEMENTS: PendingSettlements = PendingSettlements::new();

pub(crate) const USAGE_SETTLEMENT_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) fn flush_pending_usage_settlements(
    deadline: Instant,
    wait_for_readers: bool,
) -> Result<(), String> {
    if wait_for_readers {
        // Close admission before any blocking work so no new reader can add a
        // receipt after the timeout snapshot below.
        PENDING_SETTLEMENTS.close_readers();
    }
    run_usage_flush_with_deadline(
        deadline,
        move || {
            PENDING_SETTLEMENTS.flush(
                deadline,
                wait_for_readers,
                crate::ai::request::retry_pending_usage_once,
            )
        },
        || PENDING_SETTLEMENTS.strict_pending(wait_for_readers),
    )
}

/// Run persistence off-thread, but classify every timeout/error without taking
/// the drain or store locks. Ordinary telemetry may be abandoned at shutdown;
/// receipt-bearing work must remain fail-closed.
fn run_usage_flush_with_deadline(
    deadline: Instant,
    flush: impl FnOnce() -> Result<(), String> + Send + 'static,
    strict_pending: impl Fn() -> bool,
) -> Result<(), String> {
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    if let Err(error) = std::thread::Builder::new()
        .name("usage-persistence-retry".to_string())
        .spawn(move || {
            let _ = send.send(flush());
        })
    {
        return finish_usage_flush(Err(error.to_string()), strict_pending);
    }
    // Bound the caller even if SQLite or its underlying filesystem stalls.
    let result = match receive.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(result) => result,
        Err(error) => Err(format!("could not finish retrying usage persistence: {error}")),
    };
    finish_usage_flush(result, strict_pending)
}

fn finish_usage_flush(
    result: Result<(), String>,
    strict_pending: impl Fn() -> bool,
) -> Result<(), String> {
    let strict = strict_pending();
    match result {
        Ok(()) if !strict => Ok(()),
        Ok(()) => Err("receipted usage remains unsettled after settlement flush".into()),
        Err(error) if strict => Err(error),
        Err(error) => {
            eprintln!("[TokenUsage] ordinary usage settlement skipped: {error}");
            Ok(())
        }
    }
}

struct PendingSettlements {
    counts: Mutex<SettlementCounts>,
    drained: Condvar,
}

struct SettlementCounts {
    jobs: usize,
    receipt_jobs: usize,
    readers: usize,
    closed: bool,
    receipt_failed: bool,
}

impl PendingSettlements {
    const fn new() -> Self {
        Self {
            counts: Mutex::new(SettlementCounts {
                jobs: 0,
                receipt_jobs: 0,
                readers: 0,
                closed: false,
                receipt_failed: false,
            }),
            drained: Condvar::new(),
        }
    }

    fn close_readers(&self) {
        self.counts.lock().unwrap().closed = true;
    }

    /// This snapshot never touches the drain/store locks. A live reader is
    /// receipt-capable until it closes, so one-shot shutdown stays conservative.
    fn strict_pending(&self, wait_for_readers: bool) -> bool {
        let counts = self.counts.lock().unwrap();
        counts.receipt_failed
            || counts.receipt_jobs != 0
            || (wait_for_readers && counts.readers != 0)
            || crate::ai::request::receipt_settlement_pending()
    }

    fn register_reader(&'static self) -> Option<SettlementCompletion> {
        let mut counts = self.counts.lock().unwrap();
        if counts.closed {
            return None;
        }
        counts.readers += 1;
        Some(SettlementCompletion {
            pending: self,
            reader: true,
            receipt_job: false,
            completed: false,
        })
    }

    fn dispatch(&'static self, runtime: &Handle, settle: impl FnOnce() + Send + 'static) {
        self.dispatch_with_receipt(runtime, false, settle);
    }

    fn dispatch_with_receipt(
        &'static self,
        runtime: &Handle,
        receipt_bearing: bool,
        settle: impl FnOnce() + Send + 'static,
    ) {
        let mut counts = self.counts.lock().unwrap();
        counts.jobs += 1;
        if receipt_bearing {
            counts.receipt_jobs += 1;
        }
        drop(counts);
        let completion = SettlementCompletion {
            pending: self,
            reader: false,
            receipt_job: receipt_bearing,
            completed: false,
        };
        // Keep the reader independent of SQLite and cover jobs canceled before they start.
        drop(runtime.spawn_blocking(move || {
            let mut completion = completion;
            settle();
            completion.completed = true;
        }));
    }

    fn flush(
        &self,
        deadline: Instant,
        wait_for_readers: bool,
        mut persist: impl FnMut(Instant) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut counts = self.counts.lock().unwrap();
        if wait_for_readers {
            // One-shot exit closes admission but lets already admitted
            // readers report buffered output within the shared deadline.
            counts.closed = true;
        }
        let has_pending = |counts: &SettlementCounts| {
            counts.jobs != 0 || (wait_for_readers && counts.readers != 0)
        };
        loop {
            let pending_before_persist = has_pending(&counts);
            drop(counts);
            // Retry immediately, including while a reader is draining.
            // Once producers are idle, a final pass covers their last reports.
            let persisted = persist(deadline);
            counts = self.counts.lock().unwrap();
            if !pending_before_persist && !has_pending(&counts) && persisted.is_ok() {
                return Ok(());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return persisted.and(Err(
                    "timed out waiting for usage readers or settlements".into()
                ));
            }
            if pending_before_persist && !has_pending(&counts) {
                continue;
            }
            (counts, _) = self
                .drained
                .wait_timeout(counts, remaining.min(Duration::from_millis(25)))
                .unwrap();
        }
    }
}

struct SettlementCompletion {
    pending: &'static PendingSettlements,
    reader: bool,
    receipt_job: bool,
    completed: bool,
}

impl Drop for SettlementCompletion {
    fn drop(&mut self) {
        let mut counts = self.pending.counts.lock().unwrap();
        if self.reader {
            counts.readers -= 1;
        } else {
            counts.jobs -= 1;
            if self.receipt_job {
                counts.receipt_jobs -= 1;
                if !self.completed {
                    // A canceled receipt job has no durable outcome to retry;
                    // keep shutdown fail-closed instead of losing that fact.
                    counts.receipt_failed = true;
                }
            }
        }
        if counts.jobs == 0 {
            self.pending.drained.notify_all();
        }
    }
}

/// Execution failure and evidence are independent. A failed run can still have
/// reusable payload, progress checkpoints, and a captured backend session.
#[derive(Debug, Clone, Default)]
pub(crate) struct Outcome {
    pub(crate) execution_error: Option<String>,
    pub(crate) parent_payload: String,
    pub(crate) validation_body: String,
    pub(crate) progress: String,
    pub(crate) backend_session: Option<String>,
}

impl Outcome {
    pub(crate) fn failed(error: String, events: &Events, default_progress: &str) -> Self {
        let progress_snapshot = events
            .phase_slot
            .as_ref()
            .and_then(runtime_ctx::subagent_progress_state_snapshot);
        Self {
            execution_error: Some(error),
            parent_payload: events
                .phase_slot
                .as_ref()
                .and_then(runtime_ctx::subagent_partial_evidence_payload)
                .unwrap_or_default(),
            progress: progress_snapshot
                .as_ref()
                .map(SubagentProgressSnapshot::display_status_line)
                .unwrap_or_else(|| default_progress.to_string()),
            backend_session: events
                .session_slot
                .as_ref()
                .and_then(super::backend_session::captured_session),
            ..Self::default()
        }
    }
}

/// Object-safe contract shared by kernel and external backend implementations.
pub(crate) trait Backend: Send + Sync {
    fn descriptor(&self) -> &'static Descriptor;
    /// CLI adapters use the external spec; the kernel opts into the driver's
    /// scoped callback without coupling execution to model or resume support.
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::External
    }
    fn preflight(&self, context: &Admission<'_>) -> Result<(), String>;
    fn attribution(&self, context: &ModelContext<'_>) -> ExecutionIdentity;
    fn continuation(&self, context: &ContinueContext<'_>) -> Result<Continuation, String>;
    fn model_names(&self) -> Vec<String>;
    fn app_server_profile(&self) -> Option<super::app_server::AppServerProfile> {
        None
    }
    fn proxy_command(&self, _launch: &ProxyLaunch<'_>) -> io::Result<Command> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "{} does not support proxy mode",
                self.descriptor().id.as_str()
            ),
        ))
    }
    fn proxy_usage_source(&self) -> &'static str {
        self.descriptor().id.as_str()
    }
    fn normalize_proxy_thread_id(&self, id: &str) -> Option<String> {
        crate::ai::history::SessionStore::normalize_thread_id(id)
    }
    /// Creates the usage observer for a new or resumed invocation, when supported.
    fn usage_accounting(
        &self,
        _settlement: UsageSettlement,
        _resume_session: Option<&str>,
    ) -> Option<Box<dyn BackendUsageAccounting>> {
        None
    }
    fn run<'a>(
        &'a self,
        context: RunContext,
        events: Events,
        cancel: Arc<AtomicBool>,
    ) -> BackendFuture<'a, Outcome>;
}

/// Source compatibility only; execution and parsing use the registered ID.
pub(crate) type SubagentBackend = BackendId;

pub(crate) fn backend_launch_tag(backend: BackendId, show: bool) -> String {
    if show {
        format!(" [backend={}]", backend.as_str())
    } else {
        String::new()
    }
}

/// Resolve the existing optional task-record backend field.
pub(crate) fn task_backend(backend: Option<BackendId>) -> Arc<dyn Backend> {
    backend.unwrap_or_default().resolve()
}

/// Parse and trim the optional per-call `backend_model` string.
/// Missing, empty, and null values mean no override; non-string values are rejected.
pub(crate) fn parse_backend_model(value: Option<&Value>) -> Result<Option<String>, String> {
    parse_optional_string_field(value, "backend_model")
}

/// Parse the optional per-call `backend_continue_from` task field: a previous
/// task's `task_id` whose backend session should be resumed, or a raw backend
/// session id. Resolution against recorded sessions happens at dispatch time.
pub(crate) fn parse_backend_continue_from(value: Option<&Value>) -> Result<Option<String>, String> {
    parse_optional_string_field(value, "backend_continue_from")
}

/// Explicit sandbox restrictions a caller can set for a fresh TraeCLI task.
/// The runtime selects the default for the current mode when this is omitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackendSandbox {
    ReadOnly,
    WorkspaceWrite,
}

impl BackendSandbox {
    pub(crate) const ALL: [Self; 2] = [Self::ReadOnly, Self::WorkspaceWrite];

    /// Exact match: the value is passed to the backend CLI verbatim.
    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "read-only" => Some(Self::ReadOnly),
            "workspace-write" => Some(Self::WorkspaceWrite),
            _ => None,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::WorkspaceWrite => "workspace-write",
        }
    }
}

/// External CLI sandbox setting that uses the host user's filesystem access.
pub(crate) const HOST_SANDBOX: &str = "danger-full-access";
pub(crate) const TRAECLI_HOST_SANDBOX: &str = HOST_SANDBOX;

/// Parse the optional per-call `backend_sandbox` field: missing, null, and
/// blank use the runtime default. An explicit value must narrow the sandbox.
pub(crate) fn parse_backend_sandbox(
    value: Option<&Value>,
) -> Result<Option<BackendSandbox>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = value.as_str().ok_or("'backend_sandbox' must be a string")?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed == TRAECLI_HOST_SANDBOX {
        return Err(format!(
            "'{TRAECLI_HOST_SANDBOX}' is selected by agent-team mode. For 'backend_sandbox', \
             choose 'read-only' or 'workspace-write', or omit the field for the mode default."
        ));
    }
    BackendSandbox::parse(trimmed).map(Some).ok_or_else(|| {
        let expected = BackendSandbox::ALL
            .iter()
            .map(|sandbox| format!("'{}'", sandbox.as_str()))
            .collect::<Vec<_>>()
            .join(" or ");
        format!("unknown backend_sandbox '{trimmed}' (expected {expected})")
    })
}

/// Shared shape for optional neutral string fields: missing, null, and blank
/// all mean "unset".
fn parse_optional_string_field(
    value: Option<&Value>,
    field: &str,
) -> Result<Option<String>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = value
        .as_str()
        .ok_or_else(|| format!("'{field}' must be a string"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

/// Input spec for one external subagent run.
#[derive(Debug, Clone)]
pub(crate) struct ExternalSubagentSpec {
    pub(crate) prompt: String,
    pub(crate) cwd: PathBuf,
    /// Whether the caller shares its workspace (`inherit` contains `cwd`).
    /// External backends use this for their default sandbox outside agent-team mode.
    pub(crate) workspace_allowed: bool,
    pub(crate) agent_team_mode: bool,
    /// The parent session owns the sandbox records for task continuations.
    pub(crate) parent_history: Option<PathBuf>,
    /// Explicit sandbox restriction for a fresh session. A resume uses its
    /// recorded sandbox.
    pub(crate) backend_sandbox: Option<BackendSandbox>,
    /// Optional backend model override. Never fed from the parent model name:
    /// registries use different naming. `None` selects the backend default.
    pub(crate) model: Option<String>,
    /// Rendered instructions for the parent turn's active skills (already
    /// gated by `inherit.skills` and scoped to the active set at dispatch).
    /// Backends present it as instructions.
    pub(crate) skills: Option<String>,
    /// Merged system and body instructions from the selected agent manifest.
    /// Empty instructions are omitted; backends inject them only on fresh runs.
    pub(crate) agent_prompt: Option<String>,
    /// Resume target for session continuity: a backend session id resolved at
    /// dispatch time from `backend_continue_from`, whose deferred side-notes
    /// have already been prepended to `prompt`. `None` starts a fresh run.
    pub(crate) resume_session: Option<String>,
    /// Deferred side-note queue files whose contents are already in `prompt`.
    /// Keep them queued until the backend process spawns successfully.
    pub(crate) side_note_files: Vec<PathBuf>,
    /// Parent's resolved reasoning-effort tier, in the provider-neutral wire
    /// vocabulary (`low`, `medium`, `high`, `xhigh`, `max`). Backends map it to
    /// their own control; `None` keeps the backend default.
    pub(crate) reasoning_effort: Option<String>,
    /// Original image files attached to the parent turn. External runners
    /// forward them to their image-input flag on the first request and keep
    /// the absolute paths available for later re-reads.
    pub(crate) image_files: Vec<String>,
    /// Base session-store history file of the spawning `a` runtime (the file
    /// `SessionStore::new` takes, not a per-session database). External
    /// backends use it to expose `a`'s read-only session tools through an MCP
    /// server bound to the same store.
    pub(crate) session_history_file: Option<PathBuf>,
    /// Live phase slot owned by the spawning task. External runners execute on
    /// blocking threads, so they publish progress through this explicit handle
    /// instead of the task-local phase slot.
    pub(crate) phase_slot: Option<crate::ai::driver::runtime_ctx::SubagentPhaseSlot>,
}

/// Upper bound on the rendered skill overlay for one external run. External
/// backends have hard input limits (TraeCLI rejects turns above roughly one
/// million characters), and the task prompt plus the backend's own baseline
/// must fit alongside the overlay. Fail closed with an actionable message
/// instead of silently dropping skill instructions.
pub(crate) const MAX_EXTERNAL_SKILL_CONTEXT_CHARS: usize = 262_144;

pub(super) fn validate_external_skill_context(spec: &ExternalSubagentSpec) -> Result<(), String> {
    // Resume sends only the follow-up; the session already holds the overlay.
    if spec.resume_session.is_some() {
        return Ok(());
    }
    let Some(skills) = spec.skills.as_deref() else {
        return Ok(());
    };
    let chars = skills.chars().count();
    if chars > MAX_EXTERNAL_SKILL_CONTEXT_CHARS {
        return Err(format!(
            "external subagent skill context is {chars} characters, exceeding the \
             {MAX_EXTERNAL_SKILL_CONTEXT_CHARS}-character limit; deactivate some skills \
             or use the kernel backend"
        ));
    }
    Ok(())
}

/// Follow-up hint appended to rendered results of external-backend runs that
/// report a resumable session. Appended post-validation so schema contracts
/// on the raw output are unaffected.
pub(crate) fn backend_session_footer(session: &str) -> String {
    format!("Backend session: {session} (resume it via `backend_continue_from`)")
}

pub(crate) fn backend_session_footer_for(backend: &dyn Backend, session: &str) -> String {
    backend
        .descriptor()
        .text
        .session_footer
        .map(|template| template.replace("{session}", session))
        .unwrap_or_else(|| backend_session_footer(session))
}

#[cfg(all(test, unix))]
pub(crate) mod external_backend_test_support {
    use std::ffi::OsString;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::Arc;

    use crate::ai::{agents::AgentManifest, types::App};

    pub(crate) fn terminal_test_script(body: &str) -> PathBuf {
        let script = std::env::temp_dir().join(format!(
            "traecli-terminal-{}.sh",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::write(&script, format!("#!/bin/sh\n{body}\n")).unwrap();
        let mut permissions = std::fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&script, permissions).unwrap();
        script
    }

    /// Keep fake backend environment changes out of concurrent tests.
    pub(crate) fn isolate_dispatch_test(test_name: &str) -> bool {
        const CHILD_ENV: &str = "RUST_TOOLS_AGENT_PROMPT_TEST_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            return false;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture"])
            .env(CHILD_ENV, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "isolated dispatch test failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
            "the isolated dispatch test must execute its assertions"
        );
        true
    }

    /// Install under ENV_LOCK inside an isolated dispatch test.
    pub(crate) struct PromptCaptureBackend {
        pub(crate) root: PathBuf,
        script: PathBuf,
        previous_binary: Option<OsString>,
    }

    impl PromptCaptureBackend {
        pub(crate) fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "traecli-agent-prompt-{}",
                uuid::Uuid::new_v4().simple()
            ));
            std::fs::create_dir_all(&root).unwrap();
            let script = terminal_test_script(
                r#"/bin/cat > "$0.prompt"
/bin/echo '{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}'"#,
            );
            let previous_binary = std::env::var_os("TRAECLI_BIN");
            unsafe { std::env::set_var("TRAECLI_BIN", &script) };
            Self {
                root,
                script,
                previous_binary,
            }
        }

        pub(in crate::ai) fn app(&self) -> App {
            let mut app = crate::ai::middleware::test_util::test_app();
            app.session_id = format!("agent-prompt-{}", uuid::Uuid::new_v4().simple());
            app.config.base_history_file = self.root.join("history.sqlite");
            app.config.history_file = self.root.join("history.sqlite");
            app.session_history_file = self.root.join("lead.sqlite");
            app.current_agent = "build".to_string();
            app
        }

        pub(crate) fn captured_prompt(&self) -> String {
            std::fs::read_to_string(format!("{}.prompt", self.script.display())).unwrap()
        }

        pub(crate) fn set_launchable(&self, launchable: bool) {
            let mode = if launchable { 0o755 } else { 0o644 };
            std::fs::set_permissions(&self.script, std::fs::Permissions::from_mode(mode)).unwrap();
        }
    }

    impl Drop for PromptCaptureBackend {
        fn drop(&mut self) {
            unsafe {
                match &self.previous_binary {
                    Some(value) => std::env::set_var("TRAECLI_BIN", value),
                    None => std::env::remove_var("TRAECLI_BIN"),
                }
            }
            let _ = std::fs::remove_file(&self.script);
            let _ = std::fs::remove_file(format!("{}.prompt", self.script.display()));
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    pub(in crate::ai) fn selected_agent_manifests() -> Arc<Vec<AgentManifest>> {
        Arc::new(
            ["build", "prompt-worker"]
                .into_iter()
                .map(|name| {
                    serde_json::from_value(serde_json::json!({
                        "name": name,
                        "description": format!("Selected {name} prompt fixture"),
                        "mode": "all",
                        "tool_groups": ["core"],
                        "system_prompt": format!(" \n{name} system instructions.\t "),
                        "prompt": format!("  {name} body instructions.\n  Preserve this indentation.\n "),
                    }))
                    .unwrap()
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outer_usage_flush_timeout_ignores_stalled_ordinary_settlement() {
        let (release, blocked) = std::sync::mpsc::channel();
        let (finished, finished_rx) = std::sync::mpsc::channel();
        let started = Instant::now();
        let result = run_usage_flush_with_deadline(
            started + Duration::from_millis(75),
            move || {
                blocked.recv().unwrap();
                finished.send(()).unwrap();
                Err("ordinary SQLite write stalled".into())
            },
            || false,
        );
        assert!(result.is_ok(), "{result:?}");
        assert!(started.elapsed() < Duration::from_secs(1));
        release.send(()).unwrap();
        finished_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        assert!(finish_usage_flush(Err("ordinary write failed".into()), || false).is_ok());
    }

    #[test]
    fn outer_usage_flush_timeout_keeps_receipt_settlement_strict() {
        let (release, blocked) = std::sync::mpsc::channel();
        let (finished, finished_rx) = std::sync::mpsc::channel();
        let result = run_usage_flush_with_deadline(
            Instant::now() + Duration::from_millis(75),
            move || {
                blocked.recv().unwrap();
                finished.send(()).unwrap();
                Ok(())
            },
            || true,
        );
        let error = result.unwrap_err();
        assert!(error.contains("could not finish retrying usage persistence"), "{error}");
        release.send(()).unwrap();
        finished_rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap();
        assert!(finish_usage_flush(Err("receipt write failed".into()), || true).is_err());
    }

    #[tokio::test]
    async fn exec_usage_can_forward_output_while_settlement_waits() {
        static PENDING: PendingSettlements = PendingSettlements::new();
        let runtime = Handle::current();
        let (release, blocked) = std::sync::mpsc::channel();
        let (output, received) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            PENDING.dispatch(&runtime, move || {
                let _ = blocked.recv();
            });
            output
                .send(r#"{"type":"error","message":"authentication failed"}"#)
                .unwrap();
        });
        let line = received.recv_timeout(std::time::Duration::from_secs(2));
        let _ = release.send(());
        reader.join().unwrap();
        assert!(line.unwrap().contains("authentication failed"));
    }

    #[tokio::test]
    async fn exec_usage_flush_waits_for_all_reported_jobs() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static PENDING: PendingSettlements = PendingSettlements::new();
        let runtime = Handle::current();
        let committed = Arc::new(AtomicUsize::new(0));
        let releases: Vec<_> = (0..2)
            .map(|_| {
                let (release, blocked) = std::sync::mpsc::channel();
                let committed = Arc::clone(&committed);
                PENDING.dispatch(&runtime, move || {
                    blocked.recv().unwrap();
                    committed.fetch_add(1, Ordering::Relaxed);
                });
                release
            })
            .collect();

        assert!(PENDING.flush(Instant::now(), false, |_| Ok(())).is_err());
        for release in releases {
            release.send(()).unwrap();
        }
        PENDING
            .flush(Instant::now() + Duration::from_secs(2), false, |_| Ok(()))
            .unwrap();
        assert_eq!(committed.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn exec_usage_shutdown_drains_reports_that_arrive_after_the_display() {
        use std::sync::atomic::{AtomicBool, Ordering};

        static PENDING: PendingSettlements = PendingSettlements::new();
        let reader = PENDING.register_reader().unwrap();
        PENDING.flush(Instant::now(), false, |_| Ok(())).unwrap();
        assert!(PENDING.flush(Instant::now(), true, |_| Ok(())).is_err());
        assert!(PENDING.register_reader().is_none());

        let committed = Arc::new(AtomicBool::new(false));
        let worker_committed = committed.clone();
        let runtime = Handle::current();
        let (release, blocked) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            PENDING.dispatch(&runtime, move || {
                blocked.recv().unwrap();
                worker_committed.store(true, Ordering::Relaxed);
            });
            drop(reader);
        })
        .join()
        .unwrap();
        assert!(PENDING.flush(Instant::now(), true, |_| Ok(())).is_err());
        release.send(()).unwrap();
        PENDING
            .flush(Instant::now() + Duration::from_secs(2), true, |_| Ok(()))
            .unwrap();
        assert!(committed.load(Ordering::Relaxed));
    }

    #[test]
    fn exec_usage_retries_persistence_while_a_reader_is_still_open() {
        static PENDING: PendingSettlements = PendingSettlements::new();
        let mut reader = PENDING.register_reader();
        let mut attempts = 0;
        PENDING
            .flush(Instant::now() + Duration::from_secs(2), true, |_| {
                attempts += 1;
                if attempts == 1 {
                    assert!(reader.is_some());
                    return Err("database locked".into());
                }
                if attempts == 2 {
                    assert!(reader.take().is_some());
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(attempts, 3);
    }

    #[test]
    fn backend_parse_defaults_to_kernel() {
        assert_eq!(
            SubagentBackend::parse(None).unwrap(),
            SubagentBackend::Kernel
        );
        assert_eq!(
            SubagentBackend::parse(Some(&Value::Null)).unwrap(),
            SubagentBackend::Kernel
        );
        assert_eq!(
            SubagentBackend::parse(Some(&Value::from(""))).unwrap(),
            SubagentBackend::Kernel
        );
        assert_eq!(
            SubagentBackend::parse(Some(&Value::from("traecli"))).unwrap(),
            SubagentBackend::TraeCli
        );
    }

    #[test]
    fn backend_parse_rejects_unknown() {
        assert!(SubagentBackend::parse(Some(&Value::from("remote"))).is_err());
    }

    #[test]
    fn backend_from_stored_falls_back_to_kernel() {
        assert_eq!(SubagentBackend::from_stored(None), SubagentBackend::Kernel);
        assert_eq!(
            SubagentBackend::from_stored(Some("traecli")),
            SubagentBackend::TraeCli
        );
        assert_eq!(
            SubagentBackend::from_stored(Some("future-backend")),
            SubagentBackend::Kernel
        );
    }

    #[test]
    fn model_parse_trims_and_defaults_to_none() {
        assert_eq!(parse_backend_model(None).unwrap(), None);
        assert_eq!(parse_backend_model(Some(&Value::Null)).unwrap(), None);
        assert_eq!(parse_backend_model(Some(&Value::from(""))).unwrap(), None);
        assert_eq!(
            parse_backend_model(Some(&Value::from("  Seed-Code  "))).unwrap(),
            Some("Seed-Code".to_string())
        );
        assert!(parse_backend_model(Some(&Value::from(7))).is_err());
    }

    #[test]
    fn backend_sandbox_parse_accepts_exact_values_and_rejects_others() {
        for (value, expected) in [
            (Value::from("read-only"), BackendSandbox::ReadOnly),
            (
                Value::from("workspace-write"),
                BackendSandbox::WorkspaceWrite,
            ),
            (
                Value::from(" workspace-write "),
                BackendSandbox::WorkspaceWrite,
            ),
        ] {
            assert_eq!(parse_backend_sandbox(Some(&value)).unwrap(), Some(expected));
            assert_eq!(expected.as_str(), value.as_str().unwrap().trim());
        }
        assert_eq!(parse_backend_sandbox(None).unwrap(), None);
        for value in [Value::Null, Value::from(""), Value::from("   ")] {
            assert_eq!(parse_backend_sandbox(Some(&value)).unwrap(), None);
        }
        for value in [
            Value::from("yolo"),
            Value::from("READ-ONLY"),
            Value::from("workspace"),
            Value::from(1),
            Value::from(["read-only"]),
        ] {
            assert!(parse_backend_sandbox(Some(&value)).is_err(), "{value}");
        }
        let error = parse_backend_sandbox(Some(&Value::from("yolo"))).unwrap_err();
        assert_eq!(
            error,
            "unknown backend_sandbox 'yolo' (expected 'read-only' or 'workspace-write')"
        );
        assert_eq!(
            parse_backend_sandbox(Some(&Value::from(1))).unwrap_err(),
            "'backend_sandbox' must be a string"
        );
    }

    #[test]
    fn backend_sandbox_parse_reserves_host_access_for_the_mode_default() {
        let expected = "'danger-full-access' is selected by agent-team mode. For 'backend_sandbox', \
                        choose 'read-only' or 'workspace-write', or omit the field for the mode default.";
        for value in [
            Value::from("danger-full-access"),
            Value::from(" danger-full-access "),
        ] {
            assert_eq!(parse_backend_sandbox(Some(&value)).unwrap_err(), expected);
        }
        let error = parse_backend_sandbox(Some(&Value::from("Danger-Full-Access"))).unwrap_err();
        assert!(
            error.starts_with("unknown backend_sandbox 'Danger-Full-Access'"),
            "{error}"
        );
        assert_eq!(BackendSandbox::parse("danger-full-access"), None);
        for sandbox in BackendSandbox::ALL {
            assert_ne!(sandbox.as_str(), "danger-full-access");
        }
    }

    #[test]
    fn external_skill_context_budget_fails_closed_on_fresh_runs() {
        let oversized = "x".repeat(MAX_EXTERNAL_SKILL_CONTEXT_CHARS + 1);
        let mut spec = ExternalSubagentSpec {
            prompt: "do work".to_string(),
            cwd: std::env::temp_dir(),
            workspace_allowed: false,
            agent_team_mode: false,
            parent_history: None,
            backend_sandbox: None,
            model: None,
            skills: Some(oversized),
            agent_prompt: None,
            resume_session: None,
            side_note_files: Vec::new(),
            reasoning_effort: None,
            image_files: Vec::new(),
            session_history_file: None,
            phase_slot: None,
        };
        let err = validate_external_skill_context(&spec).unwrap_err();
        assert!(err.contains("262144"), "{err}");
        // Resume sends only the follow-up; the session already holds the overlay.
        spec.resume_session = Some("session-id".to_string());
        assert!(validate_external_skill_context(&spec).is_ok());
    }

    #[test]
    fn external_skill_context_budget_allows_normal_context() {
        let mut spec = ExternalSubagentSpec {
            prompt: "do work".to_string(),
            cwd: std::env::temp_dir(),
            workspace_allowed: false,
            agent_team_mode: false,
            parent_history: None,
            backend_sandbox: None,
            model: None,
            skills: Some("x".repeat(1024)),
            agent_prompt: None,
            resume_session: None,
            side_note_files: Vec::new(),
            reasoning_effort: None,
            image_files: Vec::new(),
            session_history_file: None,
            phase_slot: None,
        };
        assert!(validate_external_skill_context(&spec).is_ok());
        spec.skills = None;
        assert!(validate_external_skill_context(&spec).is_ok());
    }
}
