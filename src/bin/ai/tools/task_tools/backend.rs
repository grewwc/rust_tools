//! Shared subagent backend contract. Backends register their capabilities and
//! execution adapters in `backends`; legacy names remain compatibility aliases.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde_json::Value;

use crate::ai::driver::runtime_ctx::{self, SubagentPhaseSlot, SubagentProgressSnapshot};

use super::backend_session::{DeferredNotes, SessionSlot};

/// Canonical registration key. Aliases belong to descriptors, never to this key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BackendId(&'static str);

impl BackendId {
    pub(crate) const KERNEL: Self = Self::new("kernel");
    pub(crate) const TRAECLI: Self = Self::new("traecli");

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

/// Shell completion invokes this command lazily, independently of registration.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ModelDiscovery {
    pub(crate) binary: &'static str,
    pub(crate) binary_env: &'static str,
    pub(crate) arguments: &'static [&'static str],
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
    pub(crate) backend_model: Option<&'a str>,
    pub(crate) session_worker_model: Option<&'a str>,
    /// Already-resolved kernel display label and external wire effort.
    pub(crate) kernel_reasoning_effort: Option<&'a str>,
    pub(crate) backend_reasoning_effort: Option<&'a str>,
    pub(crate) selection_explanation: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExecutionIdentity {
    pub(crate) backend: BackendId,
    pub(crate) model: String,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) selection_explanation: String,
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

/// Sandbox an external backend runs a fresh task in. The wire values are the
/// TraeCLI `-s/--sandbox` spellings and reach the CLI verbatim. The set is a
/// deliberate subset of the CLI modes: [`FORBIDDEN_BACKEND_SANDBOX`] is a
/// valid CLI spelling that no subagent may be given, so it has no variant
/// here and cannot reach a backend spec.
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

/// TraeCLI sandbox mode that `task_spawn` refuses by policy: it removes the
/// sandbox instead of scoping it. Named here so the rejection and the
/// unknown-value error both identify it.
const FORBIDDEN_BACKEND_SANDBOX: &str = "danger-full-access";

/// Parse the optional per-call `backend_sandbox` field: missing, null, and
/// blank mean "unset" (the backend derives its default sandbox); any other
/// value must be one of the exact sandbox names. The forbidden mode gets its
/// own error so the caller sees a policy prohibition, not a typo.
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
    if trimmed == FORBIDDEN_BACKEND_SANDBOX {
        return Err(format!(
            "'{FORBIDDEN_BACKEND_SANDBOX}' is not permitted for subagents; use 'workspace-write' \
             (writes under the workspace) or 'read-only'"
        ));
    }
    BackendSandbox::parse(trimmed).map(Some).ok_or_else(|| {
        let expected = BackendSandbox::ALL
            .iter()
            .map(|sandbox| format!("'{}'", sandbox.as_str()))
            .collect::<Vec<_>>()
            .join(" or ");
        format!(
            "unknown backend_sandbox '{trimmed}' (expected {expected}; \
             '{FORBIDDEN_BACKEND_SANDBOX}' is not permitted for subagents)"
        )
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
    /// Whether the parent granted workspace access (`inherit` contains `cwd`).
    /// Backends map this to their own isolation control (TraeCLI: sandbox).
    pub(crate) workspace_allowed: bool,
    /// Explicit per-task sandbox pick (`backend_sandbox`). `None` lets the
    /// backend derive its isolation control from `workspace_allowed`. A fresh
    /// run uses the pick verbatim; a resume run ignores it because the session
    /// already recorded its sandbox.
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
            "unknown backend_sandbox 'yolo' (expected 'read-only' or 'workspace-write'; \
             'danger-full-access' is not permitted for subagents)"
        );
        assert_eq!(
            parse_backend_sandbox(Some(&Value::from(1))).unwrap_err(),
            "'backend_sandbox' must be a string"
        );
    }

    #[test]
    fn backend_sandbox_parse_forbids_danger_full_access_by_policy() {
        // The forbidden mode is a policy prohibition, not a typo: exact and
        // trimmed spellings get the dedicated error, and no accepted value can
        // produce it.
        let forbidden = "'danger-full-access' is not permitted for subagents; use \
                         'workspace-write' (writes under the workspace) or 'read-only'";
        for value in [
            Value::from("danger-full-access"),
            Value::from(" danger-full-access "),
        ] {
            assert_eq!(parse_backend_sandbox(Some(&value)).unwrap_err(), forbidden);
        }
        // A differently-cased spelling is unknown rather than accepted, and the
        // unknown-value error still names the prohibition.
        let error = parse_backend_sandbox(Some(&Value::from("Danger-Full-Access"))).unwrap_err();
        assert!(
            error.starts_with("unknown backend_sandbox 'Danger-Full-Access'"),
            "{error}"
        );
        assert!(
            error.contains("'danger-full-access' is not permitted for subagents"),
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
