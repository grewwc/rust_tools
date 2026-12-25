//! Codex CLI backend registration and headless execution profile.

use std::sync::{Arc, atomic::AtomicBool};

use super::super::backend::{
    Admission, Backend, BackendFuture, BackendId, BackendText, BackendUsageAccounting,
    Continuation, ContinueContext, Descriptor, Events, ExecutionIdentity, ModelContext,
    ModelDiscovery, ModelDiscoveryKind, Outcome, ProxyLaunch, RunContext, SideNoteMode,
    UsageSettlement, WorkerModelInput, external_identity, validate_external_skill_context,
};
use super::super::{app_server::AppServerProfile, backend_session, exec};

mod launch;
mod models;
mod output;

pub(super) const DESCRIPTOR: Descriptor = Descriptor {
    id: BackendId::CODEX,
    task_names: &["codex"],
    use_names: &["codex"],
    supports_model_pick: true,
    supports_worker_model: true,
    supports_resume: true,
    supports_sandbox: true,
    supports_proxy: true,
    manages_private_cwd: true,
    side_notes: SideNoteMode::DeferredContinuation,
    display_order: 2,
    use_order: 2,
    model_discovery: Some(ModelDiscovery {
        binary: "codex",
        binary_env: "CODEX_BIN",
        kind: ModelDiscoveryKind::Runtime,
        cache_key: "codex_models",
    }),
    text: BackendText {
        display_name: "codex",
        default_progress: "codex",
        worker_model_label: Some("codex worker model"),
        model_reason: Some("model_reason=backend model '{model}'"),
        preflight_error: Some(
            "codex backend requested but executable '{binary}' was not found or is not executable; install codex or set CODEX_BIN",
        ),
        continue_target_error: Some(
            "backend_continue_from references '{value}', which is neither a terminal codex task_id nor a codex session UUID; pass the task_id of a terminal backend 'codex' run",
        ),
        session_footer: Some("Backend session: {session} (resume it via `backend_continue_from`)"),
        worker_model_schema: Some(
            "For 'codex', the model precedence is backend_model, the session's Codex worker model, CODEX_MODEL, ai.codex.default_model, then the CLI default. Complete models with `/subagent codex` and Tab.",
        ),
        continuation_schema: Some(
            "For 'codex', continue by terminal task_id or Codex session UUID. Agent-team requires a launch record in the parent session. Resuming a recorded launch keeps its original working directory and sandbox.",
        ),
        sandbox_schema: Some(
            "For a new 'codex' thread, choose 'read-only' or 'workspace-write'. Omit for host access in agent-team or the workspace-write/read-only default derived from inherit.cwd. This field is incompatible with backend_continue_from.",
        ),
    },
};

static PROFILE: exec::ExecProfile = exec::ExecProfile {
    backend: BackendId::CODEX,
    binary: launch::binary,
    usage_source: "subagent:codex",
    own_process_group: true,
    prepare_launch: launch::prepare,
    build_args: launch::args,
    record_launch: launch::record,
    thread_id: output::thread_id,
    verdict: output::verdict,
};

pub(super) struct CodexBackend;

impl Backend for CodexBackend {
    fn descriptor(&self) -> &'static Descriptor {
        &DESCRIPTOR
    }

    fn preflight(&self, context: &Admission<'_>) -> Result<(), String> {
        let configured = launch::configured_binary();
        if launch::find_executable(&configured).is_none() {
            return Err(DESCRIPTOR
                .text
                .preflight_error
                .unwrap()
                .replace("{binary}", &configured));
        }
        if let Some(spec) = context.external_spec {
            validate_external_skill_context(spec)?;
        }
        Ok(())
    }

    fn attribution(&self, context: &ModelContext<'_>) -> ExecutionIdentity {
        let model = match context.worker_model {
            WorkerModelInput::Select { explicit, session } => models::model_for(explicit, session),
            WorkerModelInput::Resolved(model) => model.map(str::to_owned),
        };
        external_identity(&DESCRIPTOR, context, model, launch::normalize_effort)
    }

    fn continuation(&self, context: &ContinueContext<'_>) -> Result<Continuation, String> {
        let mut continuation = backend_session::prepare_continuation(
            DESCRIPTOR.id,
            context,
            backend_session::looks_like_session_id,
            DESCRIPTOR.text.continue_target_error.unwrap(),
        )?;
        if let Some(session) = &mut continuation.session_id {
            if !backend_session::looks_like_session_id(session) {
                return Err(DESCRIPTOR
                    .text
                    .continue_target_error
                    .unwrap()
                    .replace("{value}", context.continue_from.unwrap_or_default().trim()));
            }
            session.make_ascii_lowercase();
        }
        Ok(continuation)
    }

    fn model_names(&self) -> Vec<String> {
        models::model_names()
    }

    fn app_server_profile(&self) -> Option<AppServerProfile> {
        Some(AppServerProfile::codex(launch::binary))
    }

    fn proxy_command(&self, launch: &ProxyLaunch<'_>) -> std::io::Result<std::process::Command> {
        Ok(launch::proxy_command(launch))
    }

    fn proxy_usage_source(&self) -> &'static str {
        "proxy:codex"
    }

    fn normalize_proxy_thread_id(&self, id: &str) -> Option<String> {
        backend_session::looks_like_session_id(id).then(|| id.to_ascii_lowercase())
    }

    fn usage_accounting(
        &self,
        settlement: UsageSettlement,
        resume_session: Option<&str>,
    ) -> Option<Box<dyn BackendUsageAccounting>> {
        Some(Box::new(exec::usage::ExecUsage::new(
            DESCRIPTOR.id,
            settlement,
            resume_session,
        )))
    }

    fn run<'a>(
        &'a self,
        context: RunContext,
        events: Events,
        cancel: Arc<AtomicBool>,
    ) -> BackendFuture<'a, Outcome> {
        Box::pin(exec::run_backend(&PROFILE, context, events, cancel))
    }
}

#[cfg(all(test, unix))]
mod tests;
