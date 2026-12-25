//! Thin adapter over the existing TraeCLI argv, protocol, retries, and parser.

#[cfg(test)]
use std::sync::Mutex;
use std::sync::{Arc, atomic::AtomicBool};

use super::super::backend::{
    Admission, Backend, BackendFuture, BackendId, BackendText, BackendUsageAccounting,
    Continuation, ContinueContext, Descriptor, Events, ExecutionIdentity, ModelContext,
    ModelDiscovery, ModelDiscoveryKind, Outcome, RunContext, SideNoteMode, UsageSettlement,
    WorkerModelInput, external_identity, validate_external_skill_context,
};
use super::super::{
    app_server::AppServerProfile, backend_session, exec, traecli as runner, traecli_models,
};

pub(super) const DESCRIPTOR: Descriptor = Descriptor {
    id: BackendId::TRAECLI,
    task_names: &["traecli", "trae-cli", "coco"],
    use_names: &["traecli"],
    supports_model_pick: true,
    supports_worker_model: true,
    supports_resume: true,
    supports_sandbox: true,
    supports_proxy: true,
    manages_private_cwd: false,
    // Agent-team side notes are prepended from the task queue during
    // backend_continue_from, outside the `traecli queue` flow.
    side_notes: SideNoteMode::DeferredContinuation,
    display_order: 1,
    use_order: 0,
    model_discovery: Some(ModelDiscovery {
        binary: "traecli",
        binary_env: "TRAECLI_BIN",
        kind: ModelDiscoveryKind::Command(&["models"]),
        cache_key: "models",
    }),
    text: BackendText {
        display_name: "TraeCLI",
        default_progress: "traecli",
        worker_model_label: Some("TraeCLI worker model"),
        model_reason: Some("model_reason=backend model '{model}'"),
        preflight_error: Some(
            "traecli backend requested but binary '{binary}' was not found; install traecli or set TRAECLI_BIN",
        ),
        continue_target_error: Some(runner::CONTINUE_TARGET_ERROR),
        session_footer: Some("Backend session: {session} (resume it via `backend_continue_from`)"),
        worker_model_schema: Some(
            "For 'traecli', the model precedence is backend_model, the session's TraeCLI worker model, TRAECLI_MODEL, ai.traecli.default_model, then the built-in default 'GPT-5.6-Sol'. List models with `traecli models`.",
        ),
        continuation_schema: Some(
            "Continue a previous traecli run by terminal task_id or traecli session UUID. Agent-team requires a recorded sandbox for the thread in the parent session. Start a fresh task for older threads without a sandbox record.",
        ),
        sandbox_schema: Some(
            "Sandbox restriction for a new 'traecli' thread. 'read-only' blocks writes and network. 'workspace-write' allows workspace writes. Omit for host filesystem access in agent-team, or for the workspace-write/read-only default derived from inherit.cwd in ordinary mode. Ordinary continuations require a restricted sandbox. This field is incompatible with backend_continue_from.",
        ),
    },
};

pub(super) struct TraeCliBackend;

impl Backend for TraeCliBackend {
    fn descriptor(&self) -> &'static Descriptor {
        &DESCRIPTOR
    }

    fn preflight(&self, context: &Admission<'_>) -> Result<(), String> {
        if !runner::traecli_binary_available() {
            return Err(DESCRIPTOR
                .text
                .preflight_error
                .unwrap()
                .replace("{binary}", &runner::traecli_binary()));
        }
        if let Some(spec) = context.external_spec {
            validate_external_skill_context(spec)?;
        }
        Ok(())
    }

    fn attribution(&self, context: &ModelContext<'_>) -> ExecutionIdentity {
        let model = match context.worker_model {
            WorkerModelInput::Select { explicit, session } => {
                runner::traecli_model_for(explicit.or(session))
            }
            WorkerModelInput::Resolved(Some(model)) => model.to_owned(),
            // Older scheduled TraeCLI goals may predate frozen worker models.
            WorkerModelInput::Resolved(None) => runner::traecli_model_for(None),
        };
        external_identity(
            &DESCRIPTOR,
            context,
            Some(model),
            runner::normalize_traecli_reasoning_effort,
        )
    }

    fn continuation(&self, context: &ContinueContext<'_>) -> Result<Continuation, String> {
        backend_session::prepare_continuation(
            DESCRIPTOR.id,
            context,
            backend_session::looks_like_session_id,
            DESCRIPTOR.text.continue_target_error.unwrap(),
        )
    }

    fn model_names(&self) -> Vec<String> {
        traecli_models::traecli_model_names()
    }

    fn app_server_profile(&self) -> Option<AppServerProfile> {
        Some(AppServerProfile::traecli(runner::traecli_binary))
    }

    fn proxy_command(
        &self,
        launch: &super::super::backend::ProxyLaunch<'_>,
    ) -> std::io::Result<std::process::Command> {
        Ok(runner::proxy_command(launch))
    }

    fn proxy_usage_source(&self) -> &'static str {
        "proxy:traecli"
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
        Box::pin(exec::run_backend(&runner::PROFILE, context, events, cancel))
    }
}

#[cfg(test)]
fn execution_outcome(
    result: Result<runner::TraeCliOutcome, String>,
    evidence: Option<runner::TraeCliOutcome>,
    events: &Events,
) -> Outcome {
    exec::execution_outcome(DESCRIPTOR.id, result, evidence, events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_execution_keeps_final_body_and_streamed_session() {
        let events = Events {
            session_slot: Some(Arc::new(Mutex::new(Some("streamed-session".to_string())))),
            ..Events::default()
        };
        let evidence = runner::TraeCliOutcome {
            result: "  final evidence\n".to_string(),
            is_error: true,
            session_id: Some("unsaved-thread".to_string()),
            num_turns: Some(2),
            ..runner::TraeCliOutcome::default()
        };
        let outcome =
            execution_outcome(Err("original failure".to_string()), Some(evidence), &events);
        assert_eq!(outcome.execution_error.as_deref(), Some("original failure"));
        assert_eq!(outcome.parent_payload, "  final evidence\n");
        assert_eq!(outcome.validation_body, "  final evidence\n");
        assert_eq!(outcome.progress, "traecli turns 2");
        assert_eq!(outcome.backend_session.as_deref(), Some("streamed-session"));
    }

    #[test]
    fn traecli_sandbox_record_failure_does_not_promote_a_parsed_thread() {
        let evidence = runner::TraeCliOutcome {
            session_id: Some("unsaved-thread".to_string()),
            ..runner::TraeCliOutcome::default()
        };
        let outcome = execution_outcome(
            Err("Could not save the TraeCLI thread sandbox record".to_string()),
            Some(evidence),
            &Events::default(),
        );
        assert!(outcome.backend_session.is_none());
    }

    #[test]
    fn failed_execution_keeps_streamed_messages_without_a_parsed_outcome() {
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        crate::ai::driver::runtime_ctx::append_subagent_completed_message_to_slot(
            &slot,
            "partial finding",
        );
        let events = Events {
            phase_slot: Some(slot),
            ..Events::default()
        };
        let outcome = execution_outcome(Err("backend stalled".to_string()), None, &events);
        assert_eq!(outcome.execution_error.as_deref(), Some("backend stalled"));
        assert!(outcome.parent_payload.contains("partial finding"));
        assert!(
            outcome
                .parent_payload
                .contains("partial result; unverified")
        );
    }

    #[test]
    fn failed_execution_preserves_checkpoint_when_parsed_result_is_empty() {
        let slot = crate::ai::driver::runtime_ctx::new_subagent_progress_slot();
        crate::ai::driver::runtime_ctx::publish_subagent_checkpoint_to_slot(
            &slot,
            "Saved finding",
            "checkpoint-only evidence",
        );
        let events = Events {
            phase_slot: Some(slot),
            ..Events::default()
        };
        // A checkpoint-only agent_message followed by turn.completed parses to an empty result.
        let parsed = runner::TraeCliOutcome {
            num_turns: Some(1),
            ..runner::TraeCliOutcome::default()
        };
        let outcome = execution_outcome(
            Err("traecli produced an empty result".to_string()),
            Some(parsed),
            &events,
        );
        assert!(outcome.parent_payload.contains("checkpoint-only evidence"));
        assert!(outcome.parent_payload.contains("Saved checkpoint excerpt"));
        assert!(outcome.validation_body.is_empty());
    }

    #[test]
    fn multi_turn_execution_delivers_every_message_and_validates_the_last() {
        let output = r#"{"type":"thread.started","thread_id":"two-turn-session"}
{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"DISTINCTIVE_REPORT_MARKER: full verification report"}}
{"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":20}}
{"type":"item.completed","item":{"id":"item_1","type":"agent_message","text":"No new information; the report above stands unchanged."}}
{"type":"turn.completed","usage":{"input_tokens":50,"output_tokens":5}}"#;
        let final_body = runner::parse_stream_json_output(output).expect("outcome");
        let events = Events {
            session_slot: Some(Arc::new(Mutex::new(Some("two-turn-session".to_string())))),
            ..Events::default()
        };
        let outcome = execution_outcome(Ok(final_body), None, &events);
        assert_eq!(
            outcome.parent_payload,
            "[Subagent message 1/2]\nDISTINCTIVE_REPORT_MARKER: full verification report\n\n\
             [Subagent message 2/2]\nNo new information; the report above stands unchanged."
        );
        assert_eq!(
            outcome.validation_body,
            "No new information; the report above stands unchanged."
        );
        assert_eq!(outcome.progress, "traecli turns 2");
        assert_eq!(outcome.backend_session.as_deref(), Some("two-turn-session"));
        assert!(outcome.execution_error.is_none());
    }

    #[test]
    fn single_turn_execution_keeps_the_unchanged_payload() {
        let output = r#"{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"  sole answer\n"}}"#;
        let final_body = runner::parse_stream_json_output(output).expect("outcome");
        let outcome = execution_outcome(Ok(final_body), None, &Events::default());
        assert_eq!(outcome.parent_payload, "  sole answer\n");
        assert_eq!(outcome.validation_body, "  sole answer\n");
    }
}
