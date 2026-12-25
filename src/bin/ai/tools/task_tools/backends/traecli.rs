//! Thin adapter over the existing TraeCLI argv, protocol, retries, and parser.

use std::sync::{Arc, Mutex, atomic::AtomicBool};

use super::super::backend::{
    Admission, Backend, BackendFuture, BackendId, BackendText, BackendUsageAccounting,
    Continuation, ContinueContext, Descriptor, Events, ExecutionIdentity, ModelContext,
    ModelDiscovery, Outcome, RunContext, SideNoteMode, UsageSettlement,
    validate_external_skill_context,
};
use super::super::{backend_session, traecli as runner, traecli_models};

pub(super) const DESCRIPTOR: Descriptor = Descriptor {
    id: BackendId::TRAECLI,
    task_names: &["traecli", "trae-cli", "coco"],
    use_names: &["traecli"],
    supports_model_pick: true,
    supports_worker_model: true,
    supports_resume: true,
    supports_sandbox: true,
    // Agent-team side notes are prepended from the task queue during
    // backend_continue_from, outside the `traecli queue` flow.
    side_notes: SideNoteMode::DeferredContinuation,
    display_order: 1,
    use_order: 0,
    model_discovery: Some(ModelDiscovery {
        binary: "traecli",
        binary_env: "TRAECLI_BIN",
        arguments: &["models"],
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
            "Model for backend 'traecli' (see `traecli models`); ignored otherwise. An explicit value overrides the /use session worker model, then TRAECLI_MODEL, ai.traecli.default_model, and built-in 'GPT-5.6-Sol' defaults.",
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
        let model =
            runner::traecli_model_for(context.backend_model.or(context.session_worker_model));
        let agent_reason = context
            .selection_explanation
            .split_once('\n')
            .map(|(agent_reason, _)| agent_reason)
            .unwrap_or(context.selection_explanation);
        let model_reason = DESCRIPTOR
            .text
            .model_reason
            .unwrap()
            .replace("{model}", &model);
        ExecutionIdentity {
            backend: DESCRIPTOR.id,
            model,
            reasoning_effort: context
                .backend_reasoning_effort
                .and_then(runner::normalize_traecli_reasoning_effort)
                .map(str::to_string),
            selection_explanation: format!("{agent_reason}\n{model_reason}"),
        }
    }

    fn continuation(&self, context: &ContinueContext<'_>) -> Result<Continuation, String> {
        backend_session::prepare_continuation(
            DESCRIPTOR.id,
            context,
            runner::looks_like_session_id,
            DESCRIPTOR.text.continue_target_error.unwrap(),
        )
    }

    fn model_names(&self) -> Vec<String> {
        traecli_models::traecli_model_names()
    }

    fn usage_accounting(
        &self,
        settlement: UsageSettlement,
        resume_session: Option<&str>,
    ) -> Option<Box<dyn BackendUsageAccounting>> {
        Some(Box::new(runner::TraeCliUsage::new(settlement, resume_session)))
    }

    fn run<'a>(
        &'a self,
        context: RunContext,
        mut events: Events,
        cancel: Arc<AtomicBool>,
    ) -> BackendFuture<'a, Outcome> {
        Box::pin(async move {
            let RunContext::External(mut spec) = context else {
                return Outcome::failed(
                    "traecli backend requires an external run context".to_string(),
                    &events,
                    DESCRIPTOR.text.default_progress,
                );
            };
            if let Some(slot) = &events.phase_slot {
                spec.phase_slot = Some(slot.clone());
            } else {
                events.phase_slot = spec.phase_slot.clone();
            }
            let slot = events
                .session_slot
                .get_or_insert_with(|| Arc::new(Mutex::new(None)))
                .clone();
            if let Err(error) = validate_external_skill_context(&spec) {
                return Outcome::failed(error, &events, DESCRIPTOR.text.default_progress);
            }
            let evidence_slot = Arc::new(Mutex::new(None));
            let result = runner::run_traecli_subagent_with_events(
                &spec,
                cancel,
                slot,
                evidence_slot.clone(),
                events.usage_account.clone(),
            )
            .await;
            let evidence = super::super::registry::lock_unpoisoned(&evidence_slot).clone();
            execution_outcome(result, evidence, &events)
        })
    }
}

fn execution_outcome(
    result: Result<runner::TraeCliOutcome, String>,
    evidence: Option<runner::TraeCliOutcome>,
    events: &Events,
) -> Outcome {
    let (mut outcome, final_body) = match result {
        Ok(final_body) => (
            Outcome {
                backend_session: events
                    .session_slot
                    .as_ref()
                    .and_then(backend_session::captured_session),
                ..Outcome::default()
            },
            Some(final_body),
        ),
        Err(error) => (
            Outcome::failed(error, events, DESCRIPTOR.text.default_progress),
            evidence,
        ),
    };
    if let Some(final_body) = final_body {
        // The parent sees every assistant message of a multi-turn run; response
        // validation, handoff parsing, and verification extraction keep reading
        // the final assistant text alone. A failed parse can contain only a
        // checkpoint, so never replace retained slot evidence with an empty body.
        let parsed_payload = final_body.parent_payload();
        if !parsed_payload.trim().is_empty() {
            if outcome.parent_payload.trim().is_empty() {
                outcome.parent_payload = parsed_payload;
            } else if !outcome.parent_payload.contains(parsed_payload.trim()) {
                outcome
                    .parent_payload
                    .push_str("\n\nParsed backend messages (partial result; unverified):\n");
                outcome.parent_payload.push_str(&parsed_payload);
            }
        }
        if !final_body.result.trim().is_empty() {
            outcome.validation_body = final_body.result;
        }
        outcome.progress = final_body
            .num_turns
            .map(|turns| format!("traecli turns {turns}"))
            .unwrap_or_else(|| DESCRIPTOR.text.default_progress.to_string());
    }
    outcome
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
