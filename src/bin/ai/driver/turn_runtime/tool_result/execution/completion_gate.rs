//! Completion-evidence gate: after a provable tool-level mutation (apply_patch /
//! write_file succeeded), every final response is checked purely against the tool
//! record. The final's wording is never classified — positive and negative word
//! lists are both inherently incomplete (a missed positive phrasing lets an
//! unverified claim pass; a missed negative phrasing reopens an honest answer) —
//! so the gate triggers on the provable state alone: a mutation followed by zero
//! post-mutation work reopens once no matter how the final is phrased.

use super::*;

pub(in crate::ai::driver::turn_runtime) const COMPLETION_EVIDENCE_REQUIRED_MARKER: &str =
    "self_note:completion_evidence_required";
pub(in crate::ai::driver::turn_runtime) const COMPLETION_EVIDENCE_UNVERIFIED_NOTE: &str = "runtime:completion_evidence_unverified\nA final response was recorded after a project mutation without observed post-mutation verification.";
pub(in crate::ai::driver::turn_runtime) const COMPLETION_EVIDENCE_WARNING: &str = "[Runtime warning] Completion/impact claim is unverified: no successful post-mutation check, test, diff, or status command was observed.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::ai::driver::turn_runtime) enum CompletionEvidenceGateAction {
    Allow,
    Reopen,
    Warn,
}

#[derive(Default)]
pub(in crate::ai::driver::turn_runtime) struct CompletionEvidenceState {
    /// Whether any change was observed in this turn (tool-level or command-level). Kept
    /// for downstream consumers such as checkpoint-phase hints; the gate decision only
    /// uses `successful_tool_level_mutation` (see below), because command-level “changes”
    /// are intent classification and may misjudge read-only commands as changes.
    pub(in crate::ai::driver::turn_runtime) successful_mutation: bool,
    /// Whether a provable tool-level change occurred (apply_patch / write_file succeeded).
    /// This is the only trusted change evidence for the gate: command-level “changes” can
    /// be false positives, and Reopen/Warn based on them would force the model to repeat
    /// conclusions (the allowlist can never be complete, so we drop reliance on that class).
    pub(super) successful_tool_level_mutation: bool,
    pub(in crate::ai::driver::turn_runtime) successful_post_mutation_verification: bool,
    successful_post_mutation_scope_review: bool,
    successful_post_mutation_behavior_check: bool,
    /// Whether a successful call other than plan bookkeeping ran after the mutation
    /// (e.g. a command or read_file). The classifier cannot exhaustively recognize verification
    /// commands (e.g. python3 scripts); such calls do not prove the check passed, but they
    /// do prove the model did post-mutation work. When set, the gate silently Allows —
    /// asserting “no check observed” would be false and would tempt the model to
    /// defensively restate its conclusions.
    pub(super) successful_post_mutation_activity: bool,
    /// Whether a known check failed after the mutation without a later successful
    /// behavior check at the same mutation revision. Later benign calls and scope-only
    /// reviews do not clear the failure; the gate warns regardless of the final response's wording.
    pub(super) successful_post_mutation_failed_check: bool,
}

/// Scan only the canonical messages of the current user turn, pairing each call with its
/// result by `tool_call_id`. Only provable tool-level mutations (apply_patch / write_file
/// succeeding) invalidate earlier verification; command-level “changes” are intent
/// classification and may be false positives, so they no longer reset gate signals.
/// Within one compound command, only later checks in a pure `&&` success chain can
/// cover the latest change.
pub(in crate::ai::driver::turn_runtime) fn completion_evidence_state(
    turn_messages: &[Message],
) -> CompletionEvidenceState {
    let mut state = CompletionEvidenceState::default();
    let mut calls_by_id: HashMap<String, ToolCall> = HashMap::new();
    let mut command_sessions: HashMap<String, (ToolCall, String, usize, bool)> = HashMap::new();
    let mut mutation_revision = 0;

    for message in turn_messages {
        if let Some(tool_calls) = &message.tool_calls {
            for tool_call in tool_calls {
                calls_by_id.insert(tool_call.id.clone(), tool_call.clone());
            }
        }
        if message.role != "tool" {
            continue;
        }
        let Some(tool_call) = message
            .tool_call_id
            .as_deref()
            .and_then(|tool_call_id| calls_by_id.get(tool_call_id))
        else {
            continue;
        };

        use crate::ai::driver::turn_runtime::progress::{
            ToolResultProgressStatus, classify_tool_result_progress, command_session_result,
        };
        let is_poll = tool_call.function.name == "command_session";
        let tool_succeeded = completion_tool_result_succeeded(&message.content);
        let mut tool_failed = matches!(
            classify_tool_result_progress(message.content.as_str().unwrap_or_default()),
            ToolResultProgressStatus::Failure
                | ToolResultProgressStatus::BlockedOutsideWorkspace(_)
        );
        let mut evidence_content = message.content.clone();
        let mut covers_mutation = true;
        let originating_call;
        let tool_call = if is_poll {
            let Ok(args) = serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments)
            else {
                continue;
            };
            if !matches!(
                args.get("action").and_then(serde_json::Value::as_str),
                Some("poll" | "write")
            ) {
                continue;
            }
            let origin = args
                .get("session_id")
                .and_then(serde_json::Value::as_str)
                .and_then(|id| command_sessions.get_mut(id));
            let Some((call, output, revision, failed)) = origin else {
                continue;
            };
            *failed |= tool_failed;
            tool_failed = *failed;
            output.push('\n');
            output.push_str(message.content.as_str().unwrap_or_default());
            evidence_content = serde_json::Value::String(output.clone());
            covers_mutation = *revision == mutation_revision;
            originating_call = call.clone();
            &originating_call
        } else {
            if tool_call.function.name == "execute_command"
                && let Some((Some(id), _)) =
                    command_session_result(message.content.as_str().unwrap_or_default())
            {
                command_sessions.insert(
                    id.to_string(),
                    (
                        tool_call.clone(),
                        message.content.as_str().unwrap_or_default().to_string(),
                        mutation_revision,
                        tool_failed,
                    ),
                );
            }
            tool_call
        };
        if tool_call.function.name == "execute_command" {
            let args = serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments)
                .unwrap_or_default();
            let effects = {
                crate::ai::driver::turn_runtime::iteration::execute_command_segment_effects_for_args(
                    &args,
                )
            };
            let output_confirms_behavior_check =
                crate::ai::driver::turn_runtime::iteration::behavior_check_output_confirms_source_success(&args, &evidence_content);
            // Command-level determination: whether the whole command output a failed known check.
            // When `cargo check | tail -5` fails, the tail segment itself is not a check; if
            // judged per segment it would be misrecorded as “post-mutation activity”, so the
            // whole command must be considered together.
            let output_reports_behavior_failure =
                behavior_check_output_reports_failure(&evidence_content);
            let mut command_has_failed_known_check = false;
            for effect in &effects {
                command_has_failed_known_check |=
                    effect.behavior_check && (tool_failed || output_reports_behavior_failure);
            }
            let had_mutation_before_command = state.successful_mutation && covers_mutation;
            if had_mutation_before_command && output_reports_behavior_failure {
                state.successful_post_mutation_failed_check = true;
            }
            for effect in &effects {
                let had_mutation = state.successful_mutation && covers_mutation;
                // Command-level changes are only recorded into successful_mutation (for
                // downstream consumers such as checkpoint-phase hints) and no longer reset
                // gate signals: command-level “changes” are intent classification and may
                // misjudge read-only commands as changes; resetting would make the gate
                // think “nothing was done after the mutation”, causing false Reopen/Warn
                // and forcing the model to repeat conclusions.
                if !is_poll && effect.project_mutation {
                    state.successful_mutation = true;
                }
                if tool_succeeded
                    && !command_has_failed_known_check
                    && had_mutation
                    && (effect.success_guaranteed
                        || (effect.behavior_check && output_confirms_behavior_check))
                    && (effect.scope_review || effect.behavior_check)
                {
                    state.successful_post_mutation_verification = true;
                    state.successful_post_mutation_scope_review |= effect.scope_review;
                    state.successful_post_mutation_behavior_check |= effect.behavior_check;
                    // A later successful behavior check supersedes an earlier failure
                    // at the same mutation revision. Benign activity and scope-only
                    // reviews deliberately leave the failure evidence untouched.
                    if effect.behavior_check {
                        state.successful_post_mutation_failed_check = false;
                    }
                }
            }
            // Command-level “post-mutation activity”: a successful command that ran after
            // the mutation and output no failed known check is recorded as post-mutation
            // activity. Verification commands the classifier cannot recognize (python3
            // scripts) and command-level changes themselves land here; when set, the gate
            // silently Allows — it proves the model did post-mutation work, so injecting
            // an “no check observed” assertion would be false and would tempt the model
            // to restate conclusions.
            // Conversely, output reporting a known check failure is recorded separately;
            // later benign calls must not clear it, while a later successful behavior
            // check clears it in the verification branch above.
            if had_mutation_before_command {
                if command_has_failed_known_check {
                    state.successful_post_mutation_failed_check = true;
                } else if tool_succeeded {
                    state.successful_post_mutation_activity = true;
                }
            }
        } else if !tool_succeeded {
            continue;
        } else if tool_call_is_successful_mutation_candidate(tool_call) {
            // Tool-level mutations (apply_patch / write_file) are the gate's only trusted
            // change evidence; each success invalidates earlier verification.
            state.successful_mutation = true;
            mutation_revision += 1;
            state.successful_tool_level_mutation = true;
            state.successful_post_mutation_verification = false;
            state.successful_post_mutation_scope_review = false;
            state.successful_post_mutation_behavior_check = false;
            state.successful_post_mutation_activity = false;
            state.successful_post_mutation_failed_check = false;
        } else if state.successful_mutation
            && !matches!(
                tool_call.function.name.as_str(),
                "plan" | "plan_read" | "plan_update"
            )
        {
            // Plan bookkeeping describes work; it does not inspect the mutation.
            // Successful read-only/informational tools after the mutation (read_file,
            // search_overflow, etc.) also count as post-mutation activity; otherwise
            // apply_patch → read_file → final would be misjudged as “nothing done” and
            // Reopened, forcing the model to repeat conclusions.
            state.successful_post_mutation_activity = true;
        }
    }

    state
}

pub(in crate::ai::driver::turn_runtime) fn behavior_check_output_confirms_success(
    content: &serde_json::Value,
) -> bool {
    crate::ai::driver::turn_runtime::iteration::behavior_check_output_confirms_success(content)
}

pub(in crate::ai::driver::turn_runtime) fn behavior_check_output_reports_failure(
    content: &serde_json::Value,
) -> bool {
    crate::ai::driver::turn_runtime::iteration::behavior_check_output_reports_failure(content)
}

pub(in crate::ai::driver::turn_runtime) fn completion_tool_result_succeeded(
    content: &serde_json::Value,
) -> bool {
    use crate::ai::driver::turn_runtime::progress::{
        ToolResultProgressStatus, classify_tool_result_progress,
    };
    // One status classifier is shared by the completion gate, the checkpoint
    // phase, the loop detector, and the progress ledger. Adding a new command
    // wrapper must not require teaching each consumer a new failure prefix.
    !matches!(
        classify_tool_result_progress(content.as_str().unwrap_or_default()),
        ToolResultProgressStatus::Failure
            | ToolResultProgressStatus::BlockedOutsideWorkspace(_)
            | ToolResultProgressStatus::Running
            | ToolResultProgressStatus::Unknown
    )
}

pub(in crate::ai::driver::turn_runtime) fn tool_call_is_successful_mutation_candidate(
    tool_call: &ToolCall,
) -> bool {
    match tool_call.function.name.as_str() {
        "apply_patch" => serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments)
            .ok()
            .is_some_and(|args| {
                !args
                    .get("dry_run")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
            }),
        "write_file" => serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments)
            .ok()
            .is_some_and(|args| {
                !args
                    .get("temp")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
            }),
        "execute_command" => {
            serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments)
                .ok()
                .and_then(|args| {
                    crate::ai::tools::service::execute_command_arg(&args)
                        .map(crate::ai::driver::turn_runtime::iteration::execute_command_may_mutate)
                })
                .unwrap_or(false)
        }
        _ => false,
    }
}

pub(in crate::ai::driver::turn_runtime) fn completion_evidence_gate_action(
    messages: &mut Vec<Message>,
    turn_messages: &[Message],
    _final_text: &str,
    force_final_response: bool,
    iteration: usize,
    max_iterations: usize,
) -> CompletionEvidenceGateAction {
    let evidence = completion_evidence_state(turn_messages);

    // Purely structural gate: no claim wording is ever classified, because positive
    // and negative word lists are both inherently incomplete — a missed positive
    // phrasing lets an unverified claim pass (dangerous), a missed negative phrasing
    // reopens an honest answer (annoying). The provable tool record carries
    // everything the gate needs:
    //   - no provable tool-level mutation   -> nothing to verify -> Allow
    //   - known check failure without a later successful behavior check
    //     -> provable unrecovered failure -> Warn
    //   - any successful post-mutation work -> the model did something after the
    //     change -> Allow (asserting "no check observed" would be false)
    //   - otherwise (mutation, then nothing, then a final) -> the change is
    //     unverifiable no matter how it is phrased -> Reopen once, Warn on repeat.
    // The final's wording is deliberately not consulted (hence `_final_text`); honest
    // "cannot verify" replies and promised follow-up checks are not exempt — the
    // reopen note tells the model to inspect the diff, run the narrowest check, or
    // state the limitation explicitly.
    if !evidence.successful_tool_level_mutation {
        return CompletionEvidenceGateAction::Allow;
    }
    if evidence.successful_post_mutation_failed_check {
        return CompletionEvidenceGateAction::Warn;
    }

    // Any successful post-mutation work counts (whether or not it is recognized as
    // “verification”): verification commands the classifier cannot recognize (python3
    // scripts) and read-only tools (read_file) both qualify. Silently Allow here —
    // injecting a “no check observed” assertion would be false and would make the model
    // defensively restate its conclusions; only provable “zero post-mutation activity”
    // deserves Reopen/Warn.
    if evidence.successful_post_mutation_activity {
        return CompletionEvidenceGateAction::Allow;
    }

    let already_fired =
        current_turn_has_internal_marker(messages, COMPLETION_EVIDENCE_REQUIRED_MARKER);
    if already_fired || force_final_response || iteration >= max_iterations {
        return CompletionEvidenceGateAction::Warn;
    }

    let note = format!(
        "{COMPLETION_EVIDENCE_REQUIRED_MARKER}\n\
         A successful project mutation occurred in the current user turn, but no successful post-mutation verification was observed.\n\
         This is not a final answer. Inspect the current diff, then run the narrowest targeted check/test/diff/status command.\n\
         Only then report completion or impact; if verification is impossible, report that limitation explicitly."
    );
    messages.push(Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: serde_json::Value::String(note),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    });
    CompletionEvidenceGateAction::Reopen
}

/// Marker and texts of the recoverable-pause gate.
///
/// A pre-execution pause is a runtime-side condition the paused call is expected
/// to survive inside the same turn when the recovery budget grants another round:
/// the scoped-instruction pause is self-healing (the missing documents are added
/// on the next model step), while the
/// patch-retry pause clears only once the caller re-reads the target — which is
/// why the reopen note defers to the recovery the pause reply prescribed instead
/// of promising that a bare retry succeeds. The completion gate cannot see this
/// state — a paused call mutates nothing, so its evidence stays empty — and the
/// turn can otherwise end with "I will retry next round" and no trace that the
/// action never ran; the user has to ask again for work the runtime was ready
/// to do.
pub(in crate::ai::driver::turn_runtime) const RECOVERABLE_PAUSE_RETRY_MARKER: &str =
    "[recoverable-pause-retry]";
pub(in crate::ai::driver::turn_runtime) const RECOVERABLE_PAUSE_RETRY_NOTE: &str = "[recoverable-pause-retry]\n\
     A tool call was paused before execution in the current user turn and nothing ran after it.\n\
     This is not a final answer. Complete the recovery the pause reply prescribed (loading the instruction documents it named, or reading the target before retrying the patch), then re-issue the paused call in this turn; report a blocker only if that retry fails too.";
pub(in crate::ai::driver::turn_runtime) const RECOVERABLE_PAUSE_WARNING: &str = "[Runtime warning] A tool call was paused before execution and the turn ended without retrying it, so the requested action was most likely never performed.";
pub(in crate::ai::driver::turn_runtime) const RECOVERABLE_PAUSE_UNVERIFIED_NOTE: &str = "runtime:recoverable_pause_unretried\nA final response was recorded after a recoverable pre-execution pause without a retry.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::ai::driver::turn_runtime) enum RecoverablePauseGateAction {
    Allow,
    Reopen,
    Warn,
}

/// Whether a tool result is one of the runtime's recoverable pause replies.
///
/// The sentence alone does not identify one: both prefixes also exist as source
/// text in this repository, so a `read_file`/`grep` result can quote them
/// verbatim. Every reply `rejection.rs` builds is an error result, and an error
/// result always starts with `Error: ` — file and command output does not.
pub(super) fn is_recoverable_pause_reply(text: &str) -> bool {
    text.starts_with("Error: ")
        && (text.contains(SCOPED_INSTRUCTIONS_PAUSE_PREFIX)
            || text.contains(PATCH_RETRY_PAUSE_PREFIX))
}

/// Whether a recoverable pause in this turn is still unretried.
///
/// The pause replies are runtime-authored (`rejection.rs` builds them from the
/// same prefixes), so this is a structural check of the tool record, never a
/// classification of the model's wording. Any successful tool result after the
/// pause clears the condition: only a pause followed by provable zero activity
/// reopens, because demanding a retry of the same tool would reopen turns that
/// recovered another way.
fn recoverable_pause_unretried(turn_messages: &[Message]) -> bool {
    let mut paused = false;
    let mut progressed = false;
    for message in turn_messages {
        if message.role != "tool" {
            continue;
        }
        let text = message.content.as_str().unwrap_or_default();
        if is_recoverable_pause_reply(text) {
            paused = true;
            progressed = false;
            continue;
        }
        if paused && completion_tool_result_succeeded(&message.content) {
            progressed = true;
        }
    }
    paused && !progressed
}

pub(in crate::ai::driver::turn_runtime) fn recoverable_pause_gate_action(
    messages: &mut Vec<Message>,
    turn_messages: &[Message],
    force_final_response: bool,
    iteration: usize,
    max_iterations: usize,
) -> RecoverablePauseGateAction {
    if !recoverable_pause_unretried(turn_messages) {
        return RecoverablePauseGateAction::Allow;
    }
    // One reopen per turn, shared with the other final gates: the caller passes
    // `!final_gate_reopen_allowed` in and consumes the retry on Reopen, exactly
    // as it does for `completion_evidence_gate_action`.
    if current_turn_has_internal_marker(messages, RECOVERABLE_PAUSE_RETRY_MARKER)
        || force_final_response
        || iteration >= max_iterations
    {
        return RecoverablePauseGateAction::Warn;
    }
    messages.push(Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: serde_json::Value::String(RECOVERABLE_PAUSE_RETRY_NOTE.to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    });
    RecoverablePauseGateAction::Reopen
}
