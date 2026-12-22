//! Pure plan data and transitions; persistence and rendering live in sibling modules.

use std::time::{SystemTime, UNIX_EPOCH};

use rust_tools::commonw::{FastMap, FastSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Warn only when replacing a terminal status; ordinary progress and skips remain valid.
fn transition_warning(step: u64, from: StepStatus, to: StepStatus) -> Option<String> {
    if from != to && from.is_terminal() {
        Some(format!(
            "Warning: step {step} was marked {}, and is now {} — this overrides a terminal status (only valid for a deliberate redo/retry/reopen).",
            from.name(),
            to.name()
        ))
    } else {
        None
    }
}

/// Step status uses the same lowercase strings as the `plan_update` parameter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum StepStatus {
    #[default]
    Pending,
    Running,
    Done,
    Failed,
    Skipped,
}

impl StepStatus {
    pub(crate) const ALL: [&'static str; 5] = ["pending", "running", "done", "failed", "skipped"];

    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "pending" => Self::Pending,
            "running" => Self::Running,
            "done" => Self::Done,
            "failed" => Self::Failed,
            "skipped" => Self::Skipped,
            _ => return None,
        })
    }

    /// Status label used in transition warnings and tool parameters.
    fn name(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }

    /// Whether the status is terminal: once a step entered `done`/`failed`/`skipped`,
    /// rewriting it to another status counts as overriding a terminal status
    /// (redo/retry/reopen), which `apply_update` reports as a warning.
    pub(crate) fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Skipped)
    }
}

/// Caller-reported verification, not independently checked evidence or a completion gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PlanVerification {
    pub(crate) status: VerificationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) evidence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gap: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum VerificationStatus {
    Unverified,
    Partial,
    Verified,
    NotApplicable,
}

#[derive(Debug, Clone)]
pub(crate) struct PlanUpdate {
    pub(crate) step: u64,
    pub(crate) status: StepStatus,
    pub(crate) note: Option<String>,
    pub(crate) verification: Option<PlanVerification>,
}

/// Persisted state of one step. Optional metadata keeps schema-v1 files compatible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PlanStepState {
    pub(crate) step: u64,
    pub(crate) action: String,
    #[serde(default)]
    pub(crate) reason: String,
    #[serde(default)]
    pub(crate) tool: String,
    #[serde(default)]
    pub(crate) delegate: bool,
    #[serde(default)]
    pub(crate) parallelizable: bool,
    #[serde(default)]
    pub(crate) status: StepStatus,
    /// Optional update note, such as a failure reason or skip rationale.
    #[serde(default)]
    pub(crate) note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) acceptance: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) verification: Option<PlanVerification>,
}

impl PlanStepState {
    fn same_spec(&self, other: &Self) -> bool {
        self.action == other.action
            && self.reason == other.reason
            && self.tool == other.tool
            && self.acceptance == other.acceptance
            && self.delegate == other.delegate
            && self.parallelizable == other.parallelizable
    }

    pub(crate) fn explicit_gap(&self) -> Option<&str> {
        self.verification
            .as_ref()?
            .gap
            .as_deref()
            .filter(|gap| !gap.trim().is_empty())
    }
}

/// Transition metadata; warnings are echoed by the tool and are not persisted.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StepTransition {
    pub(crate) from: StepStatus,
    pub(crate) to: StepStatus,
    pub(crate) warning: Option<String>,
}

/// Complete state of the session's active plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PlanState {
    pub(crate) schema_version: u32,
    pub(crate) summary: String,
    pub(crate) steps: Vec<PlanStepState>,
    pub(crate) updated_at_ms: u64,
    /// Session turn that last wrote this plan (0 for legacy files). Plan commitments
    /// are turn-scoped: a later turn is bound only after it writes the plan again.
    #[serde(default)]
    pub(crate) turn_id: u64,
}

impl PlanState {
    /// Carry status, notes and verification only when the complete step specification,
    /// including acceptance, matches. Changed specifications start pending.
    pub(crate) fn build(
        summary: &str,
        raw_steps: &[Value],
        previous: Option<&PlanState>,
    ) -> Result<Self, String> {
        let mut steps = parse_step_specs(raw_steps)?;
        if let Some(previous) = previous {
            for (index, old) in replan_matches(&steps, raw_steps, &previous.steps) {
                let step = &mut steps[index];
                step.status = old.status;
                step.note = old.note.clone();
                step.verification = old.verification.clone();
            }
        }
        Ok(Self {
            schema_version: 1,
            summary: summary.to_string(),
            steps,
            updated_at_ms: now_ms(),
            turn_id: 0,
        })
    }

    /// Whether any step still needs work (`failed` counts: it needs a retry or an
    /// explicit skip).
    pub(crate) fn has_unsettled_steps(&self) -> bool {
        self.steps.iter().any(|s| {
            matches!(
                s.status,
                StepStatus::Pending | StepStatus::Running | StepStatus::Failed
            )
        })
    }

    /// Update one step without mutation on a missing target. Reopening terminal
    /// statuses is allowed and reports a warning for the caller to display.
    pub(crate) fn apply_update(
        &mut self,
        step: u64,
        status: StepStatus,
        note: Option<String>,
    ) -> Result<StepTransition, String> {
        self.apply_update_with_verification(step, status, note, None)
    }

    /// Same-status edits preserve omitted verification; a status change invalidates it.
    /// Notes always replace the previous note, including omission clearing it.
    pub(crate) fn apply_update_with_verification(
        &mut self,
        step: u64,
        status: StepStatus,
        note: Option<String>,
        verification: Option<PlanVerification>,
    ) -> Result<StepTransition, String> {
        let target = self
            .steps
            .iter_mut()
            .find(|s| s.step == step)
            .ok_or_else(|| format!("Step {step} not found in the active plan."))?;
        let from = target.status;
        if verification.is_some() || from != status {
            target.verification = verification;
        }
        target.status = status;
        target.note = note;
        self.updated_at_ms = now_ms();
        Ok(StepTransition {
            from,
            to: status,
            warning: transition_warning(step, from, status),
        })
    }

    pub(crate) fn done_count(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| s.status == StepStatus::Done)
            .count()
    }

    pub(crate) fn running_count(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| s.status == StepStatus::Running)
            .count()
    }

    pub(crate) fn failed_count(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| s.status == StepStatus::Failed)
            .count()
    }

    pub(crate) fn skipped_count(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| s.status == StepStatus::Skipped)
            .count()
    }

    /// Whether a progress line should be rendered.
    pub(crate) fn has_progress(&self) -> bool {
        self.steps.iter().any(|s| s.status != StepStatus::Pending)
    }
}

fn replan_matches<'a>(
    steps: &[PlanStepState],
    raw_steps: &[Value],
    previous: &'a [PlanStepState],
) -> Vec<(usize, &'a PlanStepState)> {
    // An explicit address is reserved even if the caller replaced its specification.
    let pinned: FastSet<_> = raw_steps
        .iter()
        .filter_map(|raw| raw["step"].as_u64())
        .collect();
    let by_number: FastMap<_, _> = previous.iter().map(|step| (step.step, step)).collect();
    steps
        .iter()
        .enumerate()
        .filter_map(|(index, spec)| {
            let at_number = |number| {
                by_number
                    .get(&number)
                    .copied()
                    .filter(|old| spec.same_spec(old))
            };
            if pinned.contains(&spec.step) {
                return at_number(spec.step).map(|old| (index, old));
            }
            let implicit_match =
                |s: &&PlanStepState| !pinned.contains(&s.step) && spec.same_spec(s);
            let mut old_group = previous.iter().filter(implicit_match);
            let first = old_group.next()?;
            let size = 1 + old_group.count();
            let mut new_group = steps.iter().filter(implicit_match);
            if size != new_group.clone().count() {
                return None;
            }
            if size == 1 {
                return Some((index, first));
            }
            // Identical implicit steps are distinguishable only at unchanged addresses.
            if new_group.all(|s| at_number(s.step).is_some()) {
                return at_number(spec.step).map(|old| (index, old));
            }
            None
        })
        .collect()
}

fn parse_step_specs(raw_steps: &[Value]) -> Result<Vec<PlanStepState>, String> {
    let mut out = Vec::with_capacity(raw_steps.len());
    let mut seen_steps = FastSet::default();
    for (index, step) in raw_steps.iter().enumerate() {
        let step_obj = step.as_object().ok_or("Each step must be a JSON object.")?;
        let step_num = match step_obj.get("step") {
            Some(value) => value
                .as_u64()
                .ok_or("Each step must have an integer 'step' field.")?,
            None => index as u64 + 1,
        };
        if !seen_steps.insert(step_num) {
            return Err(format!(
                "Duplicate plan step number {step_num}. Step numbers must be unique across steps."
            ));
        }
        let action = step_obj
            .get("action")
            .and_then(|v| v.as_str())
            .ok_or("Each step must have an 'action' string field.")?;
        let acceptance = step_obj
            .get("acceptance")
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_string)
                    .ok_or("Step 'acceptance' must be a string.")
            })
            .transpose()?;
        let reason = step_obj
            .get("reason")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        // Match the plan tool's default label for omitted tools.
        let tool = step_obj
            .get("tool")
            .and_then(|v| v.as_str())
            .unwrap_or("unspecified");
        let delegate = step_obj
            .get("delegate")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let parallelizable = step_obj
            .get("parallelizable")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        out.push(PlanStepState {
            step: step_num,
            action: action.to_string(),
            reason: reason.to_string(),
            tool: tool.to_string(),
            delegate,
            parallelizable,
            status: StepStatus::Pending,
            note: None,
            acceptance,
            verification: None,
        });
    }
    Ok(out)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_step_status_parse() {
        assert_eq!(StepStatus::parse("done"), Some(StepStatus::Done));
        assert_eq!(StepStatus::parse("pending"), Some(StepStatus::Pending));
        assert_eq!(StepStatus::parse("bogus"), None);
    }

    #[test]
    fn legacy_v1_defaults_optional_metadata_without_changing_status_or_note() {
        let state: PlanState = serde_json::from_value(serde_json::json!({
            "schema_version": 1, "summary": "Legacy", "updated_at_ms": 123,
            "steps": [{"step": 7, "action": "Inspect", "status": "failed", "note": "blocked"}]
        }))
        .unwrap();
        assert_eq!(state.schema_version, 1);
        assert_eq!(state.turn_id, 0);
        assert_eq!(state.steps[0].status, StepStatus::Failed);
        assert_eq!(state.steps[0].note.as_deref(), Some("blocked"));
        assert_eq!(state.steps[0].acceptance, None);
        assert_eq!(state.steps[0].verification, None);
        assert!(state.has_unsettled_steps());
    }

    #[test]
    fn acceptance_and_full_spec_control_carryover_and_verification_invalidation() {
        let raw = serde_json::json!([{
            "step": 1, "action": "Verify", "reason": "Check output", "tool": "execute_command",
            "delegate": false, "parallelizable": true, "acceptance": "Named test passes"
        }]);
        let mut state = PlanState::build("Original", raw.as_array().unwrap(), None).unwrap();
        let verification = PlanVerification {
            status: VerificationStatus::Partial,
            evidence: Some("test result".into()),
            gap: Some("live runtime not checked".into()),
        };
        state
            .apply_update_with_verification(
                1,
                StepStatus::Done,
                Some("checked".into()),
                Some(verification.clone()),
            )
            .unwrap();
        // Caller-reported gaps do not reopen a terminal step or certify its evidence.
        assert!(!state.has_unsettled_steps());
        let rebuilt =
            PlanState::build("New summary", raw.as_array().unwrap(), Some(&state)).unwrap();
        assert_eq!(rebuilt.steps, state.steps);
        for (field, replacement) in [
            ("acceptance", serde_json::json!("Other criterion")),
            ("action", serde_json::json!("Other action")),
            ("reason", serde_json::json!("Other reason")),
            ("tool", serde_json::json!("other_tool")),
            ("delegate", serde_json::json!(true)),
            ("parallelizable", serde_json::json!(false)),
            ("step", serde_json::json!(2)),
        ] {
            let mut changed = raw.clone();
            changed[0][field] = replacement;
            let reset =
                PlanState::build("Changed", changed.as_array().unwrap(), Some(&state)).unwrap();
            assert_eq!(reset.steps[0].status, StepStatus::Pending, "{field}");
            assert_eq!(reset.steps[0].note, None, "{field}");
            assert_eq!(reset.steps[0].verification, None, "{field}");
        }
        let mut removed = raw.clone();
        removed[0].as_object_mut().unwrap().remove("acceptance");
        assert_eq!(
            PlanState::build("Changed", removed.as_array().unwrap(), Some(&state))
                .unwrap()
                .steps[0]
                .status,
            StepStatus::Pending
        );
        let mut invalid = raw.clone();
        invalid[0]["acceptance"] = serde_json::json!(false);
        assert!(PlanState::build("Bad", invalid.as_array().unwrap(), Some(&state)).is_err());
        state.apply_update(1, StepStatus::Done, None).unwrap();
        assert_eq!(state.steps[0].note, None);
        assert_eq!(state.steps[0].verification, Some(verification));
        state.apply_update(1, StepStatus::Running, None).unwrap();
        assert_eq!(state.steps[0].verification, None);
        let replacement = PlanVerification {
            status: VerificationStatus::Unverified,
            evidence: None,
            gap: None,
        };
        state
            .apply_update_with_verification(1, StepStatus::Skipped, None, Some(replacement.clone()))
            .unwrap();
        assert_eq!(state.steps[0].verification, Some(replacement));
    }

    #[test]
    fn replan_does_not_assign_ambiguous_duplicate_progress() {
        use serde_json::json;
        let a = json!({"action": "Repeat"});
        let b = json!({"action": "Report"});
        let mut prev = PlanState::build("", &[a.clone(), a.clone(), b.clone()], None).unwrap();
        prev.apply_update(1, StepStatus::Done, Some("first".into()))
            .unwrap();
        prev.apply_update(2, StepStatus::Failed, Some("second".into()))
            .unwrap();
        let replan = |steps: &[Value]| PlanState::build("", steps, Some(&prev)).unwrap().steps;
        // Unchanged addresses and explicit identities are distinguishable.
        assert_eq!(replan(&[a.clone(), a.clone(), b.clone()]), prev.steps);
        let explicit = replan(&[
            json!({"step": 2, "action": "Repeat"}),
            json!({"step": 1, "action": "Repeat"}),
        ]);
        assert_eq!(explicit, [prev.steps[1].clone(), prev.steps[0].clone()]);
        // Overlapping positions after a move, removal or insertion are not identities.
        for steps in [
            vec![b.clone(), a.clone(), a.clone()],
            vec![a.clone()],
            vec![a.clone(), a.clone(), a.clone()],
        ] {
            assert!(
                replan(&steps)
                    .iter()
                    .all(|step| step.status == StepStatus::Pending && step.note.is_none())
            );
        }
        // One explicit address disambiguates the other implicit occurrence.
        let pinned = replan(&[
            json!({"step": 9, "action": "Report"}),
            json!({"step": 1, "action": "Repeat"}),
            a,
        ]);
        assert_eq!(pinned[1], prev.steps[0]);
        assert_eq!(pinned[2].step, 3);
        assert_eq!(pinned[2].status, prev.steps[1].status);
        assert_eq!(pinned[2].note, prev.steps[1].note);
    }

    #[test]
    fn replan_reserves_reused_explicit_numbers_and_matches_full_implicit_specs() {
        use serde_json::json;
        let prev: PlanState = serde_json::from_value(json!({
            "schema_version": 1, "summary": "Old", "updated_at_ms": 0,
            "steps": [{"step": 7, "action": "Inspect", "tool": "read_file", "status": "done", "note": "observed"}]
        })).unwrap();
        let inspect = json!({"action": "Inspect", "tool": "read_file"});
        let build = |steps: &[Value]| PlanState::build("", steps, Some(&prev)).unwrap().steps;
        let moved = build(&[inspect.clone()]);
        assert_eq!(moved[0].step, 1);
        assert_eq!(moved[0].status, StepStatus::Done);
        assert_eq!(moved[0].note, prev.steps[0].note);
        for steps in [
            vec![inspect.clone(), json!({"step": 7, "action": "Replacement"})],
            vec![inspect.clone(), inspect],
            vec![json!({"action": "Inspect", "tool": "read_file", "acceptance": "New criterion"})],
        ] {
            assert!(
                build(&steps)
                    .iter()
                    .all(|step| step.status == StepStatus::Pending && step.note.is_none())
            );
        }
    }

    #[test]
    fn test_build_keeps_previous_status_by_action() {
        let raw = serde_json::json!([
            { "step": 1, "action": "Read file", "tool": "read_file" },
            { "step": 2, "action": "Patch file", "tool": "apply_patch" }
        ]);
        let steps = raw.as_array().unwrap();
        let first = PlanState::build("T", steps, None).unwrap();
        assert_eq!(first.steps[0].status, StepStatus::Pending);

        let mut updated = first.clone();
        updated
            .apply_update(1, StepStatus::Done, Some("verified".to_string()))
            .unwrap();

        // Resent plan with identical fields: keep the existing status and note.
        let again = PlanState::build("T", steps, Some(&updated)).unwrap();
        assert_eq!(again.steps[0].status, StepStatus::Done);
        assert_eq!(again.steps[0].note.as_deref(), Some("verified"));
        // A step whose action changed is treated as a new step and reset to pending.
        let changed = serde_json::json!([
            { "step": 2, "action": "Rewrite file", "tool": "apply_patch" }
        ]);
        let rebuilt = PlanState::build("T", changed.as_array().unwrap(), Some(&updated)).unwrap();
        assert_eq!(rebuilt.steps[0].status, StepStatus::Pending);
    }

    #[test]
    fn test_build_resets_when_execution_fields_change() {
        // When replanning changes only execution attributes/reason, the old terminal state is no longer inherited: any field change is treated as a new step.
        let raw = serde_json::json!([{
            "step": 1, "action": "Read file", "tool": "read_file",
            "reason": "entry point", "delegate": true, "parallelizable": true
        }]);
        let steps = raw.as_array().unwrap();
        let mut first = PlanState::build("T", steps, None).unwrap();
        first.apply_update(1, StepStatus::Done, None).unwrap();

        let variants = [
            // Only delegate changed.
            serde_json::json!([{ "step": 1, "action": "Read file", "tool": "read_file",
                "reason": "entry point", "delegate": false, "parallelizable": true }]),
            // Only parallelizable changed.
            serde_json::json!([{ "step": 1, "action": "Read file", "tool": "read_file",
                "reason": "entry point", "delegate": true, "parallelizable": false }]),
            // Only reason changed.
            serde_json::json!([{ "step": 1, "action": "Read file", "tool": "read_file",
                "reason": "different motive", "delegate": true, "parallelizable": true }]),
            // Only the step number changed.
            serde_json::json!([{ "step": 2, "action": "Read file", "tool": "read_file",
                "reason": "entry point", "delegate": true, "parallelizable": true }]),
        ];
        for spec in variants {
            let rebuilt = PlanState::build("T", spec.as_array().unwrap(), Some(&first)).unwrap();
            assert_eq!(
                rebuilt.steps[0].status,
                StepStatus::Pending,
                "字段变化应回退 pending"
            );
        }
    }

    #[test]
    fn test_apply_update_transition_warnings() {
        let raw = serde_json::json!([{ "step": 1, "action": "A", "tool": "read_file" }]);
        let mut state = PlanState::build("T", raw.as_array().unwrap(), None).unwrap();

        // Normal advance pending -> done: no prompt.
        let t = state.apply_update(1, StepStatus::Done, None).unwrap();
        assert_eq!(t.from, StepStatus::Pending);
        assert_eq!(t.to, StepStatus::Done);
        assert!(t.warning.is_none());

        // Overwriting a terminal state done -> running (rework): prompt.
        let t = state.apply_update(1, StepStatus::Running, None).unwrap();
        assert!(t.warning.as_deref().unwrap().contains("step 1"));

        // running -> failed is the normal flow; failed -> done is a direct jump: prompt.
        let t = state.apply_update(1, StepStatus::Failed, None).unwrap();
        assert!(t.warning.is_none());
        let t = state.apply_update(1, StepStatus::Done, None).unwrap();
        assert!(t.warning.as_deref().unwrap().contains("failed"));

        // Re-submitting the same status: no prompt.
        let t = state.apply_update(1, StepStatus::Done, None).unwrap();
        assert!(t.warning.is_none());
    }

    #[test]
    fn omitted_step_defaults_to_array_position_and_invalid_explicit_step_is_rejected() {
        let raw = serde_json::json!([
            {"action": "Read file", "tool": "read_file"},
            {"step": 5, "action": "Keep explicit number", "tool": "read_file"},
            {"action": "Check result", "tool": "execute_command"}
        ]);
        let state = PlanState::build("Defaults", raw.as_array().unwrap(), None).unwrap();
        assert_eq!(
            state
                .steps
                .iter()
                .map(|step| step.step)
                .collect::<Vec<_>>(),
            vec![1, 5, 3]
        );

        let invalid = serde_json::json!([{"step": "2", "action": "Bad"}]);
        let err = PlanState::build("Bad", invalid.as_array().unwrap(), None).unwrap_err();
        assert!(err.contains("integer 'step'"), "{err}");
    }

    #[test]
    fn duplicate_step_numbers_are_rejected() {
        let default_collision = serde_json::json!([
            {"action": "Read file"},
            {"step": 1, "action": "Collide with default"}
        ]);
        let err = PlanState::build("Duplicate", default_collision.as_array().unwrap(), None)
            .unwrap_err();
        assert!(err.contains("Duplicate plan step number 1"), "{err}");

        let explicit_duplicate = serde_json::json!([
            {"step": 2, "action": "First"},
            {"step": 2, "action": "Second"}
        ]);
        let err = PlanState::build("Duplicate", explicit_duplicate.as_array().unwrap(), None)
            .unwrap_err();
        assert!(err.contains("Duplicate plan step number 2"), "{err}");
    }

    #[test]
    fn test_apply_update_errors() {
        let raw = serde_json::json!([{ "step": 1, "action": "A", "tool": "read_file" }]);
        let mut state = PlanState::build("T", raw.as_array().unwrap(), None).unwrap();
        assert!(
            state
                .apply_update(9, StepStatus::Done, None)
                .unwrap_err()
                .contains("not found")
        );
        assert!(state.apply_update(1, StepStatus::Done, None).is_ok());
    }
}
