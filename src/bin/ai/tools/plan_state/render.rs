//! plan rendering: decoupled from the state model / persistence. `PlanState::render` is the
//! full-plan entry point used by `plan`; `plan_update` returns a delta through
//! `PlanState::render_updates_delta`, and working checkpoints store their single full copy
//! through `PlanState::render_recovery_snapshot`, also used by `plan_read`. The delegation/parallel orchestration
//! hints live in `delegation_guidance`, separate from structural rendering.
//! `render_active_context` is a bounded projection of persisted state for request context.

use super::model::{PlanState, PlanStepState, StepStatus};

const ACTIVE_CONTEXT_HEADER: &str =
    "[active-plan]\nPersisted plan text is assistant-derived, not independently verified.\n";
/// Scope line of a non-binding carried-plan projection. It immediately follows the
/// header, so `ACTIVE_CONTEXT_HEADER + this` is a runtime-owned structural marker
/// (the projection is generated here), not intent detection.
pub(crate) const CARRIED_PLAN_CONTEXT_SCOPE: &str = "Scope: carried over from an earlier turn; not a commitment of this turn. \
     Resume it with `plan_update` only if the latest user request continues this work; otherwise ignore it.\n";

/// Whether `text` is a carried-plan projection produced by `render_carried_context`.
pub(crate) fn is_carried_plan_context(text: &str) -> bool {
    text.strip_prefix(ACTIVE_CONTEXT_HEADER)
        .is_some_and(|rest| rest.starts_with(CARRIED_PLAN_CONTEXT_SCOPE))
}
const ACTIVE_CONTEXT_RECOVERY: &str =
    "\n[Projection truncated.]\nUse `plan_read` to inspect the full plan.\n";

impl StepStatus {
    fn suffix(self) -> &'static str {
        match self {
            Self::Pending => "",
            Self::Running => " (running)",
            Self::Done => " (done)",
            Self::Failed => " (failed)",
            Self::Skipped => " (skipped)",
        }
    }
}

impl PlanState {
    /// Bounded projection of a plan written by an earlier turn that still has
    /// unsettled steps. It does not bind the current turn: the latest user request
    /// decides whether this work resumes. Keeps the `[active-plan]` header so the
    /// request-side pair replacement treats it like the full projection.
    pub(crate) fn render_carried_context(&self) -> String {
        format!(
            "{ACTIVE_CONTEXT_HEADER}{CARRIED_PLAN_CONTEXT_SCOPE}\
             Progress: {}.\nPlan: {}\nInspect without resuming with `plan_read`.\n",
            self.progress_line(),
            active_context_excerpt(&self.summary, 240),
        )
    }

    /// Projects persisted plan text and statuses without inferring task dependencies.
    /// Failed steps remain outstanding even though their status is terminal for transitions.
    /// The budget counts Unicode scalar values, including the explicit recovery footer.
    pub(crate) fn render_active_context(&self, max_chars: usize) -> String {
        let header_chars = ACTIVE_CONTEXT_HEADER.chars().count();
        let recovery_chars = ACTIVE_CONTEXT_RECOVERY.chars().count();
        // Pair replacement requires the complete marker, and plan text must retain
        // its provenance. Omit the projection if those plus recovery cannot fit.
        if max_chars < header_chars + recovery_chars {
            return String::new();
        }
        let pending = self
            .steps
            .iter()
            .filter(|s| s.status == StepStatus::Pending)
            .count();
        let mut output = format!(
            "{ACTIVE_CONTEXT_HEADER}Progress: {} pending={pending}.\n",
            self.progress_line(),
        );
        let outstanding = self.steps.iter().any(|s| {
            matches!(
                s.status,
                StepStatus::Pending | StepStatus::Running | StepStatus::Failed
            )
        });
        output.push_str(if outstanding {
            "State: outstanding work (running, pending, or failed).\n"
        } else {
            "State: no running, pending, or failed steps.\n"
        });
        // Gaps do not affect the status gate. Index them before ordinary prose
        // so done/skipped gaps survive bounded projection as well.
        let gaps = self
            .steps
            .iter()
            .filter(|step| step.explicit_gap().is_some())
            .collect::<Vec<_>>();
        if !gaps.is_empty() {
            output.push_str("Caller-reported gap index (not independently verified):");
            for step in &gaps {
                output.push_str(&format!(
                    " {}={};",
                    step.step,
                    active_context_status(step.status)
                ));
            }
            output.push('\n');
            // Reserve a complete identity/label for each gap before sharing the
            // remaining space among excerpts. The recovery footer covers budgets
            // too small even for the index, without silently dropping closed gaps.
            let prefixes = gaps
                .iter()
                .map(|step| {
                    format!(
                        "Step {} [{}] gap: ",
                        step.step,
                        active_context_status(step.status)
                    )
                })
                .collect::<Vec<_>>();
            let prefix_chars = prefixes
                .iter()
                .map(|prefix| prefix.chars().count() + 1)
                .sum::<usize>();
            let share = max_chars
                .saturating_sub(output.chars().count() + recovery_chars + prefix_chars)
                / gaps.len();
            for (step, prefix) in gaps.into_iter().zip(prefixes) {
                output.push_str(&prefix);
                output.push_str(&active_context_excerpt(
                    step.explicit_gap().unwrap(),
                    share.min(160),
                ));
                output.push('\n');
            }
        }
        output.push_str(&format!(
            "Plan: {}\n",
            active_context_excerpt(&self.summary, 320)
        ));

        // Keep stored step numbers and statuses visible before spending space on prose.
        // Running is the only recorded current-work signal; neither order nor delegation
        // metadata establishes a task ID or a dependency edge.
        output.push_str("Active step index:");
        for status in [StepStatus::Running, StepStatus::Failed, StepStatus::Pending] {
            for step in self.steps.iter().filter(|s| s.status == status) {
                output.push_str(&format!(
                    " {}={};",
                    step.step,
                    active_context_status(status)
                ));
            }
        }
        if !outstanding {
            output.push_str(" none");
        }
        output.push('\n');
        for status in [StepStatus::Running, StepStatus::Failed, StepStatus::Pending] {
            for step in self.steps.iter().filter(|s| s.status == status) {
                output.push_str(&format!(
                    "Step {} [{}]: {}\n",
                    step.step,
                    active_context_status(status),
                    active_context_excerpt(&step.action, 240),
                ));
                if let Some(note) = step.note.as_deref().filter(|s| !s.is_empty()) {
                    output.push_str(&format!("  Note: {}\n", active_context_excerpt(note, 200)));
                }
                if let Some(acceptance) = &step.acceptance {
                    output.push_str(&format!(
                        "  Acceptance: {}\n",
                        active_context_excerpt(acceptance, 160)
                    ));
                }
                if let Some(verification) = &step.verification {
                    output.push_str(&format!(
                        "  Caller-reported verification: {}\n",
                        active_context_excerpt(
                            &serde_json::to_string(verification)
                                .expect("serializable verification"),
                            320
                        )
                    ));
                }
                if !step.reason.is_empty() {
                    output.push_str(&format!(
                        "  Reason: {}\n",
                        active_context_excerpt(&step.reason, 160)
                    ));
                }
                output.push_str(&format!(
                    "  Tool: {}; delegate={}; parallelizable={}\n",
                    active_context_excerpt(&step.tool, 48),
                    step.delegate,
                    step.parallelizable,
                ));
            }
        }
        let footer = "Ellipses mark excerpts.\n";
        let footer_chars = footer.chars().count();
        if output.chars().count() + footer_chars <= max_chars {
            output.push_str(footer);
            return output;
        }
        let mut bounded = ACTIVE_CONTEXT_HEADER.to_string();
        bounded.push_str(&active_context_excerpt(
            &output[ACTIVE_CONTEXT_HEADER.len()..],
            max_chars - header_chars - recovery_chars,
        ));
        bounded.push_str(ACTIVE_CONTEXT_RECOVERY);
        bounded
    }

    /// Full plan output for `plan`; updates use render_updates_delta.
    ///
    /// `compact_plan_update_echo` in `mod.rs` extracts step/progress lines from
    /// this format. Keep its matching logic and
    /// `compact_echo_stays_in_sync_with_render_format` synchronized with layout changes.
    pub(crate) fn render(&self) -> String {
        let total = self.steps.len();
        let has_progress = self.has_progress();

        let mut formatted = String::new();
        if !self.summary.is_empty() {
            formatted.push_str(&format!("Plan: {}\n", self.summary));
            if has_progress {
                formatted.push_str(&format!("Progress: {}\n", self.progress_line()));
            }
            formatted.push('\n');
        } else if has_progress {
            formatted.push_str(&format!("Progress: {}\n\n", self.progress_line()));
        }

        formatted.push_str(&self.render_step_lines());

        formatted.push('\n');
        formatted.push_str(&format!("---\n{} step(s) planned.", total));
        // Only pending work awaits dispatch. A failed step needs a deliberate retry,
        // and a running step must not be spawned again.
        let pending = self
            .steps
            .iter()
            .filter(|s| s.status == StepStatus::Pending);
        if pending.clone().next().is_some() {
            let delegated = pending.clone().filter(|s| s.delegate).count();
            if delegated > 0 {
                formatted.push_str(&format!(" {} step(s) marked for delegation.", delegated));
            }
            let parallel = pending.clone().filter(|s| s.parallelizable).count();
            if parallel > 0 {
                formatted.push_str(&format!(" {} step(s) can run in parallel.", parallel));
            }
            let parallel_delegated = pending.filter(|s| s.parallelizable && s.delegate).count();
            formatted.push_str(&delegation_guidance(
                delegated,
                parallel_delegated,
                delegated - parallel_delegated,
            ));
        }
        formatted.push('\n');
        formatted.push_str(&render_metadata(self.steps.iter()));
        formatted
    }

    /// Previous reason-heavy format, retained only as a quantitative test fixture.
    ///
    /// Include progress, pending/running and failed steps with their reasons, and
    /// the changed step when it became done/skipped. Each step appears once, so the
    /// delta remains useful when earlier tool output leaves the context.
    /// Failed steps remain outstanding; older done/skipped steps and plan-time
    /// orchestration guidance are omitted.
    #[cfg(test)]
    pub(crate) fn render_update_delta(&self, step: u64) -> String {
        let mut formatted = String::new();
        if !self.summary.is_empty() {
            formatted.push_str(&format!("Plan: {}\n", self.summary));
        }
        // A step that just reached a completed/skipped state is listed nowhere else below, so it
        // gets an explicit line here: the model must still see which step closed out and why it
        // existed. A non-terminal changed step already appears in the remaining list and a
        // failed one in the failed list, so echoing either here would print the same step twice
        // in one result.
        if let Some(changed) = self.steps.iter().find(|candidate| {
            candidate.step == step
                && matches!(candidate.status, StepStatus::Done | StepStatus::Skipped)
        }) {
            formatted.push_str(&render_step_headline(changed));
            if !changed.reason.is_empty() {
                formatted.push_str(&format!("  Reason: {}\n", changed.reason));
            }
        }
        formatted.push_str(&format!("Progress: {}\n", self.progress_line()));
        // Failures persist in every later delta: the model must see outstanding work without
        // calling `plan_read` once the update that produced the failure scrolls out.
        let failed = self
            .steps
            .iter()
            .filter(|candidate| candidate.status == StepStatus::Failed)
            .collect::<Vec<_>>();
        if !failed.is_empty() {
            formatted.push_str("Failed steps:\n");
            formatted.push_str(&render_steps_with_reasons(failed));
        }
        let remaining = self
            .steps
            .iter()
            .filter(|candidate| !candidate.status.is_terminal())
            .collect::<Vec<_>>();
        if remaining.is_empty() {
            formatted.push_str("Remaining steps: none.\n");
        } else {
            formatted.push_str("Remaining steps:\n");
            formatted.push_str(&render_steps_with_reasons(remaining));
        }
        formatted
    }

    /// Compact updates omit repeated reasons, but retain every failure and explicit gap.
    pub(crate) fn render_updates_delta(
        &self,
        updates: &[super::model::PlanUpdate],
        batch: bool,
    ) -> String {
        let mut formatted = String::new();
        if !self.summary.is_empty() {
            formatted.push_str(&format!("Plan: {}\n", self.summary));
        }
        if batch {
            formatted.push_str(&format!("Batch update: {} steps.\n", updates.len()));
        }
        for step in self.steps.iter().filter(|step| {
            matches!(step.status, StepStatus::Done | StepStatus::Skipped)
                && (updates.iter().any(|update| update.step == step.step)
                    || step.explicit_gap().is_some())
        }) {
            formatted.push_str(&render_step_headline(step));
        }
        formatted.push_str(&format!("Progress: {}\n", self.progress_line()));
        let failed = self
            .steps
            .iter()
            .filter(|step| step.status == StepStatus::Failed)
            .collect::<Vec<_>>();
        if !failed.is_empty() {
            formatted.push_str("Failed steps:\n");
            for step in failed {
                formatted.push_str(&render_step_headline(step));
            }
        }
        let remaining = self
            .steps
            .iter()
            .filter(|step| !step.status.is_terminal())
            .collect::<Vec<_>>();
        if remaining.is_empty() {
            formatted.push_str("Remaining steps: none.\n");
        } else {
            formatted.push_str("Remaining steps:\n");
            for step in remaining {
                formatted.push_str(&render_step_headline(step));
            }
        }
        formatted.push_str(&render_metadata(self.steps.iter().filter(|step| {
            !matches!(step.status, StepStatus::Done | StepStatus::Skipped)
                || updates.iter().any(|update| update.step == step.step)
                || step.explicit_gap().is_some()
        })));
        formatted
    }

    /// Single full copy for recovery: progress and every step's status, note, reason,
    /// acceptance and caller-reported verification, including closed gaps.
    ///
    /// Checkpoints store this instead of keeping a step list *and* a second copy of the
    /// `plan` tool output, which described the same steps twice.
    pub(crate) fn render_recovery_snapshot(&self) -> String {
        let mut formatted = String::new();
        if !self.summary.is_empty() {
            formatted.push_str(&format!("Plan: {}\n", self.summary));
        }
        formatted.push_str(&format!("Progress: {}\n", self.progress_line()));
        formatted.push_str(&self.render_step_lines());
        formatted.push_str(&render_metadata(self.steps.iter()));
        formatted
    }

    /// Per-step lines used by the full render and the recovery snapshot: a headline plus an
    /// indented `Reason:` line when the step carries one.
    fn render_step_lines(&self) -> String {
        render_steps_with_reasons(&self.steps)
    }

    /// Aggregate progress copy for the current step counts, e.g. `2/5 steps done, 1 running, 1 failed.`
    fn progress_line(&self) -> String {
        progress_summary(
            self.done_count(),
            self.running_count(),
            self.failed_count(),
            self.skipped_count(),
            self.steps.len(),
        )
    }
}

/// JSON escapes keep metadata on one delimited line; its prose cannot become a
/// progress, group or step boundary in the surrounding text protocol.
fn render_metadata<'a>(steps: impl IntoIterator<Item = &'a PlanStepState>) -> String {
    let metadata = steps.into_iter().filter(|step| step.acceptance.is_some() || step.verification.is_some())
        .map(|step| serde_json::json!({"step": step.step, "acceptance": step.acceptance, "verification": step.verification}))
        .collect::<Vec<_>>();
    if metadata.is_empty() {
        String::new()
    } else {
        format!(
            "Plan metadata (caller-reported): {}\n",
            serde_json::to_string(&metadata).expect("serializable plan metadata")
        )
    }
}

fn active_context_status(status: StepStatus) -> &'static str {
    match status {
        StepStatus::Pending => "pending",
        StepStatus::Running => "running",
        StepStatus::Done => "done",
        StepStatus::Failed => "failed",
        StepStatus::Skipped => "skipped",
    }
}

fn active_context_excerpt(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut chars = text.chars();
    let mut output: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        output.pop();
        output.push('…');
    }
    output
}

/// Renders one or more steps as headline plus indented `Reason:` line, in order.
///
/// Shared by the full render, the recovery snapshot, and the update delta so all three keep
/// a single line format for steps that carry a reason.
fn render_steps_with_reasons<'a>(steps: impl IntoIterator<Item = &'a PlanStepState>) -> String {
    let mut rendered = String::new();
    for step in steps {
        rendered.push_str(&render_step_headline(step));
        if !step.reason.is_empty() {
            rendered.push_str(&format!("  Reason: {}\n", step.reason));
        }
    }
    rendered
}

/// Renders one step headline, e.g. `Step 2. [apply_patch] [delegate] Patch (running, note: xx)`.
///
/// Shared by the full render, the update delta, and the recovery snapshot so all three keep
/// a single line format. Parallel steps keep their `  || ` marker.
fn render_step_headline(step: &PlanStepState) -> String {
    let tags = if step.delegate { " [delegate]" } else { "" };
    let prefix = if step.parallelizable { "  || " } else { "" };
    format!(
        "{prefix}Step {}. [{}]{tags} {}{}\n",
        step.step,
        step.tool,
        step.action,
        render_status_suffix(step.status, step.note.as_deref()),
    )
}

/// Summarizes the progress copy: `2/5 steps done, 1 running, 1 failed.`
fn progress_summary(
    done: usize,
    running: usize,
    failed: usize,
    skipped: usize,
    total: usize,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if running > 0 {
        parts.push(format!("{running} running"));
    }
    if failed > 0 {
        parts.push(format!("{failed} failed"));
    }
    if skipped > 0 {
        parts.push(format!("{skipped} skipped"));
    }
    if parts.is_empty() {
        format!("{done}/{total} steps done.")
    } else {
        format!("{done}/{total} steps done, {}.", parts.join(", "))
    }
}

/// Render suffix for a step status plus an optional note: `(done)` / `(running, note: xx)` / empty string.
fn render_status_suffix(status: StepStatus, note: Option<&str>) -> String {
    let base = status.suffix();
    match note.filter(|n| !n.trim().is_empty()) {
        Some(n) if base.is_empty() => format!(" ({n})"),
        Some(n) => {
            // Merge the note into the same pair of parentheses: `(running, note: xx)`.
            let label = base.trim().trim_start_matches('(').trim_end_matches(')');
            format!(" ({label}, note: {n})")
        }
        None => base.to_string(),
    }
}

/// Delegation/parallel orchestration hint copy (operation suggestions visible to the model),
/// separate from structural plan rendering. Delegated steps get spawning and collection
/// advice; without delegation, the schema's net-benefit policy still governs.
fn delegation_guidance(
    delegated: usize,
    parallel_delegated: usize,
    serial_delegated: usize,
) -> String {
    if delegated == 0 {
        return format!(
            " Proceed to execute only if active skill delegation requirements are met; otherwise reconsider. {}",
            super::delegation_policy()
        );
    }
    let mut s = String::new();
    if parallel_delegated >= 2 {
        s.push_str(" Launch the parallel delegated steps concurrently via task_spawn, then collect with a single task_wait.");
    } else if parallel_delegated == 1 && serial_delegated == 0 {
        s.push_str(
            " Spawn the single delegated step via task_spawn, then collect it with task_wait.",
        );
    } else if parallel_delegated == 1 {
        s.push_str(" Spawn the single parallel delegated step via task_spawn while you run the serial ones, then collect it with task_wait.");
    }
    if serial_delegated > 0 {
        s.push_str(" Batch independent delegated steps in one task_spawn; spawn a dependent step only after its input exists, passing prior results in its prompt, and collect with task_wait when needed; never run dependent steps concurrently.");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carried_context_is_short_marked_and_distinct_from_binding_projection() {
        let raw = serde_json::json!([
            {"step": 1, "action": "Read the module", "tool": "read_file"},
            {"step": 2, "action": "Patch the bug", "tool": "apply_patch"}
        ]);
        let mut state = PlanState::build("Fix X", raw.as_array().unwrap(), None).unwrap();
        state.apply_update(1, StepStatus::Done, None).unwrap();
        let carried = state.render_carried_context();
        assert!(
            carried.starts_with("[active-plan]\n"),
            "pair replacement keys off this header"
        );
        assert!(is_carried_plan_context(&carried));
        assert!(carried.contains("Plan: Fix X"));
        assert!(
            !carried.contains("plan-state.json"),
            "carried context must not point at a file read"
        );
        assert!(
            !carried.contains("Patch the bug"),
            "carried context must not list steps"
        );
        assert!(carried.chars().count() < 800, "{}", carried.chars().count());
        assert!(!is_carried_plan_context(
            &state.render_active_context(4_096)
        ));
    }

    #[test]
    fn active_context_keeps_running_pending_and_failed_source_text() {
        let raw = serde_json::json!([
            {"step": 10, "action": "Already verified"},
            {"step": 20, "action": "Read task-old", "reason": "Check its evidence", "tool": "read_file"},
            {"step": 30, "action": "Run focused test"},
            {"step": 40, "action": "Prepare report"}
        ]);
        let mut state = PlanState::build("Source plan", raw.as_array().unwrap(), None).unwrap();
        state.apply_update(10, StepStatus::Done, None).unwrap();
        state.apply_update(20, StepStatus::Running, None).unwrap();
        state
            .apply_update(30, StepStatus::Failed, Some("fixture missing".into()))
            .unwrap();
        let out = state.render_active_context(4_000);
        assert!(out.contains("Plan: Source plan"));
        assert!(out.contains("20=running; 30=failed; 40=pending;"));
        assert!(out.contains("Step 20 [running]: Read task-old"));
        assert!(out.contains("Reason: Check its evidence"));
        assert!(out.contains("Note: fixture missing"));
        assert!(out.contains("1/4 steps done, 1 running, 1 failed."));
        assert!(!out.contains("Already verified"));
        assert!(!out.contains("depends_on"));
        assert_eq!(state.steps[2].status, StepStatus::Failed);
    }

    #[test]
    fn active_context_reports_finished_and_failed_plans_differently() {
        let raw = serde_json::json!([
            {"step": 1, "action": "Completed work"},
            {"step": 2, "action": "Optional work"}
        ]);
        let mut state = PlanState::build("Finished", raw.as_array().unwrap(), None).unwrap();
        state.apply_update(1, StepStatus::Done, None).unwrap();
        state.apply_update(2, StepStatus::Skipped, None).unwrap();
        let out = state.render_active_context(2_000);
        assert!(out.contains("no running, pending, or failed steps"));
        assert!(out.contains("1/2 steps done, 1 skipped."));
        assert!(out.contains("Active step index: none"));
        state
            .apply_update(2, StepStatus::Failed, Some("blocked".into()))
            .unwrap();
        let out = state.render_active_context(2_000);
        assert!(out.contains("State: outstanding work"));
        assert!(out.contains("Step 2 [failed]: Optional work"));
        assert!(out.contains("Note: blocked"));
    }

    #[test]
    fn active_context_is_unicode_bounded_even_at_zero_budget() {
        let raw = serde_json::json!([{
            "step": 18446744073709551615_u64,
            "action": "界🙂".repeat(10_000),
            "reason": "é".repeat(10_000),
            "tool": "工具".repeat(10_000)
        }]);
        let mut state =
            PlanState::build(&"計画".repeat(10_000), raw.as_array().unwrap(), None).unwrap();
        state
            .apply_update(u64::MAX, StepStatus::Failed, Some("理由".repeat(10_000)))
            .unwrap();
        let minimum =
            ACTIVE_CONTEXT_HEADER.chars().count() + ACTIVE_CONTEXT_RECOVERY.chars().count();
        for budget in (0..=512).chain([2_000, 4_096]) {
            let out = state.render_active_context(budget);
            assert!(out.chars().count() <= budget, "budget={budget}");
            if budget < minimum {
                assert!(out.is_empty(), "budget={budget}");
            } else {
                assert!(out.starts_with(ACTIVE_CONTEXT_HEADER), "budget={budget}");
                assert!(!out.contains("plan-state.json"), "budget={budget}");
            }
        }
        assert_eq!(
            state.render_active_context(minimum),
            format!("{ACTIVE_CONTEXT_HEADER}{ACTIVE_CONTEXT_RECOVERY}")
        );
        assert_eq!(
            state.render_active_context(minimum + 1),
            format!("{ACTIVE_CONTEXT_HEADER}…{ACTIVE_CONTEXT_RECOVERY}")
        );
        let utf8 = state.render_active_context(512);
        assert!(utf8.contains('計'));
        assert!(utf8.len() > utf8.chars().count());
        assert_eq!(active_context_excerpt("界🙂é", 2), "界…");
    }

    #[test]
    fn active_context_closed_unicode_gaps_keep_identity_or_recovery_and_full_metadata() {
        use super::super::model::{PlanVerification, VerificationStatus};

        let raw = (1..=20)
            .map(|step| {
                serde_json::json!({
                    "step": step, "action": format!("Inspect {step}: {}", "界🙂".repeat(200)),
                    "reason": "Check preserved evidence", "tool": "read_file",
                    "acceptance": format!("Criterion {step}: {}", "é".repeat(200))
                })
            })
            .collect::<Vec<_>>();
        let mut state = PlanState::build("Unicode gap recovery", &raw, None).unwrap();
        for (step, status) in [(1, StepStatus::Done), (2, StepStatus::Skipped)] {
            state
                .apply_update_with_verification(
                    step,
                    status,
                    None,
                    Some(PlanVerification {
                        status: VerificationStatus::Partial,
                        evidence: Some(format!("source-{step}.rs:9 {}", "証拠🙂".repeat(200))),
                        gap: Some(format!("Gap {step}: {}", "未確認🙂".repeat(200))),
                    }),
                )
                .unwrap();
        }
        let before = state.clone();
        let minimum =
            ACTIVE_CONTEXT_HEADER.chars().count() + ACTIVE_CONTEXT_RECOVERY.chars().count();
        for budget in (0..=512).chain([4_096]) {
            let out = state.render_active_context(budget);
            assert!(out.chars().count() <= budget, "budget={budget}");
            if budget < minimum {
                assert!(out.is_empty(), "budget={budget}");
                continue;
            }
            assert!(out.starts_with(ACTIVE_CONTEXT_HEADER), "budget={budget}");
            for (step, status) in [(1, "done"), (2, "skipped")] {
                let identity = format!("Step {step} [{status}] gap: Gap {step}:");
                assert!(
                    (out.contains("Caller-reported gap index (not independently verified):")
                        && out.contains(&identity))
                        || out.ends_with(ACTIVE_CONTEXT_RECOVERY),
                    "missing closed gap identity/provenance or recovery at budget={budget}: {out}"
                );
            }
        }
        let out = state.render_active_context(4_096);
        assert_eq!(out.chars().count(), 4_096);
        assert!(out.contains("1=done; 2=skipped;"), "{out}");
        assert!(out.contains("Step 1 [done] gap: Gap 1: 未確認🙂"), "{out}");
        assert!(
            out.contains("Step 2 [skipped] gap: Gap 2: 未確認🙂"),
            "{out}"
        );
        assert!(out.ends_with(ACTIVE_CONTEXT_RECOVERY));
        assert!(out.len() > out.chars().count());
        for full in [state.render(), state.render_recovery_snapshot()] {
            let metadata: serde_json::Value = serde_json::from_str(
                full.lines()
                    .find_map(|line| line.strip_prefix("Plan metadata (caller-reported): "))
                    .unwrap(),
            )
            .unwrap();
            for step in &state.steps[..2] {
                let entry = metadata
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|entry| entry["step"] == step.step)
                    .unwrap();
                assert_eq!(entry["acceptance"], serde_json::json!(step.acceptance));
                assert_eq!(entry["verification"], serde_json::json!(step.verification));
                assert!(full.contains(&format!("Step {}. [read_file]", step.step)));
            }
        }
        assert_eq!(state, before, "projections must not alter stored metadata");
    }

    #[test]
    fn active_context_default_budget_preserves_full_and_truncated_layout() {
        let raw = serde_json::json!([{"step": 1, "action": "Verify", "tool": "read_file"}]);
        let state = PlanState::build("Demo", raw.as_array().unwrap(), None).unwrap();
        assert_eq!(
            state.render_active_context(4_096),
            concat!(
                "[active-plan]\nPersisted plan text is assistant-derived, not independently verified.\n",
                "Progress: 0/1 steps done. pending=1.\n",
                "State: outstanding work (running, pending, or failed).\n",
                "Plan: Demo\nActive step index: 1=pending;\n",
                "Step 1 [pending]: Verify\n",
                "  Tool: read_file; delegate=false; parallelizable=false\n",
                "Ellipses mark excerpts.\n",
            )
        );
        let steps = (1..=20)
            .map(|step| serde_json::json!({"step": step, "action": "界🙂".repeat(200)}))
            .collect::<Vec<_>>();
        let state = PlanState::build("計画", &steps, None).unwrap();
        let full = state.render_active_context(usize::MAX);
        let mut expected =
            active_context_excerpt(&full, 4_096 - ACTIVE_CONTEXT_RECOVERY.chars().count());
        expected.push_str(ACTIVE_CONTEXT_RECOVERY);
        assert_eq!(state.render_active_context(4_096), expected);
        assert_eq!(expected.chars().count(), 4_096);
    }

    #[test]
    fn plan_delegation_footer_counts_only_steps_awaiting_dispatch() {
        let steps = (1..=5)
            .map(|n| {
                serde_json::json!({
                    "action": format!("Inspect {n}"), "delegate": true, "parallelizable": n != 3
                })
            })
            .collect::<Vec<_>>();
        let mut state = PlanState::build("Dispatch", &steps, None).unwrap();
        for (n, status) in [
            (1, StepStatus::Done),
            (2, StepStatus::Skipped),
            (4, StepStatus::Failed),
            (5, StepStatus::Running),
        ] {
            state.apply_update(n, status, None).unwrap();
        }
        let rendered = state.render();
        assert_eq!(rendered.matches("[delegate]").count(), 5);
        assert!(rendered.contains("5 step(s) planned. 1 step(s) marked for delegation."));
        assert!(!rendered.contains("can run in parallel"));
        assert!(!rendered.contains("concurrently via task_spawn"));
        state.apply_update(3, StepStatus::Done, None).unwrap();
        let rendered = state.render();
        assert!(!rendered.contains("task_spawn"));
        assert!(!rendered.contains("Proceed to execute"));
        assert!(rendered.contains("Inspect 4 (failed)"));
    }

    #[test]
    fn test_render_status_suffix_and_progress() {
        let raw = serde_json::json!([
            { "step": 1, "action": "Read", "tool": "read_file" },
            { "step": 2, "action": "Patch", "tool": "apply_patch" },
            { "step": 3, "action": "Check", "tool": "execute_command" }
        ]);
        let mut state = PlanState::build("Demo", raw.as_array().unwrap(), None).unwrap();
        let fresh = state.render();
        // Fresh plan: no progress line, no status suffixes.
        assert!(fresh.contains("Plan: Demo"));
        assert!(!fresh.contains("Progress:"));
        assert!(fresh.contains("3 step(s) planned."));

        state.apply_update(1, StepStatus::Done, None).unwrap();
        state
            .apply_update(2, StepStatus::Running, Some("on it".to_string()))
            .unwrap();
        state.apply_update(3, StepStatus::Failed, None).unwrap();
        let out = state.render();
        assert!(out.contains("Progress: 1/3 steps done, 1 running, 1 failed."));
        assert!(out.contains("Step 1. [read_file] Read (done)"));
        assert!(out.contains("Step 2. [apply_patch] Patch (running, note: on it)"));
        assert!(out.contains("Step 3. [execute_command] Check (failed)"));
    }

    #[test]
    fn test_render_update_delta_stays_a_delta() {
        let raw = serde_json::json!([
            { "step": 1, "action": "Read", "tool": "read_file", "reason": "Locate the writer" },
            { "step": 2, "action": "Patch", "tool": "apply_patch", "reason": "Fix the writer" },
            { "step": 3, "action": "Check", "tool": "execute_command", "reason": "Prove the fix" }
        ]);
        let mut state = PlanState::build("Demo", raw.as_array().unwrap(), None).unwrap();
        state.apply_update(1, StepStatus::Done, None).unwrap();
        state
            .apply_update(2, StepStatus::Running, Some("editing".to_string()))
            .unwrap();

        // A non-terminal flip needs no line of its own: the remaining list shows the step in
        // place, so the delta still prints it exactly once.
        let delta = state.render_update_delta(2);
        assert!(delta.starts_with("Plan: Demo\n"));
        assert!(delta.contains("Progress: 1/3 steps done, 1 running."));
        assert_eq!(delta.matches("Step 2.").count(), 1, "got: {delta}");

        let remaining = delta.split("Remaining steps:\n").nth(1).unwrap();
        assert!(remaining.contains("Step 2. [apply_patch] Patch (running, note: editing)"));
        assert!(remaining.contains("Step 3. [execute_command] Check"));
        // The completed step stays out of the remaining list.
        assert!(!remaining.contains("Step 1."));
        // Each delta carries reasons for work still ahead. Older completed steps'
        // reasons and the plan-time footer stay out.
        assert!(delta.contains("  Reason: Fix the writer\n"));
        assert!(!delta.contains("Reason: Locate the writer"));
        assert!(delta.contains("  Reason: Prove the fix\n"));
        assert!(!delta.contains("step(s) planned."));

        // A flip that closes a step out does give it an explicit line with its reason: terminal
        // steps are excluded from the remaining list, so this line is the only place where the
        // model can still see which step just finished and why it existed.
        let closed = state.render_update_delta(1);
        assert!(
            closed.contains("Step 1. [read_file] Read (done)\n  Reason: Locate the writer\n"),
            "got: {closed}"
        );
        assert_eq!(closed.matches("Step 1.").count(), 1, "got: {closed}");

        // A failure keeps its place in every later delta with its reason and note: it is work
        // still outstanding (retry, re-plan, or explicit skip), so it must not fall out of the
        // model's view while the rest of the plan is worked through.
        state
            .apply_update(3, StepStatus::Failed, Some("tests red".to_string()))
            .unwrap();
        let failure = state.render_update_delta(3);
        assert!(
            failure.contains(
                "Failed steps:\nStep 3. [execute_command] Check (failed, note: tests red)\n  Reason: Prove the fix\n"
            ),
            "got: {failure}"
        );
        assert_eq!(failure.matches("Step 3.").count(), 1, "got: {failure}");

        let later = state.render_update_delta(1);
        assert!(later.contains("Failed steps:\n"), "got: {later}");
        assert!(
            later.contains("Step 3. [execute_command] Check (failed, note: tests red)"),
            "got: {later}"
        );
        assert!(later.contains("  Reason: Prove the fix\n"), "got: {later}");
        assert_eq!(later.matches("Step 3.").count(), 1, "got: {later}");
    }

    #[test]
    fn test_render_update_delta_reports_a_finished_plan() {
        let raw = serde_json::json!([{ "step": 1, "action": "Read", "tool": "read_file" }]);
        let mut state = PlanState::build("Demo", raw.as_array().unwrap(), None).unwrap();
        state.apply_update(1, StepStatus::Done, None).unwrap();

        let delta = state.render_update_delta(1);
        assert!(delta.contains("Progress: 1/1 steps done."));
        assert!(delta.contains("Remaining steps: none."));
    }

    #[test]
    fn test_render_recovery_snapshot_keeps_one_full_copy() {
        let raw = serde_json::json!([
            { "step": 1, "action": "Read", "tool": "read_file", "reason": "Locate the writer" },
            { "step": 2, "action": "Patch", "tool": "apply_patch", "reason": "Fix the writer" }
        ]);
        let mut state = PlanState::build("Demo", raw.as_array().unwrap(), None).unwrap();
        state.apply_update(1, StepStatus::Done, None).unwrap();

        let snapshot = state.render_recovery_snapshot();
        assert!(snapshot.starts_with("Plan: Demo\nProgress: 1/2 steps done.\n"));
        assert!(
            snapshot.contains("Step 1. [read_file] Read (done)\n  Reason: Locate the writer\n")
        );
        assert!(snapshot.contains("Step 2. [apply_patch] Patch\n  Reason: Fix the writer\n"));
        // The recovery snapshot is the checkpoint's single copy of the plan: no second
        // description, no plan-time footer bookkeeping around the step list.
        assert_eq!(snapshot.matches("Step 1.").count(), 1);
        assert!(!snapshot.contains("step(s) planned."));
        assert!(!snapshot.contains("Progress: 0/2"));
    }
}
