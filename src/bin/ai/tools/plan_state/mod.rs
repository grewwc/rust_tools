//! Plan step state machine split into model, store, and render layers.
//!
//! - `model`: pure `StepStatus` / `PlanState` data without I/O or rendering
//! - `store`: persistence with explicit `&App`, atomic writes, and shared asset paths
//! - `render`: user-facing output and delegation guidance
//!
//! This module also hosts the plan inspection/update entry points and public re-exports.

mod model;
mod render;
mod store;

pub(crate) use model::{PlanState, StepStatus};
pub(crate) use render::is_carried_plan_context;
pub(crate) use store::{load_plan_state, plan_binds_current_turn, record_plan};
// Only tests locate the plan-state file directly; runtime code never surfaces its path.
#[cfg(test)]
pub(crate) use store::{plan_state_path, update_plan_step};

use std::borrow::Cow;

use serde_json::Value;

/// The built-in plan schema owns the compact delegation threshold shared with
/// plan output. User metadata overrides remain tool-local.
pub(crate) fn delegation_policy() -> &'static str {
    static SCHEMA: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    let schema = SCHEMA.get_or_init(|| {
        serde_json::from_str(include_str!("../../tool_descriptions/plan.json"))
            .expect("valid built-in plan schema")
    });
    schema["parameters"]["properties"]["steps"]["items"]["properties"]["delegate"]["description"]
        .as_str()
        .and_then(|description| description.split_once('\n'))
        .map(|(_, policy)| policy)
        .expect("built-in delegate description has a field label followed by its policy")
}

use crate::ai::tools::common::{
    ToolDisplayConfig, ToolDisplayRegistration, ToolHistoryPolicy, ToolHistoryPolicyRegistration,
    ToolLossyCompressPolicy, ToolPrunePolicy, ToolRegistration, ToolSpec,
};

fn execute_plan_read(args: &Value) -> Result<String, String> {
    if !args.as_object().is_some_and(|object| object.is_empty()) {
        return Err("plan_read takes no parameters; use plan_update for status changes.".into());
    }
    let ctx = crate::ai::driver::runtime_ctx::try_current()
        .ok_or("plan_read requires an active driver session; no session context is available.")?;
    match load_plan_state(&ctx.app_proto)? {
        Some(state) => Ok(format!(
            "Read-only plan snapshot; inspection does not change its status or turn binding.\n{}",
            state.render_recovery_snapshot()
        )),
        None => Ok("No stored plan in this session.".into()),
    }
}

fn execute_plan_update(args: &Value) -> Result<String, String> {
    let (updates, batch) = parse_updates(args)?;
    let ctx = crate::ai::driver::runtime_ctx::try_current()
        .ok_or("plan_update requires an active driver session; no session context is available.")?;
    let (state, transitions) = store::update_plan_steps(&ctx.app_proto, &updates)?;
    let mut result = String::new();
    for transition in transitions {
        if let Some(warning) = transition.warning {
            result.push_str(&warning);
            result.push('\n');
        }
    }
    result.push_str(&state.render_updates_delta(&updates, batch));
    Ok(result)
}

fn parse_updates(args: &Value) -> Result<(Vec<model::PlanUpdate>, bool), String> {
    let normalized = omit_null_fields(args);
    let object = normalized
        .as_object()
        .ok_or("plan_update requires a JSON object.")?;
    let batch = object.contains_key("updates");
    let values = if batch {
        if ["step", "status", "note", "verification"]
            .iter()
            .any(|key| object.contains_key(*key))
        {
            return Err("Use exactly one single update or 'updates' batch, not both.".into());
        }
        let values = object
            .get("updates")
            .and_then(Value::as_array)
            .ok_or("'updates' must be an array.")?;
        if values.is_empty() || values.len() > 20 {
            return Err("'updates' must contain 1..20 items.".into());
        }
        values.iter().collect::<Vec<_>>()
    } else {
        vec![normalized.as_ref()]
    };
    let mut seen = rust_tools::commonw::FastSet::default();
    let mut updates = Vec::with_capacity(values.len());
    for value in values {
        if !value.is_object() {
            return Err("Each update must be a JSON object.".into());
        }
        let update = parse_update(value)?;
        if !seen.insert(update.step) {
            return Err(format!("Duplicate step {} in updates.", update.step));
        }
        updates.push(update);
    }
    Ok((updates, batch))
}

fn parse_update(args: &Value) -> Result<model::PlanUpdate, String> {
    let normalized = omit_null_fields(args);
    let args = normalized.as_ref();
    if args.get("updates").is_some() {
        return Err("Each batch item must be a single update, not a nested batch.".into());
    }
    let step = args
        .get("step")
        .and_then(|v| v.as_u64())
        .ok_or("Missing 'step' parameter: integer step number to update (see the active plan).")?;
    let status_name = args
        .get("status")
        .and_then(|v| v.as_str())
        .ok_or("Missing 'status' parameter: one of pending|running|done|failed|skipped.")?;
    let status = StepStatus::parse(status_name).ok_or_else(|| {
        format!(
            "Invalid status '{status_name}': expected one of {}.",
            StepStatus::ALL.join(", ")
        )
    })?;
    // Legacy null/omitted notes clear the previous note, just like empty strings.
    if args
        .get("note")
        .is_some_and(|value| !value.is_null() && !value.is_string())
    {
        return Err(format!(
            "Invalid note for step {step}: expected a string or null."
        ));
    }
    let note = args
        .get("note")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let verification = args.get("verification").map(|value| {
        serde_json::from_value::<model::PlanVerification>(value.clone())
            .map_err(|error| format!("Invalid verification for step {step}: {error}. Expected status unverified|partial|verified|not_applicable and optional evidence/gap strings."))
    }).transpose()?;
    Ok(model::PlanUpdate {
        step,
        status,
        note,
        verification,
    })
}

/// Null optional arguments mean the same as omitted ones. The central schema
/// gate removes nulls only from its validation copy, so service parsing must
/// normalize the original arguments before inspecting keys or deserializing.
fn omit_null_fields(args: &Value) -> Cow<'_, Value> {
    let Some(object) = args.as_object() else {
        return Cow::Borrowed(args);
    };
    if !object.values().any(|value| value.is_null()) {
        return Cow::Borrowed(args);
    }
    let mut normalized = object.clone();
    normalized.retain(|_, value| !value.is_null());
    Cow::Owned(Value::Object(normalized))
}

/// Terminal echo retains changed steps, progress, failures, explicit gaps and warnings.
/// Reasons and other metadata remain available in the read-only recovery snapshot.
fn compact_plan_update_echo(content: &str, args: &Value) -> String {
    let mut out = String::new();

    // Preserve a leading warning when the update overrides a terminal status.
    for warning in content
        .lines()
        .take_while(|line| line.starts_with("Warning:"))
    {
        out.push_str(warning);
        out.push('\n');
    }

    let values = args
        .get("updates")
        .and_then(Value::as_array)
        .map(|values| values.iter().collect::<Vec<_>>())
        .unwrap_or_else(|| vec![args]);
    if args.get("updates").is_some() {
        out.push_str(&format!("Batch update: {} steps.\n", values.len()));
    }
    for value in &values {
        if let Some(n) = value.get("step").and_then(Value::as_u64) {
            let status = value.get("status").and_then(Value::as_str).unwrap_or("");
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&format!("Step {n}"));
            if !status.is_empty() {
                out.push_str(&format!(" → {status}"));
            }
            // Include the updated rendered step with its tool, action, and note suffix.
            // Parallel steps start with `||`, which must be stripped after whitespace.
            let prefix = format!("Step {n}.");
            if let Some(line) = content.lines().find(|l| {
                let t = l.trim_start();
                let t = t.strip_prefix("||").map(str::trim_start).unwrap_or(t);
                t.starts_with(&prefix)
            }) {
                out.push('\n');
                out.push_str(line.trim());
            }
        } else {
            out.push_str("Plan updated.");
        }
    }

    // Include the aggregate progress line.
    if let Some(progress) = content.lines().find(|l| l.starts_with("Progress: ")) {
        out.push('\n');
        out.push_str(progress);
    }
    if let Some((_, failures)) = content.split_once("Failed steps:\n") {
        let failures = failures
            .split("Remaining steps:")
            .next()
            .unwrap_or(failures)
            .lines()
            .filter(|line| {
                let line = line
                    .trim_start()
                    .strip_prefix("||")
                    .map(str::trim_start)
                    .unwrap_or(line.trim_start());
                !values
                    .iter()
                    .filter_map(|value| value["step"].as_u64())
                    .any(|step| line.starts_with(&format!("Step {step}.")))
            })
            .collect::<Vec<_>>()
            .join("\n");
        if !failures.trim().is_empty() {
            out.push_str("\nFailed steps:\n");
            out.push_str(failures.trim());
        }
    }
    if let Some(line) = content
        .lines()
        .find_map(|line| line.strip_prefix("Plan metadata (caller-reported): "))
        && let Ok(Value::Array(metadata)) = serde_json::from_str::<Value>(line)
    {
        for entry in metadata {
            if let Some(gap) = entry["verification"]["gap"]
                .as_str()
                .filter(|gap| !gap.trim().is_empty())
            {
                out.push_str(&format!(
                    "\nStep {} caller-reported gap: {gap}",
                    entry["step"]
                ));
            }
        }
    }
    out
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "plan_read",
        description: "",
        execute: execute_plan_read,
    }
});
inventory::submit!(ToolDisplayRegistration {
    name: "plan_read",
    config: ToolDisplayConfig {
        print_args: false,
        print_result: true,
        emphasize_result: false,
        display: None,
        status_target: None,
    },
});

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "plan_update",
        description: "",
        execute: execute_plan_update,
    }
});
inventory::submit!(ToolDisplayRegistration {
    name: "plan_update",
    config: ToolDisplayConfig {
        print_args: false,
        print_result: true,
        emphasize_result: true,
        display: Some(compact_plan_update_echo),
        status_target: None,
    },
});
inventory::submit!(ToolHistoryPolicyRegistration {
    name: "plan_update",
    policy: ToolHistoryPolicy {
        lossy_compress: ToolLossyCompressPolicy::Allow,
        prune: ToolPrunePolicy::Never,
        counts_toward_precision_inline_budget: false,
    },
});

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(super) fn malformed_updates() -> Vec<Value> {
        let valid = json!({"step": 1, "status": "done"});
        let mut cases = vec![
            Value::Null,
            json!([]),
            json!({}),
            json!({"updates": []}),
            json!({"updates": null}),
            json!({"updates": {}}),
            json!({"updates": vec![valid.clone(); 21]}),
            json!({"updates": [valid.clone(), valid.clone()]}),
            json!({"updates": [valid.clone(), null]}),
            json!({"updates": [valid.clone(), {"step": 2}]}),
            json!({"updates": [valid.clone(), {"status": "done"}]}),
            json!({"updates": [valid.clone(), {"step": -1, "status": "done"}]}),
            json!({"updates": [valid.clone(), {"step": 2.5, "status": "done"}]}),
            json!({"updates": [valid.clone(), {"step": 2, "status": "bogus"}]}),
            json!({"updates": [valid.clone(), {"step": 2, "status": false}]}),
            json!({"updates": [valid.clone(), {"step": 2, "status": "done", "note": 42}]}),
            json!({"updates": [valid.clone(), {"step": 2, "status": "done", "updates": []}]}),
        ];
        for verification in [
            json!([]),
            json!({}),
            json!({"status": "done"}),
            json!({"status": 7}),
            json!({"status": "partial", "evidence": 7}),
            json!({"status": "verified", "gap": false}),
        ] {
            cases.push(json!({"updates": [valid.clone(), {"step": 2, "status": "done", "verification": verification}]}));
        }
        cases
    }

    #[test]
    fn plan_update_parsing_rejects_malformed_batches_and_keeps_legacy_notes() {
        for args in malformed_updates() {
            assert!(parse_updates(&args).is_err(), "accepted {args}");
        }
        for note in [
            None,
            Some(Value::Null),
            Some(json!("")),
            Some(json!(" \n ")),
        ] {
            let mut args = json!({"step": 1, "status": "done"});
            if let Some(note) = note {
                args["note"] = note;
            }
            let (updates, batch) = parse_updates(&args).unwrap();
            assert!(!batch);
            assert_eq!(updates[0].note, None);
        }
        let (updates, batch) =
            parse_updates(&json!({"step": 1, "status": "running", "note": "  working  "})).unwrap();
        assert!(!batch);
        assert_eq!(updates[0].note.as_deref(), Some("working"));
        for status in ["unverified", "partial", "verified", "not_applicable"] {
            let (updates, _) = parse_updates(
                &json!({"step": 1, "status": "done", "verification": {"status": status}}),
            )
            .unwrap();
            assert!(updates[0].verification.is_some());
        }
        let (updates, batch) = parse_updates(&json!({"updates": (1..=20).map(|step| json!({"step": step, "status": "pending"})).collect::<Vec<_>>()})).unwrap();
        assert!(batch);
        assert_eq!(updates.len(), 20);
    }

    #[test]
    fn plan_update_treats_null_optional_fields_as_omitted() {
        let (updates, batch) =
            parse_updates(&json!({"updates": null, "step": 1, "status": "done"})).unwrap();
        assert!(!batch);
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].step, 1);
        assert_eq!(updates[0].verification, None);

        // A null top-level field must not make a batch look like a mixed request.
        for field in ["step", "status", "note", "verification"] {
            let mut args = json!({"updates": [{"step": 1, "status": "done"}]});
            args[field] = Value::Null;
            let (updates, batch) = parse_updates(&args).unwrap();
            assert!(batch, "null {field} must be omitted");
            assert_eq!(updates.len(), 1);
        }

        let (updates, _) = parse_updates(&json!({
            "step": 1, "status": "done", "note": null, "verification": null
        }))
        .unwrap();
        assert_eq!(updates[0].note, None);
        assert_eq!(updates[0].verification, None);

        let (updates, _) = parse_updates(&json!({
            "updates": [
                {"step": 1, "status": "done", "verification": null},
                {"step": 2, "status": "pending", "updates": null}
            ]
        }))
        .unwrap();
        assert_eq!(updates.len(), 2);
        assert_eq!(updates[0].verification, None);
    }

    #[test]
    fn plan_read_entry_is_read_only_and_preserves_update_behavior() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::{McpClient, SharedMcpClient};
        use std::sync::{Arc, Mutex};
        use std::time::{SystemTime, UNIX_EPOCH};

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let base = std::env::temp_dir().join(format!(
            "plan-read-entry-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let _guard = TempDirGuard(base.clone());
        let mut app = crate::ai::middleware::test_util::test_app();
        app.session_history_file = base.join("session.sqlite");
        app.session_id = "plan-read-entry-test".into();
        let ctx = DriverContext::new(
            app.clone(),
            Arc::new(Mutex::new(McpClient::new())) as SharedMcpClient,
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        let definition =
            crate::ai::tools::tool_definitions_for_groups(&[crate::ai::tools::ToolGroup::Core])
                .into_iter()
                .find(|tool| tool.function.name == "plan_read")
                .expect("plan_read is registered and visible in core");
        assert_eq!(definition.function.parameters["properties"], json!({}));
        let read = inventory::iter::<ToolRegistration>
            .into_iter()
            .find(|tool| tool.spec.name == "plan_read")
            .unwrap()
            .spec
            .execute;

        DRIVER_CTX.sync_scope(ctx, || {
            let path = plan_state_path(&app);
            assert_eq!(read(&json!({})).unwrap(), "No stored plan in this session.");
            assert!(
                !path.parent().unwrap().exists(),
                "inspection creates no assets"
            );
            let steps = json!([
                {"step": 1, "action": "Read", "tool": "read_file", "reason": "Locate input", "acceptance": "Input located"},
                {"step": 2, "action": "Verify", "tool": "execute_command", "reason": "Check output", "acceptance": "Output checked"}
            ]);
            let mut state = record_plan(&app, "Inspection", steps.as_array().unwrap()).unwrap();
            state
                .apply_update_with_verification(1, StepStatus::Done, Some("located".into()), Some(model::PlanVerification {
                    status: model::VerificationStatus::Partial, evidence: Some("file.rs:9".into()), gap: Some("runtime pending".into()),
                }))
                .unwrap();
            state.turn_id = 41;
            state.apply_update_with_verification(2, StepStatus::Skipped, Some("no fixture".into()), Some(model::PlanVerification {
                status: model::VerificationStatus::NotApplicable, evidence: Some("fixture.rs:2".into()), gap: Some("fixture unavailable".into()),
            })).unwrap();
            store::save_plan_state(&app, &state).unwrap();
            assert!(!plan_binds_current_turn(&app, &state));
            let bytes = std::fs::read(&path).unwrap();
            let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
            for _ in 0..2 {
                let out = read(&json!({})).unwrap();
                assert!(out.contains("Read-only plan snapshot"), "{out}");
                assert!(out.contains("Progress: 1/2 steps done"), "{out}");
                assert!(
                    out.contains("Step 1. [read_file] Read (done, note: located)"),
                    "{out}"
                );
                assert!(out.contains("Reason: Check output"), "{out}");
                assert!(out.contains("Input located"), "{out}");
                assert!(out.contains("file.rs:9"), "{out}");
                assert!(out.contains("runtime pending"), "{out}");
                assert!(out.contains("Step 2. [execute_command] Verify (skipped, note: no fixture)"), "{out}");
                assert!(out.contains("Output checked"), "{out}");
                assert!(out.contains("fixture.rs:2"), "{out}");
                assert!(out.contains("fixture unavailable"), "{out}");
                assert!(out.contains("Plan metadata (caller-reported):"), "{out}");
                assert!(!out.contains("Proceed to execute"), "{out}");
            }
            assert!(read(&json!({"step": 2, "status": "done"})).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(
                std::fs::metadata(&path).unwrap().modified().unwrap(),
                modified
            );
            let unchanged = load_plan_state(&app).unwrap().unwrap();
            assert_eq!(unchanged.turn_id, 41);
            assert!(!plan_binds_current_turn(&app, &unchanged));

            execute_plan_update(&json!({"step": 2, "status": "done"})).unwrap();
            let updated = load_plan_state(&app).unwrap().unwrap();
            assert_eq!(updated.steps[1].status, StepStatus::Done);
            assert!(plan_binds_current_turn(&app, &updated));
            std::fs::write(&path, "invalid json").unwrap();
            assert!(read(&json!({})).unwrap_err().contains("is corrupt"));
        });
        assert!(
            read(&json!({}))
                .unwrap_err()
                .contains("active driver session")
        );
    }

    #[test]
    fn compact_echo_keeps_changed_step_and_progress() {
        let content = "\
Plan: verify compact echo
Step 1. [execute_command] Scaffold (done)
Step 2. [apply_patch] Implement (done, note: patched)
Step 3. [execute_command] Verify (pending)
Progress: 2/3 steps done, 1 pending.";
        let args = json!({"step": 2, "status": "done"});
        let out = compact_plan_update_echo(content, &args);
        assert!(out.contains("Step 2 → done"), "got: {out}");
        assert!(
            out.contains("Step 2. [apply_patch] Implement (done, note: patched)"),
            "got: {out}"
        );
        assert!(
            out.contains("Progress: 2/3 steps done, 1 pending."),
            "got: {out}"
        );
        // Unchanged steps are omitted from the compact echo.
        assert!(!out.contains("Step 1."), "got: {out}");
        assert!(!out.contains("Step 3."), "got: {out}");
    }

    #[test]
    fn compact_echo_preserves_warning() {
        let content = "Warning: step 1 was marked done, and is now running — this overrides a terminal status.\n\
Plan: demo
Step 1. [execute_command] A (running)
Step 2. [apply_patch] B (pending)
Progress: 0/2 steps done, 1 running, 1 pending.";
        let args = json!({"step": 1, "status": "running"});
        let out = compact_plan_update_echo(content, &args);
        assert!(out.starts_with("Warning:"), "got: {out}");
        assert!(out.contains("Step 1 → running"), "got: {out}");
    }

    #[test]
    fn compact_echo_preserves_batch_warnings_existing_failures_and_closed_gaps() {
        let raw = (1..=6).map(|step| json!({
            "step": step, "action": format!("Inspect {step}"), "reason": "Preserve source evidence",
            "tool": "read_file", "parallelizable": step == 3,
        })).collect::<Vec<_>>();
        let mut state = PlanState::build("Batch recovery", &raw, None).unwrap();
        let setup = json!({"updates": [
            {"step": 1, "status": "done"}, {"step": 2, "status": "skipped"},
            {"step": 3, "status": "failed", "note": "preexisting failure"},
            {"step": 4, "status": "done", "verification": {"status": "partial", "gap": "done runtime pending"}},
            {"step": 5, "status": "skipped", "verification": {"status": "not_applicable", "gap": "skipped fixture unavailable"}}
        ]});
        for update in parse_updates(&setup).unwrap().0 {
            state
                .apply_update_with_verification(
                    update.step,
                    update.status,
                    update.note,
                    update.verification,
                )
                .unwrap();
        }
        let args = json!({"updates": [
            {"step": 1, "status": "running", "note": "redo"},
            {"step": 2, "status": "failed", "note": "retry blocked"}
        ]});
        let (updates, batch) = parse_updates(&args).unwrap();
        let mut content = String::new();
        for update in &updates {
            let transition = state
                .apply_update_with_verification(
                    update.step,
                    update.status,
                    update.note.clone(),
                    update.verification.clone(),
                )
                .unwrap();
            content.push_str(&transition.warning.unwrap());
            content.push('\n');
        }
        content.push_str(&state.render_updates_delta(&updates, batch));
        let echo = compact_plan_update_echo(&content, &args);
        for output in [&content, &echo] {
            assert_eq!(
                output
                    .lines()
                    .take_while(|line| line.starts_with("Warning:"))
                    .count(),
                2,
                "{output}"
            );
            assert!(
                output.contains("Warning: step 1 was marked done"),
                "{output}"
            );
            assert!(
                output.contains("Warning: step 2 was marked skipped"),
                "{output}"
            );
            assert!(output.contains("Batch update: 2 steps."), "{output}");
            assert_eq!(output.matches("Progress:").count(), 1, "{output}");
            assert!(
                output.contains("Progress: 1/6 steps done, 1 running, 2 failed, 1 skipped."),
                "{output}"
            );
            assert_eq!(
                output
                    .matches("Step 2. [read_file] Inspect 2 (failed, note: retry blocked)")
                    .count(),
                1,
                "{output}"
            );
            assert_eq!(
                output
                    .matches("Step 3. [read_file] Inspect 3 (failed, note: preexisting failure)")
                    .count(),
                1,
                "{output}"
            );
            assert!(output.contains("done runtime pending"), "{output}");
            assert!(output.contains("skipped fixture unavailable"), "{output}");
            assert!(!output.contains("Reason:"), "{output}");
        }
        for step in 1..=6 {
            assert_eq!(
                content.matches(&format!("Step {step}.")).count(),
                1,
                "{content}"
            );
        }
        assert!(
            content.contains("Step 4. [read_file] Inspect 4 (done)"),
            "{content}"
        );
        assert!(
            content.contains("Step 5. [read_file] Inspect 5 (skipped)"),
            "{content}"
        );
        assert!(
            echo.contains("Step 4 caller-reported gap: done runtime pending"),
            "{echo}"
        );
        assert!(
            echo.contains("Step 5 caller-reported gap: skipped fixture unavailable"),
            "{echo}"
        );
    }

    #[test]
    fn plan_overhead_fixture_compares_two_legacy_calls_with_one_atomic_batch() {
        let raw = (1..=12).map(|step| json!({
            "step": step, "action": format!("Inspect module {step}"), "tool": "read_file",
            "reason": "Trace the input through configuration, state transitions, persistence and consumers before changing behavior; retain the evidence for recovery."
        })).collect::<Vec<_>>();
        let mut initial = PlanState::build("Trace a twelve-step change", &raw, None).unwrap();
        initial.apply_update(1, StepStatus::Running, None).unwrap();
        let (updates, batch) = parse_updates(&json!({"updates": [
            {"step": 1, "status": "done", "note": "source inspected"},
            {"step": 2, "status": "running", "note": "checking consumers"}
        ]}))
        .unwrap();
        let mut legacy = initial.clone();
        let mut legacy_chars = Vec::new();
        // The test-only legacy renderer retains the indexed single-update format.
        for update in &updates {
            let transition = legacy
                .apply_update(update.step, update.status, update.note.clone())
                .unwrap();
            assert_eq!(transition.warning, None);
            let output = legacy.render_update_delta(update.step);
            assert!(output.contains("Reason:"));
            legacy_chars.push(output.chars().count());
        }
        let mut atomic = initial;
        for update in &updates {
            atomic
                .apply_update_with_verification(
                    update.step,
                    update.status,
                    update.note.clone(),
                    update.verification.clone(),
                )
                .unwrap();
        }
        assert_eq!(legacy.steps, atomic.steps);
        let output = atomic.render_updates_delta(&updates, batch);
        assert!(!output.contains("Reason:"));
        assert_eq!(output.matches("Progress:").count(), 1);
        assert_eq!(legacy_chars.len(), 2);
        println!(
            "PLAN_OVERHEAD fixture=12_steps_handoff_1_done_2_running unit=Unicode_scalar_values legacy_calls=2 legacy_chars={legacy_chars:?} legacy_total={} atomic_calls=1 atomic_chars={}",
            legacy_chars.iter().sum::<usize>(),
            output.chars().count()
        );
    }

    /// Exercise the real renderer so format changes also require updating compact extraction.
    #[test]
    fn compact_echo_stays_in_sync_with_render_format() {
        let raw = serde_json::json!([
            { "step": 1, "action": "Read", "tool": "read_file" },
            { "step": 2, "action": "Patch", "tool": "apply_patch" },
            { "step": 3, "action": "Check", "tool": "execute_command", "parallelizable": true }
        ]);
        let mut state = PlanState::build("Demo", raw.as_array().unwrap(), None).unwrap();
        state.apply_update(1, StepStatus::Done, None).unwrap();
        state.apply_update(3, StepStatus::Done, None).unwrap();

        let rendered = state.render();
        let args = json!({"step": 3, "status": "done"});
        let out = compact_plan_update_echo(&rendered, &args);

        assert!(out.contains("Step 3 → done"), "got: {out}");
        // The parallel `||` prefix must not prevent extraction of the step line.
        assert!(
            out.contains("Step 3. [execute_command] Check (done)"),
            "got: {out}"
        );
        assert!(out.contains("Progress: "), "got: {out}");
    }

    /// End-to-end wiring of the `plan_update` entry: with a live driver context the entry
    /// must stay a delta (header, changed step, progress, remaining steps) instead of
    /// re-echoing the full plan, and the step-not-found path must keep its self-healing
    /// full-plan echo.
    #[test]
    fn plan_update_entry_returns_delta_and_self_healing_error() {
        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
        use crate::ai::mcp::{McpClient, SharedMcpClient};
        use std::sync::{Arc, Mutex};
        use std::time::{SystemTime, UNIX_EPOCH};

        // The drop guard cleans the temporary session dir even when an assertion panics.
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let base = std::env::temp_dir().join(format!(
            "plan-update-entry-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let _guard = TempDirGuard(base.clone());
        let mut app = crate::ai::middleware::test_util::test_app();
        // The plan-state path is derived from `session_history_file`, so keep it under the
        // temp dir and never let the shared `default.assets/` fallback leak between runs.
        app.session_history_file = base.join("session.sqlite");
        app.session_id = "plan-update-entry-test".to_string();

        let steps = json!([
            { "step": 1, "action": "Read", "tool": "read_file", "reason": "Locate the writer" },
            { "step": 2, "action": "Patch", "tool": "apply_patch", "reason": "Fix the writer" },
            { "step": 3, "action": "Verify", "tool": "execute_command", "reason": "Prove the fix" }
        ]);
        record_plan(&app, "Demo", steps.as_array().unwrap()).unwrap();

        let ctx = DriverContext::new(
            app.clone(),
            Arc::new(Mutex::new(McpClient::new())) as SharedMcpClient,
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );

        DRIVER_CTX.sync_scope(ctx, || {
            let out = execute_plan_update(&json!({"step": 2, "status": "done"})).unwrap();
            assert!(out.starts_with("Plan: Demo\n"), "got: {out}");
            assert!(
                out.contains("Step 2. [apply_patch] Patch (done)"),
                "got: {out}"
            );
            assert!(!out.contains("  Reason:"), "compact updates omit repeated reasons: {out}");
            // Each step appears at most once: the closed-out step is not repeated in the
            // remaining list below.
            assert_eq!(out.matches("Step 2.").count(), 1, "got: {out}");
            assert!(out.contains("Progress: 1/3 steps done"), "got: {out}");
            assert!(out.contains("Remaining steps:"), "got: {out}");
            // Compact deltas retain actions; full reasons are recovered by plan_read.
            assert!(out.contains("Step 1. [read_file] Read"), "got: {out}");
            assert!(out.contains("Step 3. [execute_command] Verify"), "got: {out}");
            let full = execute_plan_read(&json!({})).unwrap();
            assert!(full.contains("Reason: Fix the writer"), "got: {full}");
            assert!(full.contains("Reason: Locate the writer"), "got: {full}");
            assert!(full.contains("Reason: Prove the fix"), "got: {full}");
            assert!(!out.contains("step(s) planned."), "got: {out}");
            assert!(!out.contains("marked for delegation"), "got: {out}");

            let bytes = std::fs::read(plan_state_path(&app)).unwrap();
            for args in malformed_updates() {
                assert!(execute_plan_update(&args).is_err(), "accepted {args}");
                assert_eq!(std::fs::read(plan_state_path(&app)).unwrap(), bytes, "{args}");
            }

            let batch = execute_plan_update(&json!({"updates": [
                {"step": 1, "status": "done", "verification": {"status": "partial", "gap": "live check pending"}},
                {"step": 2, "status": "done", "note": "patched"},
                {"step": 3, "status": "skipped", "verification": {"status": "not_applicable", "gap": "fixture unavailable"}}
            ]})).unwrap();
            assert!(batch.contains("Batch update: 3 steps.\n"), "{batch}");
            assert_eq!(batch.matches("Progress:").count(), 1, "{batch}");
            assert!(batch.contains("Progress: 2/3 steps done, 1 skipped."), "{batch}");
            assert!(batch.contains("Remaining steps: none."), "{batch}");
            for step in 1..=3 { assert_eq!(batch.matches(&format!("Step {step}.")).count(), 1, "{batch}"); }
            assert!(batch.contains("live check pending"), "{batch}");
            assert!(batch.contains("fixture unavailable"), "{batch}");
            let warning = execute_plan_update(&json!({"updates": [
                {"step": 1, "status": "running"}, {"step": 3, "status": "failed", "note": "blocked"}
            ]})).unwrap();
            assert!(warning.contains("Warning: step 1 was marked done"), "{warning}");
            assert!(warning.contains("Warning: step 3 was marked skipped"), "{warning}");
            let saved = load_plan_state(&app).unwrap().unwrap();
            assert_eq!(saved.steps[0].verification, None);
            assert_eq!(saved.steps[2].verification, None);

            // A step number that is no longer in the plan still returns the full plan so the
            // model can recover the real numbering after context compression folded the
            // plan-creation turn away.
            let err = execute_plan_update(&json!({"step": 9, "status": "done"})).unwrap_err();
            assert!(err.contains("Step 9 not found"), "got: {err}");
            assert!(err.contains("Current plan:"), "got: {err}");
            assert!(
                err.contains("Step 3. [execute_command] Verify"),
                "got: {err}"
            );
        });
    }
}
