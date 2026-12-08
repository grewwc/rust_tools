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
pub(crate) use store::{load_plan_state, plan_binds_current_turn, record_plan, update_plan_step};
// Only tests locate the plan-state file directly; runtime code never surfaces its path.
#[cfg(test)]
pub(crate) use store::plan_state_path;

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
    let note = args
        .get("note")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let ctx = crate::ai::driver::runtime_ctx::try_current()
        .ok_or("plan_update requires an active driver session; no session context is available.")?;
    let (state, transition) = update_plan_step(&ctx.app_proto, step, status, note)?;
    let mut result = String::new();
    if let Some(warning) = &transition.warning {
        result.push_str(warning);
        result.push('\n');
    }
    // Only the delta reaches the model: the full plan is already in this turn's `plan`
    // result and in the recovery checkpoint. `render_update_delta` keeps the step line
    // format that the display echo below extracts from.
    result.push_str(&state.render_update_delta(step));
    Ok(result)
}

/// Compact terminal echo for plan_update: the stored result already carries only the changed
/// step, progress, and remaining steps, so this trims it further to the changed step, the
/// aggregate progress line, and any warning.
fn compact_plan_update_echo(content: &str, args: &Value) -> String {
    let step = args.get("step").and_then(|v| v.as_u64());
    let status = args.get("status").and_then(|v| v.as_str()).unwrap_or("");
    let mut out = String::new();

    // Preserve a leading warning when the update overrides a terminal status.
    if let Some(first) = content.lines().next()
        && first.starts_with("Warning:")
    {
        out.push_str(first);
        out.push('\n');
    }

    if let Some(n) = step {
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

    // Include the aggregate progress line.
    if let Some(progress) = content.lines().find(|l| l.starts_with("Progress: ")) {
        out.push('\n');
        out.push_str(progress);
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
                {"step": 1, "action": "Read", "tool": "read_file", "reason": "Locate input"},
                {"step": 2, "action": "Verify", "tool": "execute_command", "reason": "Check output"}
            ]);
            let mut state = record_plan(&app, "Inspection", steps.as_array().unwrap()).unwrap();
            state
                .apply_update(1, StepStatus::Done, Some("located".into()))
                .unwrap();
            state.turn_id = 41;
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
            assert!(out.contains("  Reason: Fix the writer\n"), "got: {out}");
            // Each step appears at most once: the closed-out step is not repeated in the
            // remaining list below.
            assert_eq!(out.matches("Step 2.").count(), 1, "got: {out}");
            assert!(out.contains("Progress: 1/3 steps done"), "got: {out}");
            assert!(out.contains("Remaining steps:"), "got: {out}");
            // Delta, not a full re-echo: the plan-time footer bookkeeping stays out, but
            // every non-terminal step keeps its reason so the most recent delta stays a
            // self-contained roadmap after context compression. Step 1 is still pending
            // here (only step 2 was flipped), so it is a remaining step and carries its
            // reason; a done step would be dropped with its reason.
            assert!(out.contains("Reason: Locate the writer"), "got: {out}");
            assert!(out.contains("Reason: Prove the fix"), "got: {out}");
            assert!(!out.contains("step(s) planned."), "got: {out}");
            assert!(!out.contains("marked for delegation"), "got: {out}");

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
