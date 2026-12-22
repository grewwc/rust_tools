use serde_json::Value;

use crate::ai::tools::common::ToolRegistration;
use crate::ai::tools::common::ToolSpec;
use crate::ai::tools::common::{ToolDisplayConfig, ToolDisplayRegistration};
use crate::ai::tools::common::{
    ToolHistoryPolicy, ToolHistoryPolicyRegistration, ToolLossyCompressPolicy, ToolPrunePolicy,
};

fn execute_plan(args: &Value) -> Result<String, String> {
    let steps = args["steps"]
        .as_array()
        .ok_or("Missing 'steps' array. Provide a JSON array of plan steps.")?;
    let summary = args["summary"].as_str().unwrap_or("");

    if steps.is_empty() {
        return Err("Plan must contain at least one step.".to_string());
    }

    let ctx = crate::ai::driver::runtime_ctx::try_current()
        .ok_or("Plan not saved: `plan` requires an active driver session.")?;
    let state = crate::ai::tools::plan_state::record_plan(&ctx.app_proto, summary, steps)
        .map_err(|error| format!("Plan not saved: {error}"))?;
    Ok(format!(
        "{}\nPlan state persists in the session assets (plan-state.json) and survives \
         context compression; use `plan_read` to inspect the stored plan without \
         changing it. `plan` only creates or replaces a plan — keep statuses current with \
         `plan_update`.\n",
        state.render()
    ))
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "plan",
        description: "",

        execute: execute_plan,
    }
});

// Plan output has high user-facing value, so show the result.
inventory::submit!(ToolDisplayRegistration {
    name: "plan",
    config: ToolDisplayConfig {
        print_args: false,
        print_result: true,
        emphasize_result: false,
        display: None,
        status_target: None,
    },
});

// The latest plan is the task-roadmap anchor and must remain complete. The recent
// tool-group retention window (`KEEP_RECENT_TOOL_GROUPS`) protects it from lossy
// compression. Superseded plans may be summarized, but model-directed pruning is
// still forbidden so the model cannot invalidate the roadmap on its own.
inventory::submit!(ToolHistoryPolicyRegistration {
    name: "plan",
    policy: ToolHistoryPolicy {
        lossy_compress: ToolLossyCompressPolicy::Allow,
        prune: ToolPrunePolicy::Never,
        counts_toward_precision_inline_budget: false,
    },
});

#[cfg(test)]
mod tests {
    use super::*;

    use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext};
    use crate::ai::mcp::McpClient;
    use crate::ai::types::App;
    use std::sync::{Arc, Mutex};

    fn with_plan_session<T>(f: impl FnOnce(&App) -> T) -> T {
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let root =
            TempDirGuard(std::env::temp_dir().join(format!("plan-tools-{}", uuid::Uuid::new_v4())));
        std::fs::create_dir(&root.0).unwrap();
        let mut app = crate::ai::middleware::test_util::test_app();
        app.session_history_file = root.0.join("session.sqlite");
        let ctx = DriverContext::new(
            app.clone(),
            Arc::new(Mutex::new(McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        DRIVER_CTX.sync_scope(ctx, || f(&app))
    }

    fn saved_plan(args: &Value) -> String {
        with_plan_session(|_| execute_plan(args).unwrap())
    }

    #[test]
    fn persisted_plan_card_fixture_matches_execute_plan_output() {
        let fixture: Value =
            serde_json::from_str(include_str!("../serve/fixtures/persisted_plan.json")).unwrap();
        assert_eq!(
            saved_plan(&fixture["args"]),
            fixture["output"].as_str().unwrap()
        );
    }

    #[test]
    fn plan_delegation_schema_requires_net_benefit() {
        let schema: Value = serde_json::from_str(include_str!("../tool_descriptions/plan.json"))
            .expect("valid built-in plan schema");
        let description = schema["parameters"]["properties"]["steps"]["items"]["properties"]
            ["delegate"]["description"]
            .as_str()
            .expect("delegate field guidance");
        assert!(description.contains("When no active skill requires delegation"));
        assert!(description.contains("distinct, bounded goal"));
        assert!(description.contains("benefit outweighs handoff overhead"));
        assert!(description.contains("net benefit is marginal or uncertain"));
        assert!(description.contains("unless an active skill requires delegation"));
        assert!(!description.contains("true for substantive bounded work"));
        assert!(
            description.chars().count() < 350,
            "compact field guidance: {description}"
        );
    }

    #[test]
    fn plan_delegation_zero_serial_reads_uses_schema_policy() {
        let schema: Value = serde_json::from_str(include_str!("../tool_descriptions/plan.json"))
            .expect("valid built-in plan schema");
        let description = schema["parameters"]["properties"]["steps"]["items"]["properties"]
            ["delegate"]["description"]
            .as_str()
            .expect("delegate field guidance");
        let policy = description
            .split_once('\n')
            .map_or(description, |(_, policy)| policy);
        let result = saved_plan(&serde_json::json!({
            "summary": "Serial shared discovery with uncertain handoff benefit",
            "steps": [
                {"step": 1, "action": "Read file A", "tool": "read_file", "delegate": false},
                {"step": 2, "action": "Read file B using A", "tool": "read_file", "delegate": false},
                {"step": 3, "action": "Check the result", "tool": "execute_command", "delegate": false}
            ]
        }));
        assert!(
            result.contains(policy),
            "zero-delegate output must use the schema policy: {result}"
        );
        assert!(result.contains("benefit outweighs handoff overhead"));
        assert!(result.contains("net benefit is marginal or uncertain"));
        assert!(result.contains("only if active skill delegation requirements are met"));
        let footer = result
            .split_once("step(s) planned.")
            .unwrap()
            .1
            .lines()
            .next()
            .unwrap();
        assert!(
            footer.chars().count() < 450,
            "compact zero-delegate footer: {footer}"
        );
        assert!(!result.contains("usually better delegated"));
        assert!(!result.contains("task_spawn"));
        assert!(!result.contains("[delegate]"));
    }

    #[test]
    fn test_plan_basic() {
        let args = serde_json::json!({
            "steps": [
                {
                    "step": 1,
                    "action": "Read src/main.rs to understand structure",
                    "reason": "Need to know entry point before making changes",
                    "tool": "read_file"
                },
                {
                    "step": 2,
                    "action": "Apply patch to fix the bug",
                    "reason": "Fix the identified issue",
                    "tool": "apply_patch"
                }
            ],
            "summary": "Fix bug in main.rs"
        });
        let result = saved_plan(&args);
        assert!(result.contains("Fix bug in main.rs"));
        assert!(result.contains("Step 1."));
        assert!(result.contains("Step 2."));
        assert!(result.contains("read_file"));
        assert!(result.contains("apply_patch"));
    }

    #[test]
    fn plan_schema_accepts_steps_without_explicit_step_numbers() {
        let schema: Value = serde_json::from_str(include_str!("../tool_descriptions/plan.json"))
            .expect("valid built-in plan schema");
        let validator =
            jsonschema::validator_for(&schema["parameters"]).expect("compile plan parameters");
        assert!(validator.is_valid(&serde_json::json!({
            "summary": "Omit redundant step numbers",
            "steps": [
                {"action": "Read file A", "tool": "read_file"},
                {"action": "Patch file A", "tool": "apply_patch"}
            ]
        })));
        let result = saved_plan(&serde_json::json!({
            "summary": "Omit redundant step numbers",
            "steps": [
                {"action": "Read file A", "tool": "read_file"},
                {"action": "Patch file A", "tool": "apply_patch"}
            ]
        }));
        assert!(result.contains("Step 1."), "{result}");
        assert!(result.contains("Step 2."), "{result}");
    }

    #[test]
    fn plan_schema_hides_redundant_step_field_and_keeps_legacy_step_tolerance() {
        let schema: Value = serde_json::from_str(include_str!("../tool_descriptions/plan.json"))
            .expect("valid built-in plan schema");
        let step_props = schema["parameters"]["properties"]["steps"]["items"]["properties"]
            .as_object()
            .expect("plan step properties");
        assert!(
            !step_props.contains_key("step"),
            "step numbers derive from array order and must not be published as a model-facing property"
        );
        assert!(
            step_props["parallelizable"]["description"]
                .as_str()
                .unwrap()
                .contains("no dependency on earlier steps")
        );
        let action_desc = step_props["action"]["description"]
            .as_str()
            .unwrap_or_default();
        assert!(
            action_desc.contains("not in a numeric step field"),
            "action description must redirect step text away from the removed numeric field: {action_desc}"
        );
        let steps_desc = schema["parameters"]["properties"]["steps"]["description"]
            .as_str()
            .unwrap_or_default();
        assert!(
            steps_desc.contains("do not add a numeric step field"),
            "steps description must document array-order numbering: {steps_desc}"
        );

        // Older callers that still send an explicit step number remain valid at both
        // schema validation and execution time.
        let legacy_args = serde_json::json!({
            "summary": "Legacy explicit numbering",
            "steps": [{"step": 3, "action": "Keep explicit numbering", "tool": "read_file"}]
        });
        let validator =
            jsonschema::validator_for(&schema["parameters"]).expect("compile plan parameters");
        assert!(validator.is_valid(&legacy_args));
        assert!(!validator.is_valid(&serde_json::json!({"steps": [{"step": 3}]})));
        let result = saved_plan(&legacy_args);
        assert!(result.contains("Step 3."), "{result}");
    }

    #[test]
    fn plan_requires_a_session_to_report_success() {
        let error =
            execute_plan(&serde_json::json!({"steps": [{"action": "Inspect"}]})).unwrap_err();
        assert!(error.starts_with("Plan not saved:"), "{error}");
    }

    #[test]
    fn test_plan_empty_steps() {
        let args = serde_json::json!({
            "steps": []
        });
        let result = execute_plan(&args);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("at least one step"));
    }

    #[test]
    fn test_plan_missing_steps() {
        let args = serde_json::json!({
            "summary": "no steps"
        });
        let result = execute_plan(&args);
        assert!(result.is_err());
    }

    #[test]
    fn test_plan_with_parallel_and_delegate() {
        let args = serde_json::json!({
            "summary": "Parallel fix across two modules",
            "steps": [
                {
                    "step": 1,
                    "action": "Fix module A",
                    "tool": "apply_patch",
                    "parallelizable": true,
                    "delegate": true
                },
                {
                    "step": 2,
                    "action": "Fix module B",
                    "tool": "apply_patch",
                    "parallelizable": true,
                    "delegate": true
                }
            ]
        });
        let result = saved_plan(&args);
        // Explicit parallelizable delegated steps should use concurrent task_spawn branches.
        assert!(result.contains("||"));
        assert!(result.contains("[delegate]"));
        assert!(result.contains("2 step(s) marked for delegation."));
        assert!(result.contains("2 step(s) can run in parallel."));
        assert!(result.contains("task_spawn"));
        assert!(!result.contains("Proceed to execute."));
    }

    #[test]
    fn test_plan_delegate_without_parallelizable_stays_serial() {
        // delegate=true without explicit parallelizable: the step is SERIAL — it must not
        // get the parallel prefix or parallel counting, and guidance keeps it out of
        // concurrent task_spawn branches: it is collected with task_wait once spawned.
        let args = serde_json::json!({
            "summary": "Delegate a single independent module fix",
            "steps": [
                {
                    "step": 1,
                    "action": "Fix module A",
                    "tool": "apply_patch",
                    "delegate": true
                }
            ]
        });
        let result = saved_plan(&args);
        assert!(!result.contains("||"));
        assert!(result.contains("[delegate]"));
        assert!(result.contains("1 step(s) marked for delegation."));
        assert!(!result.contains("can run in parallel."));
        // Serial delegated steps are spawned and then collected with task_wait.
        assert!(result.contains("task_spawn"));
        assert!(result.contains("task_wait"));
        assert!(
            result.contains("collect with task_wait when needed"),
            "{result}"
        );
        assert!(!result.contains("Proceed to execute."));
    }

    #[test]
    fn test_plan_no_delegate_no_parallel_advises_proceed_to_execute() {
        // Zero delegated steps: proceed only when active skill requirements are met;
        // ordinary-mode reconsideration still uses the net-benefit threshold.
        let args = serde_json::json!({
            "summary": "Sequential read then patch",
            "steps": [
                {
                    "step": 1,
                    "action": "Read file A",
                    "tool": "read_file"
                },
                {
                    "step": 2,
                    "action": "Patch file A",
                    "tool": "apply_patch"
                }
            ]
        });
        let result = saved_plan(&args);
        assert!(result.contains("Proceed to execute"));
        assert!(result.contains("reconsider"));
        assert!(!result.contains("task_spawn"));
        assert!(!result.contains("[delegate]"));
    }

    #[test]
    fn test_plan_multiple_parallel_delegates_advise_concurrent_task_spawn() {
        // Two delegated steps with explicit parallelizable: guidance recommends concurrent
        // task_spawn + a single task_wait.
        let args = serde_json::json!({
            "summary": "Two independent module fixes",
            "steps": [
                { "step": 1, "action": "Fix module A", "tool": "apply_patch", "delegate": true, "parallelizable": true },
                { "step": 2, "action": "Fix module B", "tool": "apply_patch", "delegate": true, "parallelizable": true }
            ]
        });
        let result = saved_plan(&args);
        assert!(result.contains("2 step(s) marked for delegation."));
        assert!(result.contains("concurrently via task_spawn"));
        assert!(result.contains("single task_wait"));
    }

    #[test]
    fn test_plan_multiple_serial_delegates_advise_sequential_task() {
        // Two delegated steps WITHOUT parallelizable are serial: independent ones batch into
        // one task_spawn, a dependent one is spawned only after the result it needs exists,
        // and they never run concurrently.
        let args = serde_json::json!({
            "summary": "Two dependent module fixes",
            "steps": [
                { "step": 1, "action": "Fix module A", "tool": "apply_patch", "delegate": true },
                { "step": 2, "action": "Fix module B", "tool": "apply_patch", "delegate": true }
            ]
        });
        let result = saved_plan(&args);
        assert!(result.contains("2 step(s) marked for delegation."));
        assert!(
            result.contains("spawn a dependent step only after its input exists"),
            "{result}"
        );
        assert!(result.contains("never run dependent steps concurrently"));
        assert!(!result.contains("can run in parallel."));
    }

    #[test]
    fn test_plan_mixed_parallel_and_serial_delegates() {
        // Mixed plans should recommend task_spawn for the parallel step and batch-then-wait
        // guidance for the serial step.
        let args = serde_json::json!({
            "summary": "One independent fix plus one dependent step",
            "steps": [
                { "step": 1, "action": "Fix module A", "tool": "apply_patch", "delegate": true, "parallelizable": true },
                { "step": 2, "action": "Fix module B", "tool": "apply_patch", "delegate": true }
            ]
        });
        let result = saved_plan(&args);
        assert!(result.contains("Spawn the single parallel delegated step via task_spawn"));
        assert!(
            result.contains("Batch independent delegated steps in one task_spawn"),
            "{result}"
        );
        assert!(result.contains("1 step(s) can run in parallel."));
        assert!(result.contains("2 step(s) marked for delegation."));
    }

    #[test]
    fn test_replan_echo_keeps_completed_steps_status() {
        use crate::ai::tools::plan_state::StepStatus;

        let args = serde_json::json!({
            "summary": "Sequential read then patch",
            "steps": [
                { "step": 1, "action": "Read file A", "tool": "read_file" },
                { "step": 2, "action": "Patch file A", "tool": "apply_patch" }
            ]
        });

        let result = with_plan_session(|app| {
            // A new plan starts with every step pending and no status suffix.
            let first = execute_plan(&args).unwrap();
            assert!(!first.contains("(done)"));
            assert!(!first.contains("Progress: 1/2 steps done."));
            // The persistence pointer routes step lookup to `plan_read`, never a direct
            // `read_file` of the session asset or `plan` (create/replace-only) as a view.
            assert!(
                first.contains("plan-state.json"),
                "new plan echo must point at the persisted state:\n{first}"
            );
            assert!(
                first.contains("use `plan_read` to inspect the stored plan without changing it"),
                "new plan echo must route step lookup to plan_read:\n{first}"
            );
            assert!(
                !first.contains("read it with read_file"),
                "new plan echo must not invite a direct read of the session asset:\n{first}"
            );
            assert!(
                !first.contains("re-view"),
                "plan echo must not suggest calling `plan` to view (it creates/replaces):\n{first}"
            );

            // Persist step 1 through the same load-mutate-save path as plan_update.
            crate::ai::tools::plan_state::update_plan_step(app, 1, StepStatus::Done, None).unwrap();

            // Replanning with the same arguments must preserve the completed suffix
            // and progress line while leaving the pending step suffix-free.
            let replan = execute_plan(&args).unwrap();
            assert!(
                replan.contains("Step 1. [read_file] Read file A (done)"),
                "completed step must keep (done) suffix in re-plan echo:\n{replan}"
            );
            assert!(
                replan.contains("Progress: 1/2 steps done."),
                "re-plan echo must show progress line:\n{replan}"
            );
            assert!(
                replan.contains("Step 2. [apply_patch] Patch file A\n"),
                "pending step must stay suffix-free in re-plan echo:\n{replan}"
            );
            replan
        });

        assert!(
            result.contains("(done)"),
            "re-plan echo must keep (done) for the completed step:\n{result}"
        );
    }
}
