pub(crate) mod command_tools;
mod common;
pub(in crate::ai) mod critical_premises;
#[path = "service/decision_receipts.rs"]
pub(in crate::ai) mod decision_receipts;
pub(crate) mod enable_tools;
mod knowledge_tools;
pub mod os_tools;
mod overflow_search;
mod patch_tools;
pub(crate) mod permissions;
mod phone_tools;
// `App` is `pub(in crate::ai)`, so the plan-state API stays at the same visibility; the
// driver reaches it through this path instead of duplicating plan persistence.
pub(in crate::ai) mod plan_state;
mod plan_tools;
mod rag_tools;
pub(crate) mod registry;
pub(crate) mod service;
pub(crate) mod session_distill_tools;
pub(crate) mod session_tools;
pub(crate) mod skill_tools;
pub(crate) mod storage;
pub(crate) mod task_tools;
mod text_grep_tools;
mod tree_tools;
mod web_tools;

#[cfg(test)]
pub use command_tools::validate_execute_command;

pub(crate) use patch_tools::{
    PATCH_TEXT_BLOCK_START, apply_patch_target_paths_from_args, apply_patch_target_paths_from_patch,
    split_unified_diff_by_file,
};
#[cfg(test)]
pub(crate) use registry::common::ToolReplayRegistration;
#[cfg(test)]
pub(crate) use registry::common::execute_tool_call;
pub(crate) use registry::common::execute_tool_call_with_args_streaming;
pub(crate) use registry::common::{
    deferred_eager_load_tool_summaries, get_tool_definitions_by_names, group_gates_hidden_tools,
    manifest_unknown_tool_names_warning, tool_allows_same_turn_replay, tool_defers_eager_load,
    tool_definitions_for_groups, tool_history_policy, tool_summaries_for_groups,
};
pub(crate) use registry::tool_groups::ToolGroup;
pub(crate) use registry::tool_metadata::tool_first_use_guidance;

/// Whether the driver injects this tool itself as part of the per-turn
/// control protocol. Such tools carry no manifest group because their
/// availability is runtime policy, not a manifest capability:
/// `request_user_input` is suppressed in goal mode, background turns, and
/// subagent turns, so a skill or agent manifest must not pin it.
pub(crate) fn is_driver_injected_control_tool(name: &str) -> bool {
    registry::tool_metadata::tool_groups(name).is_empty()
}

const BASELINE_TOOL_NAMES: &[&str] = &[
    "list_skills",
    "load_skill",
    "enable_tools",
    "read_file",
    "decision_receipt",
    "task_spawn",
    "task_retry",
    "task_wait",
    "task_status",
    "task_evidence_read",
    "task_integrate",
];

// Process-level allowlist needs to retain the full self-service capability above, but the manifest's resident schema only restores
// the real execution baseline; skill discovery, task orchestration, and knowledge tools are loaded on demand via `enable_tools`.
const EAGER_BASELINE_TOOL_NAMES: &[&str] = &["enable_tools", "read_file"];

pub(crate) fn baseline_tool_names() -> &'static [&'static str] {
    BASELINE_TOOL_NAMES
}

pub(crate) fn eager_baseline_tool_names() -> &'static [&'static str] {
    EAGER_BASELINE_TOOL_NAMES
}

/// Tool-entry default for the `search_overflow` `case_sensitive` flag.
///
/// The model-facing description in `tool_descriptions/search_overflow.json`
/// documents the same value, and the drift guard compares the two, so the
/// default and its documentation have to move together.
pub(crate) const SEARCH_OVERFLOW_CASE_SENSITIVE_DEFAULT: bool = false;

const SUBAGENT_ORCHESTRATION_TOOL_NAMES: &[&str] = &[
    "task_spawn",
    "task_retry",
    "task_wait",
    "task_status",
    "task_evidence_read",
    "task_integrate",
    "task_audit",
    "task_cancel",
    "manage_team",
    "run_agent_graph",
];

pub(crate) fn is_subagent_orchestration_tool_name(name: &str) -> bool {
    SUBAGENT_ORCHESTRATION_TOOL_NAMES.contains(&name)
}
