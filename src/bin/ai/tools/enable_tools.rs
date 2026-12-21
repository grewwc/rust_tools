use std::sync::{LazyLock, RwLock};

use rust_tools::commonw::FastMap;
use rust_tools::cw::SkipSet;
use serde_json::Value;

use crate::ai::tools::common::{ToolRegistration, ToolSpec};
use crate::ai::tools::registry::tool_groups::ToolGroup;
use crate::ai::types::ToolDefinition;

type TurnIdentity = (String, usize);
type EnableOwner = (String, Option<usize>);

#[derive(Default)]
struct TurnEnableState {
    pending_enable: Vec<String>,
    pending_mcp_enable: Vec<String>,
    active_tool_names: Vec<String>,
    available_mcp_tools: Vec<ToolDefinition>,
    /// Whether active agent/skills declare a group that gates hidden tools.
    /// Set by driver turn setup to align hidden-tool catalog visibility.
    hidden_group_declared: bool,
}

#[derive(Default)]
struct ExplicitEnableState {
    tool_names: Vec<String>,
    tool_age: FastMap<String, u32>,
    /// A committed spawn keeps lifecycle schemas available across turn
    /// rebuilds and scheduler wakeups until task settlement or reset.
    task_spawn_succeeded: bool,
    /// Lifecycle names auto-mounted by the committed spawn. Cleanup removes
    /// only these; a name the user enabled explicitly stays resident.
    auto_task_lifecycle_names: Vec<String>,
}

/// active/catalog/pending are all turn-level state, avoiding overwrites or stolen consumption between concurrent agents.
/// Tools explicitly enabled in the foreground are kept per session to preserve cross-turn semantics; subagents bind to their
/// own independent turn and are cleaned up when it ends.
#[derive(Default)]
struct EnableState {
    turns: FastMap<TurnIdentity, TurnEnableState>,
    explicit: FastMap<EnableOwner, ExplicitEnableState>,
}

static STATE: LazyLock<RwLock<EnableState>> = LazyLock::new(|| RwLock::new(EnableState::default()));

const EXPLICIT_TOOL_DEMOTE_AGE: u32 = 4;

fn clear_turn_state(s: &mut EnableState, turn: &TurnIdentity, owner: &EnableOwner) {
    s.turns.remove(turn);
    if owner.1.is_some() {
        s.explicit.remove(owner);
    }
}

/// Binds enable_tools' turn-level state to the lifetime of the driver turn future.
/// Even if the turn errors early, is aborted, or unwinds, Drop cleans up the corresponding entries.
#[must_use = "guard 必须持有到 turn future 结束"]
pub(crate) struct EnableTurnStateGuard {
    turn: TurnIdentity,
    owner: EnableOwner,
}

impl EnableTurnStateGuard {
    pub(crate) fn enter() -> Self {
        let turn = current_turn_identity();
        let owner = current_enable_owner(&turn);
        Self { turn, owner }
    }
}

impl Drop for EnableTurnStateGuard {
    fn drop(&mut self) {
        if let Ok(mut s) = STATE.write() {
            clear_turn_state(&mut s, &self.turn, &self.owner);
        }
    }
}

fn subagent_may_enable_tool(name: &str) -> bool {
    crate::ai::driver::runtime_ctx::current_subagent_depth() == 0
        || !super::is_subagent_orchestration_tool_name(name)
}

/// Driver control tools remain injected by the driver. Agent-team tools can
/// be loaded dynamically only when their independent lazy-schema policy is on.
fn registration_may_be_dynamically_enabled(reg: &ToolRegistration) -> bool {
    let groups = crate::ai::tools::registry::tool_metadata::tool_groups(reg.spec.name);
    groups.contains(&ToolGroup::Builtin)
        && (!groups.contains(&ToolGroup::AgentTeam)
            || crate::ai::config::agent_team_optimizations().lazy_group_schemas())
}

/// Record whether the current turn's active agent/skills declare a group that
/// gates hidden tools (see `registry::common::group_gates_hidden_tools`). The
/// driver computes this from the same manifest source that decides the hidden
/// execution-primitive system-prompt catalog, so the `enable_tools` catalog
/// and that hint can never disagree.
pub(crate) fn set_hidden_group_declared(declared: bool) {
    let turn = current_turn_identity();
    if let Ok(mut s) = STATE.write() {
        s.turns.entry(turn).or_default().hidden_group_declared = declared;
    }
}

fn hidden_group_declared() -> bool {
    let turn = current_turn_identity();
    STATE
        .read()
        .ok()
        .and_then(|s| s.turns.get(&turn).map(|state| state.hidden_group_declared))
        .unwrap_or(false)
}

/// Whether a deferred heavy execution primitive may be enabled in the current
/// agent context. Hidden tools (spawn_process / spawn_daemon / shm_* / ...)
/// are only meaningful to agents that manage kernel processes, so for everyone
/// else they stay out of the catalog and are rejected by name; agents that
/// declare a hidden-gating group (see `group_gates_hidden_tools`) may enable
/// them. Core tools like apply_patch / read_file are never hidden, so they are
/// unaffected.
fn agent_may_enable_tool(name: &str) -> bool {
    !super::tool_defers_eager_load(name) || hidden_group_declared()
}

/// Whether a group name may be used as an `enable` shortcut (and appear in the
/// group-shortcut catalog line) for the current agent. Groups that gate hidden
/// tools (`group_gates_hidden_tools`) are privileged: for agents that never
/// declare one, the whole group is hidden — including any always-available
/// core members — so the catalog never advertises a system-level family the
/// agent cannot meaningfully load.
fn group_visible_to_agent(group: ToolGroup) -> bool {
    (group != ToolGroup::AgentTeam
        || (crate::ai::config::agent_team_optimizations().lazy_group_schemas()
            && crate::ai::driver::runtime_ctx::current_subagent_depth() == 0))
        && (!super::group_gates_hidden_tools(group) || hidden_group_declared())
}

fn current_turn_identity() -> TurnIdentity {
    crate::ai::driver::runtime_ctx::TURN_IDENTITY
        .try_with(Clone::clone)
        .unwrap_or_default()
}

fn current_enable_owner(turn: &TurnIdentity) -> EnableOwner {
    let is_subagent = crate::ai::driver::runtime_ctx::current_subagent_depth() > 0
        || crate::ai::driver::runtime_ctx::has_subagent_result_slot();
    (turn.0.clone(), is_subagent.then_some(turn.1))
}

pub(crate) fn set_active_tool_names(names: Vec<String>) {
    let turn = current_turn_identity();
    if let Ok(mut s) = STATE.write() {
        s.turns.entry(turn).or_default().active_tool_names = names;
    }
}

pub(crate) fn set_available_mcp_tools(tools: Vec<ToolDefinition>) {
    let turn = current_turn_identity();
    if let Ok(mut s) = STATE.write() {
        s.turns.entry(turn).or_default().available_mcp_tools = tools;
    }
}

pub(crate) fn explicit_enabled_tool_names() -> Vec<String> {
    let turn = current_turn_identity();
    let owner = current_enable_owner(&turn);
    STATE
        .read()
        .ok()
        .and_then(|s| s.explicit.get(&owner).map(|state| state.tool_names.clone()))
        .unwrap_or_default()
}

pub(crate) fn task_lifecycle_tools_mounted() -> bool {
    let turn = current_turn_identity();
    let owner = current_enable_owner(&turn);
    STATE
        .read()
        .ok()
        .and_then(|s| {
            s.explicit
                .get(&owner)
                .map(|state| state.task_spawn_succeeded)
        })
        .unwrap_or(false)
}

/// Publish only a committed spawn. Queuing schemas through the normal enable
/// path also handles iterations that reuse their existing skill-turn guard.
/// Lifecycle schemas are mounted regardless of the optional initial schema
/// deferral: the completion gate can require `task_integrate` once a task
/// exists, so the tool must exist even when the manifest only pinned
/// `task_spawn` or opted out of the deferred task-group expansion.
pub(crate) fn record_successful_task_spawn() {
    if crate::ai::driver::runtime_ctx::current_subagent_depth() != 0 {
        return;
    }
    let names = super::registry::common::task_lifecycle_tool_names();
    let turn = current_turn_identity();
    let owner = current_enable_owner(&turn);
    if let Ok(mut s) = STATE.write() {
        let explicit = s.explicit.entry(owner.clone()).or_default();
        explicit.task_spawn_succeeded = true;
        for name in &names {
            if !explicit.tool_names.contains(name) {
                explicit.tool_names.push(name.clone());
                explicit.auto_task_lifecycle_names.push(name.clone());
            }
            // A committed spawn is a fresh request to keep the lifecycle
            // schemas resident, so it also resets their idle counter.
            explicit.tool_age.insert(name.clone(), 0);
        }
        let state = s.turns.entry(turn).or_default();
        for name in &names {
            if !state.active_tool_names.contains(name) && !state.pending_enable.contains(name) {
                state.pending_enable.push(name.clone());
            }
        }
    }
}

pub(crate) fn task_lifecycle_schemas_deferred(auto_mount_lifecycle_tools: bool) -> bool {
    auto_mount_lifecycle_tools
        && crate::ai::driver::runtime_ctx::current_subagent_depth() == 0
        && !task_lifecycle_tools_mounted()
}

/// Drop the lifecycle schemas that were auto-mounted by `task_spawn` once the
/// session has no delivered-but-unintegrated evidence and no tracked task.
/// Names the user enabled explicitly are not in `auto_task_lifecycle_names`
/// and therefore stay resident.
fn clear_task_lifecycle_mount(session_id: &str) {
    let Ok(mut s) = STATE.write() else {
        return;
    };
    let Some(explicit) = s.explicit.get_mut(&(session_id.to_string(), None)) else {
        return;
    };
    let auto = std::mem::take(&mut explicit.auto_task_lifecycle_names);
    explicit.tool_names.retain(|name| !auto.contains(name));
    for name in &auto {
        explicit.tool_age.remove(name);
    }
    explicit.task_spawn_succeeded = false;
}

/// Reconcile the lifecycle mount after task evidence integration. Keep it
/// while any task is still tracked or any delivered evidence is unintegrated.
pub(crate) fn settle_task_lifecycle_mount() {
    let Some(context) = crate::ai::driver::runtime_ctx::try_current() else {
        return;
    };
    let history_file = context.app_proto.config.history_file.as_path();
    let session_id = context.app_proto.session_id.as_str();
    let pending = match crate::ai::history::read_unintegrated_task_evidence(history_file, session_id)
    {
        Ok(pending) => pending,
        // A ledger read failure must not hide tools for work that may remain.
        Err(_) => return,
    };
    if !pending.is_empty() {
        return;
    }
    if crate::ai::tools::task_tools::outstanding_task_count_for_current_owner(session_id)
        == Some(0)
    {
        clear_task_lifecycle_mount(session_id);
    }
}

/// Clear foreground explicit-enable state for this session so lifecycle resets drop
/// schemas retained across turns.
pub(crate) fn clear_explicitly_enabled_tools(session_id: &str) {
    if let Ok(mut s) = STATE.write() {
        s.explicit.remove(&(session_id.to_string(), None));
    }
}

/// Drop the subagent-orchestration tool family from a session's explicit
/// enables. `/reset` leaves the agent-team mode, and these tools must not stay
/// pinned in later requests just because an earlier turn enabled them: an
/// explicit enable survives across turns independently of the skill that first
/// made the tools useful.
pub(crate) fn clear_task_family_explicitly_enabled_tools(session_id: &str) {
    let mut family = group_members(ToolGroup::Task);
    family.extend(group_members(ToolGroup::AgentTeam));
    family.sort_unstable();
    family.dedup();
    if let Ok(mut s) = STATE.write()
        && let Some(explicit) = s.explicit.get_mut(&(session_id.to_string(), None))
    {
        explicit
            .tool_names
            .retain(|name| !family.iter().any(|family_name| family_name == name));
        explicit
            .tool_age
            .retain(|name, _| !family.iter().any(|family_name| family_name == name));
        explicit
            .auto_task_lifecycle_names
            .retain(|name| !family.iter().any(|family_name| family_name == name));
        explicit.task_spawn_succeeded = false;
    }
}

/// At turn end, reset the idle age of explicitly enabled tools used in that turn;
/// demote other names when their age reaches `EXPLICIT_TOOL_DEMOTE_AGE`.
/// Mounted task lifecycle schemas remain available until task settlement.
pub(crate) fn age_unused_explicit_tools<I, S>(used_in_turn: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let used: SkipSet<String> = used_in_turn
        .into_iter()
        .map(|s| s.as_ref().to_string())
        .collect();
    let turn = current_turn_identity();
    let owner = current_enable_owner(&turn);
    let Ok(mut s) = STATE.write() else {
        return;
    };
    if let Some(explicit) = s.explicit.get_mut(&owner) {
        let mut to_remove: Vec<String> = Vec::new();
        for name in &explicit.tool_names {
            // A committed spawn protects the entire lifecycle family.
            // Explicit ownership determines which schemas settlement removes.
            if explicit.task_spawn_succeeded && super::registry::common::is_task_lifecycle_tool(name)
            {
                continue;
            }
            if used.contains(name) {
                explicit.tool_age.insert(name.clone(), 0);
            } else {
                let entry = explicit.tool_age.entry(name.clone()).or_insert(0);
                *entry = entry.saturating_add(1);
                if *entry >= EXPLICIT_TOOL_DEMOTE_AGE {
                    to_remove.push(name.clone());
                }
            }
        }
        if !to_remove.is_empty() {
            explicit.tool_names.retain(|n| !to_remove.contains(n));
            for name in &to_remove {
                explicit.tool_age.remove(name);
            }
            explicit
                .auto_task_lifecycle_names
                .retain(|name| !to_remove.contains(name));
        }
    }
    clear_turn_state(&mut s, &turn, &owner);
}

fn mark_explicitly_enabled_tools(s: &mut EnableState, owner: EnableOwner, names: &[String]) {
    if names.is_empty() {
        return;
    }
    let explicit = s.explicit.entry(owner).or_default();
    for name in names {
        if !explicit.tool_names.contains(name) {
            explicit.tool_names.push(name.clone());
        }
        // A user-facing enable request takes ownership of a name that was
        // previously auto-mounted by `task_spawn`.
        explicit.auto_task_lifecycle_names.retain(|auto| auto != name);
        // A fresh enable request is an explicit request to keep the tool
        // resident, so it must reset the idle counter. Otherwise a tool that
        // was enabled earlier, aged while idle, and re-enabled can be demoted
        // at the end of this very turn.
        explicit.tool_age.insert(name.clone(), 0);
    }
}

#[cfg(test)]
pub(crate) fn set_explicit_enabled_tool_names(names: Vec<String>) {
    let turn = current_turn_identity();
    let owner = current_enable_owner(&turn);
    if let Ok(mut s) = STATE.write() {
        s.explicit.entry(owner).or_default().tool_names = names;
    }
}

#[cfg(test)]
pub(crate) fn with_agent_team_optimizations_for_test<R>(
    config: &str,
    run: impl FnOnce() -> R,
) -> R {
    let _guard = crate::ai::test_support::ENV_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    struct RestoreConfig {
        old_path: Option<std::ffi::OsString>,
        path: std::path::PathBuf,
    }
    impl Drop for RestoreConfig {
        fn drop(&mut self) {
            unsafe {
                match &self.old_path {
                    Some(path) => std::env::set_var("CONFIGW_PATH", path),
                    None => std::env::remove_var("CONFIGW_PATH"),
                }
            }
            crate::commonw::configw::refresh();
            let _ = std::fs::remove_file(&self.path);
        }
    }
    let path = std::env::temp_dir().join(format!(
        "agent-team-optimizations-{}.configw",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::write(&path, config).expect("write isolated optimization config");
    let _restore = RestoreConfig {
        old_path: std::env::var_os("CONFIGW_PATH"),
        path: path.clone(),
    };
    unsafe { std::env::set_var("CONFIGW_PATH", &path) };
    crate::commonw::configw::refresh();
    run()
}

pub(crate) fn drain_pending_mcp_names() -> Vec<String> {
    let turn = current_turn_identity();
    STATE
        .write()
        .ok()
        .and_then(|mut s| {
            s.turns
                .get_mut(&turn)
                .map(|state| std::mem::take(&mut state.pending_mcp_enable))
        })
        .unwrap_or_default()
}

pub(crate) fn drain_pending_enable() -> Vec<ToolDefinition> {
    let turn = current_turn_identity();
    let mut names: Vec<String> = match STATE.write() {
        Ok(mut s) => s
            .turns
            .get_mut(&turn)
            .map(|state| std::mem::take(&mut state.pending_enable))
            .unwrap_or_default(),
        Err(_) => return Vec::new(),
    };
    names.retain(|name| subagent_may_enable_tool(name) && agent_may_enable_tool(name));
    if names.is_empty() {
        return Vec::new();
    }
    let optimizations = crate::ai::config::agent_team_optimizations();
    let mut defs = Vec::new();
    for reg in inventory::iter::<ToolRegistration> {
        if registration_may_be_dynamically_enabled(reg) && names.iter().any(|n| n == reg.spec.name)
        {
            defs.push(ToolDefinition {
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionDefinition {
                    name: reg.spec.name.to_string(),
                    description: crate::ai::tools::registry::tool_metadata::tool_description(
                        reg.spec.name,
                        reg.spec.description,
                    ),
                    parameters: super::registry::common::tool_parameters_with_optimizations(
                        reg.spec.name,
                        optimizations.optimizations_enabled(),
                    ),
                },
            });
        }
    }
    if let Ok(mut s) = STATE.write() {
        let state = s.turns.entry(turn).or_default();
        for d in &defs {
            if !state.active_tool_names.contains(&d.function.name) {
                state.active_tool_names.push(d.function.name.clone());
            }
        }
    }
    defs
}

fn available_tools_not_active() -> Vec<(String, String)> {
    let turn = current_turn_identity();
    let (active, mcp_tools) = STATE
        .read()
        .ok()
        .and_then(|s| {
            s.turns.get(&turn).map(|state| {
                (
                    state.active_tool_names.clone(),
                    state.available_mcp_tools.clone(),
                )
            })
        })
        .unwrap_or_default();
    let mut result = Vec::new();
    for reg in inventory::iter::<ToolRegistration> {
        if registration_may_be_dynamically_enabled(reg)
            && subagent_may_enable_tool(reg.spec.name)
            && agent_may_enable_tool(reg.spec.name)
            && !active.iter().any(|a| a == reg.spec.name)
        {
            result.push((
                reg.spec.name.to_string(),
                crate::ai::tools::registry::tool_metadata::tool_description(
                    reg.spec.name,
                    reg.spec.description,
                ),
            ));
        }
    }
    for tool in mcp_tools {
        if !active.iter().any(|a| a == &tool.function.name) {
            result.push((tool.function.name, tool.function.description));
        }
    }
    result.sort_by(|a, b| a.0.cmp(&b.0));
    result.dedup_by(|a, b| a.0 == b.0);
    result
}

/// Members of `group` carrying the builtin enable-ability flag, in registration order.
/// Catalog counts and shortcut expansion share the `groups` metadata in
/// `tool_descriptions/<tool>.json`.
fn group_members(group: ToolGroup) -> Vec<String> {
    let mut members = Vec::new();
    for reg in inventory::iter::<ToolRegistration> {
        let tags = crate::ai::tools::registry::tool_metadata::tool_groups(reg.spec.name);
        if tags.contains(&ToolGroup::Builtin) && tags.contains(&group) {
            members.push(reg.spec.name.to_string());
        }
    }
    members
}

fn group_members_for_enable(group: ToolGroup) -> Vec<String> {
    let mut members = group_members(group);
    if task_lifecycle_schemas_deferred(
        crate::ai::config::agent_team_optimizations().auto_mount_lifecycle_tools(),
    ) {
        members.retain(|name| !super::registry::common::is_task_lifecycle_tool(name));
    }
    members
}

/// Whether a registered tool carries this exact name.
///
/// A name can be both a tool and a group shortcut; callers use this to notice
/// the collision instead of silently resolving only one meaning.
fn tool_is_registered(name: &str) -> bool {
    inventory::iter::<ToolRegistration>
        .into_iter()
        .any(|reg| reg.spec.name == name)
}

fn execute_enable_tools(args: &Value) -> Result<String, String> {
    let operation = args["operation"]
        .as_str()
        .ok_or("Missing 'operation' parameter")?;

    match operation {
        "list" => {
            let available = available_tools_not_active();
            if available.is_empty() {
                return Ok("All available tools are already loaded.".to_string());
            }
            let mut lines = Vec::with_capacity(available.len() + 1);
            lines.push(format!("{} additional tools available:", available.len()));
            let optimizations = crate::ai::config::agent_team_optimizations();
            let defer_lifecycle =
                task_lifecycle_schemas_deferred(optimizations.auto_mount_lifecycle_tools());
            for (name, desc) in available {
                let short = if desc.chars().count() > 80 {
                    desc.chars().take(80).collect::<String>()
                } else {
                    desc.to_string()
                };
                let loading = if super::registry::common::tool_has_lazy_group_schema(
                    &name,
                    optimizations.lazy_group_schemas(),
                ) {
                    " [load via enable_tools: agent_team or this tool name]"
                } else if defer_lifecycle && super::registry::common::is_task_lifecycle_tool(&name)
                {
                    " [auto-mounted after task_spawn succeeds; enable this name for existing task evidence]"
                } else {
                    ""
                };
                lines.push(format!("  - {}: {}{}", name, short, loading));
            }
            // Count group members separately from inactive-tool rows; enabling a shortcut
            // expands its members, then applies the context gates below.
            let mut group_counts: std::collections::BTreeMap<&str, usize> = Default::default();
            for reg in inventory::iter::<ToolRegistration> {
                if registration_may_be_dynamically_enabled(reg) {
                    for tag in crate::ai::tools::registry::tool_metadata::tool_groups(reg.spec.name)
                    {
                        if !tag.is_enable_ability_flag()
                            && group_visible_to_agent(*tag)
                            && !(defer_lifecycle
                                && super::registry::common::is_task_lifecycle_tool(reg.spec.name))
                        {
                            *group_counts.entry(tag.as_str()).or_insert(0) += 1;
                        }
                    }
                }
            }
            if !group_counts.is_empty() {
                let parts: Vec<String> = group_counts
                    .iter()
                    .map(|(group, count)| format!("{group}({count})"))
                    .collect();
                lines.push(format!(
                    "Group shortcuts (a group name may be passed to 'enable'): {}",
                    parts.join(", ")
                ));
                // A shortcut may also be a registered tool name. Name the collision so the model
                // knows enabling it resolves both the tool and the family, even if that tool is
                // already active.
                let collided: Vec<&str> = group_counts
                    .keys()
                    .copied()
                    .filter(|group| {
                        // Only advertise a collision this context can act on: the
                        // enumeration above is gated the same way, so naming a
                        // shortcut that 'enable' would reject (subagent context,
                        // hidden-group gate) only costs a wasted call.
                        tool_is_registered(group)
                            && subagent_may_enable_tool(group)
                            && agent_may_enable_tool(group)
                    })
                    .collect();
                if !collided.is_empty() {
                    lines.push(format!(
                        "Also registered tool names (enabling such a name loads the tool and expands the group): {}",
                        collided.join(", ")
                    ));
                }
            }
            Ok(lines.join("\n"))
        }
        "enable" => {
            let tool_names: Vec<String> = args["tools"]
                .as_array()
                .ok_or("'enable' requires a 'tools' array")?
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            if tool_names.is_empty() {
                return Err("'tools' array is empty".to_string());
            }
            // Group shortcuts: an entry that names a group expands to every
            // enable-able tool carrying that tag. `builtin` is the
            // enable-ability flag rather than a loadable unit and never
            // expands, so a single entry can never dump the whole catalog;
            // per-name enables stay the fine-grained path. A name that is both
            // a registered tool and a group resolves both ways:
            // answering a request for the family with "already active" for the
            // tool alone reads as "the family is unavailable", so the reply
            // names the collision and the expansion.
            let mut expanded_from_groups: Vec<(String, usize)> = Vec::new();
            let mut collided_names: Vec<String> = Vec::new();
            let mut resolved_names: Vec<String> = Vec::new();
            for entry in tool_names {
                let is_tool = tool_is_registered(&entry);
                let members: Vec<String> = ToolGroup::from_name(&entry)
                    .filter(|group| {
                        !group.is_enable_ability_flag() && group_visible_to_agent(*group)
                    })
                    .map(group_members_for_enable)
                    .unwrap_or_default();
                if is_tool {
                    resolved_names.push(entry.clone());
                }
                if members.is_empty() {
                    if !is_tool {
                        // Not a tool and not a known group: keep as-is so the
                        // existing unknown/MCP handling below reports it.
                        resolved_names.push(entry);
                    }
                    continue;
                }
                if is_tool {
                    collided_names.push(entry.clone());
                }
                expanded_from_groups.push((entry.clone(), members.len()));
                for member in members {
                    if !resolved_names.contains(&member) {
                        resolved_names.push(member);
                    }
                }
            }
            let tool_names = resolved_names;
            let blocked_in_subagent: Vec<String> = tool_names
                .iter()
                .filter(|name| !subagent_may_enable_tool(name))
                .cloned()
                .collect();
            let blocked_for_agent: Vec<String> = tool_names
                .iter()
                .filter(|name| !agent_may_enable_tool(name))
                .cloned()
                .collect();
            // Read active/known_mcp and write pending_enable/pending_mcp_enable
            // plus mark_explicitly_enabled inside a single write lock: building
            // the reply across several lock acquisitions can interleave with
            // another turn's state and splice mismatched halves together.
            let mut known_builtin: Vec<&str> = Vec::new();
            for reg in inventory::iter::<ToolRegistration> {
                if registration_may_be_dynamically_enabled(reg) {
                    known_builtin.push(reg.spec.name);
                }
            }
            let mut s = match STATE.write() {
                Ok(g) => g,
                Err(_) => return Err("enable_tools state poisoned".to_string()),
            };
            let turn = current_turn_identity();
            let owner = current_enable_owner(&turn);
            let state = s.turns.entry(turn.clone()).or_default();
            let active = state.active_tool_names.clone();
            let known_mcp: Vec<String> = state
                .available_mcp_tools
                .iter()
                .map(|t| t.function.name.clone())
                .collect();
            let already: Vec<String> = tool_names
                .iter()
                .filter(|n| active.iter().any(|a| a == n.as_str()))
                .cloned()
                .collect();
            let unknown: Vec<String> = tool_names
                .iter()
                .filter(|n| {
                    !blocked_in_subagent.iter().any(|blocked| blocked == *n)
                        && !blocked_for_agent.iter().any(|blocked| blocked == *n)
                        && !known_builtin.iter().any(|k| k == n)
                        && !known_mcp.iter().any(|k| k == n.as_str())
                })
                .cloned()
                .collect();
            let explicitly_requested: Vec<String> = tool_names
                .iter()
                .filter(|n| !unknown.iter().any(|u| u == *n))
                .filter(|n| !blocked_in_subagent.iter().any(|blocked| blocked == *n))
                .filter(|n| !blocked_for_agent.iter().any(|blocked| blocked == *n))
                .cloned()
                .collect();
            let to_enable: Vec<String> = tool_names
                .into_iter()
                .filter(|n| !active.iter().any(|a| a == n.as_str()))
                .filter(|n| !blocked_in_subagent.iter().any(|blocked| blocked == n))
                .filter(|n| !blocked_for_agent.iter().any(|blocked| blocked == n))
                .filter(|n| {
                    known_builtin.iter().any(|k| k == n)
                        || known_mcp.iter().any(|k| k == n.as_str())
                })
                .collect();
            let (mcp_names, builtin_names): (Vec<String>, Vec<String>) = to_enable
                .iter()
                .cloned()
                .partition(|n| n.starts_with("mcp_"));
            for name in &builtin_names {
                if !state.pending_enable.contains(name) {
                    state.pending_enable.push(name.clone());
                }
            }
            for name in &mcp_names {
                if !state.pending_mcp_enable.contains(name) {
                    state.pending_mcp_enable.push(name.clone());
                }
            }
            mark_explicitly_enabled_tools(&mut s, owner, &explicitly_requested);
            drop(s);
            let mut msg = Vec::new();
            if !collided_names.is_empty() {
                msg.push(format!(
                    "Name is both a tool and a group shortcut (resolved both ways): {}",
                    collided_names.join(", ")
                ));
            }
            if !to_enable.is_empty() {
                msg.push(format!(
                    "Enabled {} tool(s): {}. They will be available in your next call.",
                    to_enable.len(),
                    to_enable.join(", ")
                ));
            }
            if !expanded_from_groups.is_empty() {
                let parts: Vec<String> = expanded_from_groups
                    .iter()
                    .map(|(group, count)| format!("{group} ({count} tools)"))
                    .collect();
                msg.push(format!("Expanded group shortcut(s): {}", parts.join(", ")));
            }
            if !already.is_empty() {
                msg.push(format!(
                    "Already active (already in this turn's tool set, call it directly): {}",
                    already.join(", ")
                ));
            }
            if !unknown.is_empty() {
                msg.push(format!("Unknown tools (ignored): {}", unknown.join(", ")));
            }
            if !blocked_in_subagent.is_empty() {
                msg.push(format!(
                    "Unavailable in subagent context (ignored): {}",
                    blocked_in_subagent.join(", ")
                ));
            }
            if !blocked_for_agent.is_empty() {
                msg.push(format!(
                    "Unavailable for the current agent (ignored): {}",
                    blocked_for_agent.join(", ")
                ));
            }
            Ok(msg.join("\n"))
        }
        other => Err(format!(
            "Unknown operation '{}'. Use 'list' or 'enable'.",
            other
        )),
    }
}

inventory::submit!(ToolRegistration {
    spec: ToolSpec {
        name: "enable_tools",
        description: "",

        execute: execute_enable_tools,
    }
});

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::ai::types::FunctionDefinition;

    fn reset_state_for_tests() {
        if let Ok(mut s) = STATE.write() {
            *s = EnableState::default();
        }
    }

    fn tool(name: &str) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: name.to_string(),
                description: format!("{name} description"),
                parameters: json!({"type": "object"}),
            },
        }
    }

    #[test]
    fn agent_team_lazy_enable_catalog_and_depth_guards() {
        with_agent_team_optimizations_for_test(
            "ai.agent_team.optimizations_enabled = true\nai.agent_team.lazy_group_schemas = true\n",
            || {
                let session = format!("lazy-team-{}", uuid::Uuid::new_v4().simple());
                crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(
                    (session.clone(), 1),
                    || {
                        let _guard = EnableTurnStateGuard::enter();
                        set_active_tool_names(vec!["enable_tools".to_string()]);
                        let listed = execute_enable_tools(&json!({"operation": "list"})).unwrap();
                        assert!(listed.contains("agent_team(2)"), "{listed}");
                        for name in ["manage_team", "run_agent_graph"] {
                            let row = listed
                                .lines()
                                .find(|line| line.starts_with(&format!("  - {name}:")))
                                .unwrap();
                            assert!(
                                row.contains("load via enable_tools: agent_team or this tool name"),
                                "{row}"
                            );
                            assert!(!super::super::tool_defers_eager_load(name));
                        }
                        assert!(!super::super::group_gates_hidden_tools(
                            ToolGroup::AgentTeam
                        ));
                        assert!(!listed.contains("executor("));
                        let enabled = execute_enable_tools(
                            &json!({"operation": "enable", "tools": ["agent_team"]}),
                        )
                        .unwrap();
                        assert!(enabled.contains("Enabled 2 tool(s)"), "{enabled}");
                        let defs = drain_pending_enable();
                        assert_eq!(defs.len(), 2);
                        let registered = super::super::get_tool_definitions_by_names(&[
                            "manage_team".to_string(),
                            "run_agent_graph".to_string(),
                        ]);
                        for def in &defs {
                            let original = registered
                                .iter()
                                .find(|tool| tool.function.name == def.function.name)
                                .unwrap();
                            assert_eq!(
                                serde_json::to_value(def).unwrap(),
                                serde_json::to_value(original).unwrap()
                            );
                        }
                    },
                );
                crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(
                    (session.clone(), 2),
                    || {
                        assert_eq!(explicit_enabled_tool_names().len(), 2);
                        let _guard = EnableTurnStateGuard::enter();
                        set_active_tool_names(vec!["enable_tools".to_string()]);
                        let enabled = execute_enable_tools(
                            &json!({"operation": "enable", "tools": ["manage_team"]}),
                        )
                        .unwrap();
                        assert!(
                            enabled.contains("Enabled 1 tool(s): manage_team"),
                            "{enabled}"
                        );
                        assert_eq!(drain_pending_enable().len(), 1);
                        clear_explicitly_enabled_tools(&session);
                    },
                );
                crate::ai::driver::runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
                    crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope((session, 3), || {
                        let _guard = EnableTurnStateGuard::enter();
                        set_active_tool_names(vec!["enable_tools".to_string()]);
                        let listed = execute_enable_tools(&json!({"operation": "list"})).unwrap();
                        assert!(!listed.contains("agent_team("), "{listed}");
                        assert!(!listed.contains("  - manage_team:"), "{listed}");
                        let enabled = execute_enable_tools(&json!({"operation": "enable", "tools": ["agent_team", "manage_team", "run_agent_graph"]})).unwrap();
                        assert!(enabled.contains("Unavailable in subagent context"), "{enabled}");
                        assert!(drain_pending_enable().is_empty());
                        assert!(explicit_enabled_tool_names().is_empty());
                    });
                });
            },
        );
    }

    #[test]
    fn task_lifecycle_auto_mount_keeps_explicit_evidence_loading() {
        with_agent_team_optimizations_for_test(
            "ai.agent_team.optimizations_enabled = true\nai.agent_team.auto_mount_lifecycle_tools = true\n",
            || {
                let session = format!("auto-mount-{}", uuid::Uuid::new_v4().simple());
                crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(
                    (session.clone(), 1),
                    || {
                        let _guard = EnableTurnStateGuard::enter();
                        set_active_tool_names(vec!["enable_tools".to_string()]);
                        let listed = execute_enable_tools(&json!({"operation": "list"})).unwrap();
                        assert!(listed.contains("task(1)"), "{listed}");
                        for name in super::super::registry::common::task_lifecycle_tool_names() {
                            let row = listed
                                .lines()
                                .find(|line| line.starts_with(&format!("  - {name}:")))
                                .unwrap();
                            assert!(
                                row.contains("auto-mounted after task_spawn succeeds"),
                                "{row}"
                            );
                            assert!(
                                row.contains("enable this name for existing task evidence"),
                                "{row}"
                            );
                        }
                        let enabled = execute_enable_tools(
                            &json!({"operation": "enable", "tools": ["task"]}),
                        )
                        .unwrap();
                        assert!(
                            enabled.contains("Expanded group shortcut(s): task (1 tools)"),
                            "{enabled}"
                        );
                        let defs = drain_pending_enable();
                        assert_eq!(defs.len(), 1);
                        assert_eq!(defs[0].function.name, "task_spawn");
                        let enabled = execute_enable_tools(
                            &json!({"operation": "enable", "tools": ["task_evidence_read"]}),
                        )
                        .unwrap();
                        assert!(
                            enabled.contains("Enabled 1 tool(s): task_evidence_read"),
                            "{enabled}"
                        );
                        assert_eq!(
                            drain_pending_enable()[0].function.name,
                            "task_evidence_read"
                        );
                        assert!(!task_lifecycle_tools_mounted());
                        record_successful_task_spawn();
                        assert!(task_lifecycle_tools_mounted());
                        let defs = drain_pending_enable();
                        assert_eq!(
                            defs.len(),
                            super::super::registry::common::task_lifecycle_tool_names().len() - 1
                        );
                        assert!(
                            defs.iter()
                                .any(|tool| tool.function.name == "task_integrate")
                        );
                        assert!(
                            execute_enable_tools(&json!({"operation": "list"}))
                                .unwrap()
                                .contains("task(9)")
                        );
                        clear_explicitly_enabled_tools(&session);
                    },
                );
            },
        );
    }

    #[test]
    fn task_lifecycle_mount_marker_is_owner_scoped_and_resettable() {
        with_agent_team_optimizations_for_test(
            "ai.agent_team.optimizations_enabled = true\nai.agent_team.auto_mount_lifecycle_tools = true\n",
            || {
                let owner = format!("mounted-owner-{}", uuid::Uuid::new_v4().simple());
                let other = format!("other-owner-{}", uuid::Uuid::new_v4().simple());
                crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(
                    (owner.clone(), 1),
                    || {
                        let _guard = EnableTurnStateGuard::enter();
                        set_explicit_enabled_tool_names(vec!["knowledge_search".to_string()]);
                        record_successful_task_spawn();
                        assert!(task_lifecycle_tools_mounted());
                    },
                );
                crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope((other, 1), || {
                    assert!(!task_lifecycle_tools_mounted());
                    assert!(drain_pending_enable().is_empty());
                    assert!(explicit_enabled_tool_names().is_empty());
                });
                crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(
                    (owner.clone(), 2),
                    || {
                        assert!(task_lifecycle_tools_mounted());
                        clear_task_family_explicitly_enabled_tools(&owner);
                        assert!(!task_lifecycle_tools_mounted());
                        assert_eq!(
                            explicit_enabled_tool_names(),
                            vec!["knowledge_search".to_string()]
                        );
                        clear_explicitly_enabled_tools(&owner);
                    },
                );
            },
        );
    }

    #[test]
    fn task_lifecycle_cleanup_keeps_explicitly_enabled_names() {
        let owner = format!("cleanup-owner-{}", uuid::Uuid::new_v4().simple());
        crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope((owner.clone(), 1), || {
            let _guard = EnableTurnStateGuard::enter();
            set_explicit_enabled_tool_names(vec![
                "knowledge_search".to_string(),
                "task_wait".to_string(),
            ]);
            record_successful_task_spawn();
            assert!(task_lifecycle_tools_mounted());
            assert_eq!(
                explicit_enabled_tool_names()
                    .into_iter()
                    .filter(|name| name == "task_wait")
                    .count(),
                1
            );

            clear_task_lifecycle_mount(&owner);

            assert!(!task_lifecycle_tools_mounted());
            assert_eq!(
                explicit_enabled_tool_names(),
                vec!["knowledge_search".to_string(), "task_wait".to_string()]
            );
        });
    }

    #[test]
    fn explicit_task_lifecycle_tools_survive_idle_turns_until_settlement() {
        use std::sync::{Arc, Mutex};

        use crate::ai::driver::runtime_ctx::{DRIVER_CTX, DriverContext, TURN_IDENTITY};
        use crate::ai::history::{self, DeliveredTaskEvidence};

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let session = format!("explicit-lifecycle-{}", uuid::Uuid::new_v4().simple());
        let root = std::env::temp_dir().join(&session);
        let history_file = root.join("history.sqlite");
        let mut app = crate::ai::middleware::test_util::test_app();
        app.session_id = session.clone();
        app.config.history_file = history_file.clone();
        app.os.lock().unwrap().begin_foreground(
            "parent".to_string(),
            "goal".to_string(),
            10,
            8,
            None,
        );
        let context = DriverContext::new(
            app,
            Arc::new(Mutex::new(crate::ai::mcp::McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );

        DRIVER_CTX.sync_scope(context, || {
            TURN_IDENTITY.sync_scope((session.clone(), 1), || {
                execute_enable_tools(&json!({
                    "operation": "enable",
                    "tools": ["task_integrate", "knowledge_search"]
                }))
                .unwrap();
                assert_eq!(
                    explicit_enabled_tool_names(),
                    ["task_integrate", "knowledge_search"]
                );
                record_successful_task_spawn();
                set_active_tool_names(explicit_enabled_tool_names());
                execute_enable_tools(&json!({"operation": "enable", "tools": ["task_wait"]}))
                    .unwrap();
                history::record_delivered_task_evidence(
                    &history_file,
                    &session,
                    DeliveredTaskEvidence {
                        task_id: "task-1",
                        description: "fixture",
                        agent_name: "build",
                        model: "test-model",
                        status: "completed",
                        payload: "Task result awaiting integration.",
                    },
                )
                .unwrap();
                age_unused_explicit_tools(["enable_tools", "task_spawn"]);
            });

            let settlement_turn = EXPLICIT_TOOL_DEMOTE_AGE as usize + 3;
            for turn in 2..settlement_turn {
                TURN_IDENTITY.sync_scope((session.clone(), turn), || {
                    age_unused_explicit_tools(std::iter::empty::<&str>());
                });
            }
            TURN_IDENTITY.sync_scope((session.clone(), settlement_turn), || {
                settle_task_lifecycle_mount();
                assert!(task_lifecycle_tools_mounted());
                let mut enabled = explicit_enabled_tool_names();
                enabled.sort_unstable();
                assert_eq!(
                    enabled,
                    super::super::registry::common::task_lifecycle_tool_names()
                );

                assert!(
                    history::integrate_task_evidence(
                        &history_file,
                        &session,
                        "task-1",
                        "accepted",
                        "Result integrated by the parent.",
                    )
                    .unwrap()
                );
                settle_task_lifecycle_mount();
                assert!(!task_lifecycle_tools_mounted());
                assert_eq!(
                    explicit_enabled_tool_names(),
                    ["task_integrate", "task_wait"]
                );
            });
            for turn in settlement_turn..settlement_turn + EXPLICIT_TOOL_DEMOTE_AGE as usize {
                TURN_IDENTITY.sync_scope((session.clone(), turn), || {
                    age_unused_explicit_tools(std::iter::empty::<&str>());
                });
            }
            TURN_IDENTITY.sync_scope(
                (
                    session.clone(),
                    settlement_turn + EXPLICIT_TOOL_DEMOTE_AGE as usize,
                ),
                || {
                    assert!(explicit_enabled_tool_names().is_empty());
                },
            );
        });
        clear_explicitly_enabled_tools(&session);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn list_includes_available_mcp_tools() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);
        set_available_mcp_tools(vec![tool("mcp_example_docs_get_text_by_url")]);

        let output = execute_enable_tools(&json!({"operation": "list"})).unwrap();

        assert!(output.contains("mcp_example_docs_get_text_by_url"));
    }

    #[test]
    fn builtin_only_tools_remain_dynamically_enabled() {
        // Builtin-only tools stay out of the resident core set but must remain
        // visible and enable-able through enable_tools.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        let output = execute_enable_tools(&json!({"operation": "list"})).unwrap();
        for name in [
            "activate_skill",
            "generate_speech",
            "list_skills",
            "load_skill",
            "save_skill",
        ] {
            assert!(
                output.contains(&format!("  - {name}:")),
                "{name} must remain discoverable via enable_tools"
            );
        }

        let enabled = execute_enable_tools(
            &json!({"operation": "enable", "tools": ["activate_skill", "generate_speech", "list_skills"]}),
        )
        .unwrap();
        assert!(enabled.contains(
            "Enabled 3 tool(s): activate_skill, generate_speech, list_skills"
        ));
    }

    #[test]
    fn group_name_enable_expands_to_group_members() {
        // Group shortcut: an 'enable' entry naming a group expands to every
        // enable-able member of that group. `builtin` is the enable-ability
        // flag rather than a loadable unit, so it must stay unknown and can
        // never load the whole catalog in one entry.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        let enabled =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["knowledge"]})).unwrap();
        assert!(
            enabled.contains("Expanded group shortcut(s): knowledge (8 tools)"),
            "{enabled}"
        );
        assert!(enabled.contains("Enabled 8 tool(s)"), "{enabled}");
        for name in [
            "knowledge_search",
            "knowledge_save",
            "knowledge_semantic_search",
        ] {
            assert!(
                enabled.contains(name),
                "{name} should be enabled via the knowledge group"
            );
        }

        let builtin =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["builtin"]})).unwrap();
        assert!(
            builtin.contains("Unknown tools (ignored): builtin"),
            "{builtin}"
        );

        let listed = execute_enable_tools(&json!({"operation": "list"})).unwrap();
        assert!(listed.contains("Group shortcuts"), "{listed}");
        assert!(
            listed.contains("skills(") && listed.contains("task("),
            "{listed}"
        );
    }

    #[test]
    fn task_group_shortcut_loads_the_async_family() {
        // `task` is only a group shortcut: enabling it must expand to the
        // async subagent family instead of resolving to a single tool.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        let listed = execute_enable_tools(&json!({"operation": "list"})).unwrap();
        assert!(!listed.contains("  - task:"), "{listed}");
        assert!(!listed.contains("Also registered tool names"), "{listed}");

        let enabled =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["task"]})).unwrap();
        assert!(
            enabled.contains("Expanded group shortcut(s): task (9 tools)"),
            "{enabled}"
        );
        assert!(enabled.contains("Enabled 9 tool(s)"), "{enabled}");
        for name in [
            "task_audit",
            "task_evidence_read",
            "task_retry",
            "send_side_note",
        ] {
            assert!(
                enabled.contains(name),
                "{name} must load with the group: {enabled}"
            );
        }
    }

    #[test]
    fn task_and_knowledge_tools_remain_dynamically_enabled() {
        // Task orchestration and knowledge tools use lazy loading to reduce resident schemas,
        // while remaining discoverable by name through `enable_tools`.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        let output = execute_enable_tools(&json!({"operation": "list"})).unwrap();
        for name in [
            "task_spawn",
            "task_retry",
            "task_wait",
            "task_status",
            "task_evidence_read",
            "task_audit",
            "task_integrate",
            "task_cancel",
            "knowledge_save",
            "knowledge_search",
            "knowledge_list",
        ] {
            assert!(
                output.contains(&format!("  - {name}:")),
                "{name} must remain discoverable via enable_tools"
            );
        }

        let enabled = execute_enable_tools(
            &json!({"operation": "enable", "tools": ["task_spawn", "knowledge_search"]}),
        )
        .unwrap();
        assert!(enabled.contains("Enabled 2 tool(s): task_spawn, knowledge_search"));
    }

    #[test]
    fn executor_primitives_hidden_for_default_agent() {
        // Heavy execution primitives (executor group, non-core) only matter to
        // agents that declare the group: a default agent's enable catalog must
        // hide them entirely — no by-name enable and no group shortcut — or
        // the model just sees unusable system-level schema noise.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        let output = execute_enable_tools(&json!({"operation": "list"})).unwrap();
        for hidden in [
            "spawn_daemon",
            "spawn_process",
            "shm_read",
            "send_ipc_message",
            "set_env",
        ] {
            assert!(
                !output.contains(&format!("  - {hidden}:")),
                "{hidden} must not be listed for a default agent"
            );
        }
        // The group-shortcut line must not advertise the executor group either (enabling it only yields Unknown).
        assert!(!output.contains("executor("), "{output}");
        // Non-primitive tools are unaffected: the task family is still in the catalog.
        assert!(output.contains("  - task_spawn:"), "{output}");

        let enabled =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["spawn_daemon"]}))
                .unwrap();
        assert!(
            enabled.contains("Unavailable for the current agent (ignored): spawn_daemon"),
            "{enabled}"
        );
        assert!(drain_pending_enable().is_empty());
        assert!(explicit_enabled_tool_names().is_empty());

        let group =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["executor"]})).unwrap();
        assert!(
            group.contains("Unknown tools (ignored): executor"),
            "{group}"
        );
    }

    #[test]
    fn executor_primitives_visible_when_group_declared() {
        // An agent declaring the executor group must still discover and enable
        // heavy execution primitives: visible in the catalog, enableable by
        // name, and the group shortcut expands.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);
        set_hidden_group_declared(true);

        let output = execute_enable_tools(&json!({"operation": "list"})).unwrap();
        assert!(output.contains("  - spawn_daemon:"), "{output}");
        assert!(output.contains("executor("), "{output}");

        let enabled =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["spawn_daemon"]}))
                .unwrap();
        assert!(
            enabled.contains("Enabled 1 tool(s): spawn_daemon"),
            "{enabled}"
        );
        let drained = drain_pending_enable();
        assert!(drained.iter().any(|d| d.function.name == "spawn_daemon"));

        let group =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["executor"]})).unwrap();
        assert!(
            group.contains("Expanded group shortcut(s): executor"),
            "{group}"
        );
    }

    #[test]
    fn enable_known_mcp_tool_queues_mcp_activation() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);
        set_available_mcp_tools(vec![tool("mcp_example_docs_get_text_by_url")]);

        let output = execute_enable_tools(
            &json!({"operation": "enable", "tools": ["mcp_example_docs_get_text_by_url"]}),
        )
        .unwrap();
        let pending = drain_pending_mcp_names();

        assert!(output.contains("mcp_example_docs_get_text_by_url"));
        assert_eq!(pending, vec!["mcp_example_docs_get_text_by_url".to_string()]);
    }

    #[test]
    fn skill_control_tools_cannot_be_dynamically_enabled() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        let listed = execute_enable_tools(&json!({"operation": "list"})).unwrap();
        assert!(
            !listed.contains("  - request_user_input:"),
            "driver-injected control tools must not appear in the normal enable catalog"
        );

        let output =
            execute_enable_tools(&json!({"operation": "enable", "tools": ["request_user_input"]}))
                .unwrap();
        assert!(output.contains("Unknown tools (ignored): request_user_input"));
        assert!(drain_pending_enable().is_empty());
        assert!(explicit_enabled_tool_names().is_empty());
    }

    #[test]
    fn subagent_list_hides_task_orchestration_tools() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        crate::ai::driver::runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
            let output = execute_enable_tools(&json!({"operation": "list"})).unwrap();

            for hidden in [
                "task_spawn",
                "task_wait",
                "task_status",
                "task_integrate",
                "task_cancel",
            ] {
                assert!(
                    !output.contains(&format!("  - {hidden}:")),
                    "{hidden} should not be listed for subagents"
                );
            }
        });
    }

    #[test]
    fn subagent_enable_ignores_task_orchestration_tools() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        crate::ai::driver::runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
            let output = execute_enable_tools(
                &json!({"operation": "enable", "tools": ["task_wait", "task_cancel"]}),
            )
            .unwrap();

            assert!(output.contains("Unavailable in subagent context"));
            assert!(output.contains("task_wait"));
            assert!(output.contains("task_cancel"));
            assert!(drain_pending_enable().is_empty());
            assert!(explicit_enabled_tool_names().is_empty());

            if let Ok(mut s) = STATE.write() {
                s.turns
                    .entry(current_turn_identity())
                    .or_default()
                    .pending_enable
                    .push("task_wait".to_string());
            }
            assert!(
                drain_pending_enable().is_empty(),
                "subagent drain must drop task orchestration tools queued by stale state"
            );
        });
    }

    #[test]
    fn concurrent_subagent_turns_keep_enable_state_isolated() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        let turn_a = ("shared-session".to_string(), 11);
        let turn_b = ("shared-session".to_string(), 12);

        crate::ai::driver::runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
            crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(turn_a.clone(), || {
                set_active_tool_names(vec!["enable_tools".to_string()]);
                set_available_mcp_tools(vec![tool("mcp_agent_a")]);
                execute_enable_tools(&json!({"operation": "enable", "tools": ["mcp_agent_a"]}))
                    .unwrap();
            });

            crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(turn_b, || {
                set_active_tool_names(vec!["enable_tools".to_string()]);
                set_available_mcp_tools(vec![tool("mcp_agent_b")]);
                let listed = execute_enable_tools(&json!({"operation": "list"})).unwrap();
                assert!(listed.contains("mcp_agent_b"));
                assert!(!listed.contains("mcp_agent_a"));
                assert!(drain_pending_mcp_names().is_empty());
                assert!(explicit_enabled_tool_names().is_empty());
            });

            crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(turn_a, || {
                assert_eq!(drain_pending_mcp_names(), vec!["mcp_agent_a".to_string()]);
                assert_eq!(
                    explicit_enabled_tool_names(),
                    vec!["mcp_agent_a".to_string()]
                );
            });
        });
    }

    #[test]
    fn enable_turn_state_guard_cleans_subagent_state_on_drop() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        let turn = ("guard-cleanup-session".to_string(), 21);
        let owner = (turn.0.clone(), Some(turn.1));

        crate::ai::driver::runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
            crate::ai::driver::runtime_ctx::TURN_IDENTITY.sync_scope(turn.clone(), || {
                let turn_guard = EnableTurnStateGuard::enter();
                set_active_tool_names(vec!["enable_tools".to_string()]);
                set_explicit_enabled_tool_names(vec!["read_file".to_string()]);

                let s = STATE.read().unwrap_or_else(|poison| poison.into_inner());
                assert!(s.turns.contains_key(&turn));
                assert!(s.explicit.contains_key(&owner));
                drop(s);

                drop(turn_guard);
            });
        });

        let s = STATE.read().unwrap_or_else(|poison| poison.into_inner());
        assert!(!s.turns.contains_key(&turn));
        assert!(!s.explicit.contains_key(&owner));
    }

    #[test]
    fn agent_team_tools_cannot_be_enabled_dynamically() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();
        set_active_tool_names(vec!["enable_tools".to_string()]);

        let output = execute_enable_tools(&json!({
            "operation": "enable",
            "tools": ["agent_team", "manage_team", "run_agent_graph"]
        }))
        .expect("manual-only tools should be rejected without failing the call");

        for name in ["agent_team", "manage_team", "run_agent_graph"] {
            assert!(output.contains(name), "{output}");
        }
        assert!(drain_pending_enable().is_empty());
        assert!(explicit_enabled_tool_names().is_empty());
    }

    #[test]
    fn explicit_re_enable_resets_idle_demotion_age() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        reset_state_for_tests();

        let enable_task_wait = || {
            set_active_tool_names(vec!["enable_tools".to_string()]);
            execute_enable_tools(&json!({
                "operation": "enable",
                "tools": ["task_wait"]
            }))
            .unwrap();
        };

        enable_task_wait();
        // A cooperative yield records task_wait as used, so repeated PARKED
        // cycles must keep its idle age at zero.
        for _ in 0..(EXPLICIT_TOOL_DEMOTE_AGE + 1) {
            age_unused_explicit_tools(["task_wait"]);
        }
        assert!(explicit_enabled_tool_names().contains(&"task_wait".to_string()));

        for _ in 0..(EXPLICIT_TOOL_DEMOTE_AGE - 1) {
            age_unused_explicit_tools(Vec::<String>::new());
        }
        assert!(explicit_enabled_tool_names().contains(&"task_wait".to_string()));

        // Re-enabling resets prior idle age so the next partial idle window keeps the tool resident.
        enable_task_wait();
        for _ in 0..(EXPLICIT_TOOL_DEMOTE_AGE - 1) {
            age_unused_explicit_tools(Vec::<String>::new());
        }
        assert!(explicit_enabled_tool_names().contains(&"task_wait".to_string()));

        // The next idle turn reaches the demotion threshold.
        age_unused_explicit_tools(Vec::<String>::new());
        assert!(!explicit_enabled_tool_names().contains(&"task_wait".to_string()));
    }
}
