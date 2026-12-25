//! Audit rules for direct subagent CLI execution.
//!
//! The `task_spawn` tool owns external subagents: the task
//! control block, cancellation, the evidence ledger, and result validation all
//! live there. Running the CLI as an ordinary shell command bypasses that
//! machinery, so the audit layer rejects the program outright — at any path and
//! behind wrappers such as `env`, `nohup`, or `timeout`.
//!
//! Only shell segments are affected: `task_spawn` tool calls
//! themselves never pass through `validate_execute_command`.

use crate::ai::tools::task_tools::{BackendId, backends::backend_registry};

/// Additional launchers for a backend alongside its registered executable.
const LEGACY_PROGRAMS: &[(BackendId, &[&str])] =
    &[(BackendId::TRAECLI, &["coco", "trae-agent", "ta"])];

/// Return a task-tool hint when the basename identifies a registered CLI.
pub(super) fn blocked_direct_subagent(program: &str) -> Option<String> {
    let program = program.rsplit('/').next().unwrap_or(program);
    let legacy_backend = LEGACY_PROGRAMS
        .iter()
        .find(|(_, names)| names.iter().any(|name| program.eq_ignore_ascii_case(name)))
        .map(|(backend, _)| *backend);
    let descriptor = backend_registry().descriptors().find(|descriptor| {
        Some(descriptor.id) == legacy_backend
            || descriptor
                .model_discovery
                .is_some_and(|discovery| program.eq_ignore_ascii_case(discovery.binary))
    })?;
    Some(format!(
        "direct {} execution is blocked by sandbox policy. Run subagents through `task_spawn` with \
         `backend: \"{}\"`. The task runtime handles cancellation, evidence, and result validation.",
        descriptor.text.display_name,
        descriptor.id.as_str()
    ))
}
