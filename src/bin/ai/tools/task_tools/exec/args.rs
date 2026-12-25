use std::path::{Path, PathBuf};

use super::super::backend::{BackendSandbox, ExternalSubagentSpec, HOST_SANDBOX};

pub(in crate::ai::tools::task_tools) fn configured_binary(var: &str, default: &str) -> String {
    let raw = std::env::var(var)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default.to_string());
    let path = Path::new(&raw);
    if path
        .parent()
        .is_some_and(|parent| !parent.as_os_str().is_empty())
        && path.is_relative()
    {
        if let Ok(cwd) = std::env::current_dir() {
            return cwd.join(path).to_string_lossy().into_owned();
        }
    }
    raw
}

/// Resolve the sandbox for a new external thread.
pub(in crate::ai::tools::task_tools) fn initial_sandbox(
    spec: &ExternalSubagentSpec,
) -> &'static str {
    if let Some(sandbox) = spec.backend_sandbox {
        sandbox.as_str()
    } else if spec.agent_team_mode {
        HOST_SANDBOX
    } else {
        ordinary_sandbox(spec)
    }
}

pub(in crate::ai::tools::task_tools) fn ordinary_sandbox(
    spec: &ExternalSubagentSpec,
) -> &'static str {
    if spec.workspace_allowed {
        BackendSandbox::WorkspaceWrite.as_str()
    } else {
        BackendSandbox::ReadOnly.as_str()
    }
}

pub(in crate::ai::tools::task_tools) fn push_add_dir_args(
    args: &mut Vec<String>,
    cwd: &Path,
    roots: &[PathBuf],
) {
    let cwd = normalize_cwd(cwd);
    for root in roots
        .iter()
        .filter(|path| path.is_absolute() && !path.starts_with(&cwd))
    {
        if let Some(root) = root.to_str() {
            args.extend(["--add-dir".to_string(), root.to_string()]);
        }
    }
}

/// Config override that exposes `a`'s read-only session tools to an external
/// child through an MCP stdio server bound to the parent session store.
///
/// `None` when the spec carries no store path (unit tests or callers with no
/// driver context): the child then runs without the session MCP server.
pub(in crate::ai::tools::task_tools) fn session_mcp_config_override(
    spec: &ExternalSubagentSpec,
) -> Option<String> {
    let history_file = spec.session_history_file.as_ref()?;
    let server = crate::ai::session_mcp::SessionMcpServerSpec::for_history_file(history_file)?;
    Some(render_session_mcp_override(&server))
}

/// Render the session MCP descriptor in the CLIs' `-c` TOML override syntax.
pub(in crate::ai::tools::task_tools) fn render_session_mcp_override(
    server: &crate::ai::session_mcp::SessionMcpServerSpec,
) -> String {
    let args = server
        .args
        .iter()
        .map(|arg| toml_basic_string(arg))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "mcp_servers.{name}={{ command = {}, args = [{args}], tool_timeout_sec = 120 }}",
        toml_basic_string(&server.command.to_string_lossy()),
        name = crate::ai::session_mcp::SESSION_MCP_SERVER_NAME,
    )
}

fn toml_basic_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Prompt bytes written to the child's stdin. Fresh runs prepend the inherited
/// skills and selected agent instructions; resume runs send only the follow-up
/// because the persisted session already holds the original instructions.
pub(in crate::ai::tools::task_tools) fn prompt_payload(spec: &ExternalSubagentSpec) -> String {
    let resuming = spec
        .resume_session
        .as_deref()
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    let mut payload = if resuming {
        append_original_image_paths(spec.prompt.clone(), &spec.image_files)
    } else {
        full_prompt(spec)
    };
    if spec.phase_slot.is_some() {
        payload.push_str(
            "\n\nDuring long-running work, publish saved findings in a separate progress message \
             using this format:\n<context_checkpoint>\nsummary: Short finding summary\n\
             Checkpoint body with the evidence gathered so far.\n</context_checkpoint>\n\
             Keep each checkpoint concise. Send the final answer separately after finishing.",
        );
    }
    payload
}

/// Later turns can compact the original request down to a summary. Keep the
/// absolute paths in the follow-up prompt so the model can reopen the original
/// whenever the task still depends on its visual detail.
pub(in crate::ai::tools::task_tools) fn append_original_image_paths(
    mut prompt: String,
    image_files: &[String],
) -> String {
    if image_files.is_empty() {
        return prompt;
    }
    prompt.push_str("\n\n## Original images\n");
    for path in image_files {
        prompt.push_str("- ");
        prompt.push_str(path);
        prompt.push('\n');
    }
    prompt.push_str("Use your image viewer on these paths when you need the original again.");
    prompt
}

/// Final prompt text: parent skills, selected agent instructions, then the
/// unchanged task envelope.
pub(in crate::ai::tools::task_tools) fn full_prompt(spec: &ExternalSubagentSpec) -> String {
    let mut sections = Vec::with_capacity(3);
    if let Some(skills) = spec
        .skills
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sections.push(skills.to_string());
    }
    if let Some(agent_prompt) = spec
        .agent_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sections.push(
            include_str!("../prompts/traecli_agent_instructions.md")
                .trim()
                .replace("{agent_prompt}", agent_prompt),
        );
    }
    sections.push(spec.prompt.clone());
    sections.join("\n\n")
}

pub(in crate::ai::tools::task_tools) fn normalize_cwd(cwd: &Path) -> PathBuf {
    if cwd.as_os_str().is_empty() {
        std::env::temp_dir()
    } else {
        cwd.to_path_buf()
    }
}
