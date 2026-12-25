use std::io;
use std::path::{Path, PathBuf};

use crate::ai::history::{CodexTaskLaunch, read_codex_task_launch, write_codex_task_launch};

use super::super::super::{
    backend::{BackendSandbox, ExternalSubagentSpec, HOST_SANDBOX, ProxyLaunch},
    exec::{ExecLaunch, args as shared},
};
use super::DESCRIPTOR;

pub(super) fn configured_binary() -> String {
    let discovery = DESCRIPTOR.model_discovery.unwrap();
    shared::configured_binary(discovery.binary_env, discovery.binary)
}

pub(super) fn binary() -> String {
    let configured = configured_binary();
    find_executable(&configured).unwrap_or(configured)
}

/// Resolve PATH entries before the child switches cwd, including relative entries.
pub(super) fn find_executable(configured: &str) -> Option<String> {
    let path = Path::new(configured);
    let candidate = if path
        .parent()
        .is_some_and(|parent| !parent.as_os_str().is_empty())
    {
        is_executable(path).then(|| path.to_path_buf())?
    } else {
        std::env::split_paths(&std::env::var_os("PATH")?)
            .map(|dir| dir.join(path))
            .find(|path| is_executable(path))?
    };
    let absolute = if candidate.is_absolute() {
        candidate
    } else {
        std::env::current_dir().ok()?.join(candidate)
    };
    absolute.into_os_string().into_string().ok()
}

fn is_executable(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: The path is a live NUL-terminated filesystem path.
        unsafe { libc::access(path.as_ptr(), libc::X_OK) == 0 }
    }
    #[cfg(not(unix))]
    true
}

pub(super) fn prepare(spec: &ExternalSubagentSpec) -> Result<ExecLaunch, String> {
    let history = spec.parent_history.as_deref();
    let cwd = || shared::normalize_cwd(&spec.cwd);
    if let Some(thread) = spec.resume_session.as_deref() {
        let recorded = history
            .map(|path| read_codex_task_launch(path, thread, spec.agent_team_mode))
            .transpose()
            .map_err(|error| format!("Could not read the codex thread launch record: {error}"))?
            .flatten();
        let Some(recorded) = recorded else {
            return if spec.agent_team_mode {
                Err("The codex thread has no compatible sandbox record in this agent-team session. Start a new task without 'backend_continue_from'.".to_owned())
            } else {
                Ok(ExecLaunch::new(cwd(), shared::ordinary_sandbox(spec)))
            };
        };
        let sandbox = match recorded.sandbox.as_str() {
            HOST_SANDBOX if spec.agent_team_mode => HOST_SANDBOX,
            HOST_SANDBOX => return Err(
                "This codex thread was started with host filesystem access in agent-team mode. Continue it in agent-team mode or start a new task without 'backend_continue_from'.".to_owned(),
            ),
            policy => BackendSandbox::parse(policy)
                .ok_or("The codex thread has an invalid sandbox record. Start a new task without 'backend_continue_from'.")?
                .as_str(),
        };
        if recorded.private_cwd {
            let owned = history
                .and_then(|path| private_cwd_root(path).ok())
                .is_some_and(|root| {
                    recorded.cwd.parent() == Some(root.as_path())
                        && recorded
                            .cwd
                            .file_name()
                            .and_then(|name| name.to_str())
                            .and_then(|name| uuid::Uuid::parse_str(name).ok())
                            .is_some()
                        && recorded
                            .cwd
                            .canonicalize()
                            .is_ok_and(|actual| actual == recorded.cwd)
                });
            if !owned || !recorded.cwd.is_dir() {
                return Err("The codex thread's private working directory is missing or belongs to another session. Start a new task without 'backend_continue_from'.".to_owned());
            }
        } else if !recorded.cwd.is_absolute() || !recorded.cwd.is_dir() {
            return Err("The codex thread's recorded working directory is unavailable. Start a new task without 'backend_continue_from'.".to_owned());
        }
        return Ok(ExecLaunch::new(recorded.cwd, sandbox));
    }

    let history = history.ok_or("A fresh codex task requires a parent session launch record.")?;
    let sandbox = shared::initial_sandbox(spec);
    if spec.workspace_allowed {
        let cwd = cwd()
            .canonicalize()
            .map_err(|error| format!("Could not resolve codex working directory: {error}"))?;
        return Ok(ExecLaunch::new(cwd, sandbox));
    }
    let private = create_private_cwd(history)
        .map_err(|error| format!("Could not create codex private working directory: {error}"))?;
    Ok(ExecLaunch::with_private_cwd(private, sandbox))
}

fn private_cwd_root(history: &Path) -> io::Result<PathBuf> {
    let assets = crate::ai::driver::side_note::assets_dir_for_history(history);
    let parent = assets
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = assets
        .file_name()
        .ok_or_else(|| io::Error::other("invalid parent session path"))?;
    Ok(parent.canonicalize()?.join(stem).join("tmp").join("codex"))
}

fn create_private_cwd(history: &Path) -> io::Result<PathBuf> {
    let root = private_cwd_root(history)?;
    let existing = root
        .ancestors()
        .find(|path| path.symlink_metadata().is_ok())
        .ok_or_else(|| io::Error::other("codex private workspace has no available ancestor"))?;
    if existing.canonicalize()? != existing {
        return Err(io::Error::other(
            "codex private workspace is outside the parent session assets",
        ));
    }
    std::fs::create_dir_all(&root)?;
    let cwd = root.join(uuid::Uuid::new_v4().simple().to_string());
    std::fs::create_dir(&cwd)?;
    Ok(cwd)
}

pub(super) fn record(
    history: &Path,
    thread: &str,
    launch: &ExecLaunch,
    team: bool,
) -> io::Result<()> {
    let launch = CodexTaskLaunch {
        sandbox: launch.sandbox.to_owned(),
        cwd: launch.cwd.clone(),
        private_cwd: launch.owns_private_cwd(),
    };
    write_codex_task_launch(history, thread, &launch, team)
}

pub(super) fn normalize_effort(effort: &str) -> Option<&str> {
    match effort.trim() {
        effort @ ("none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max") => Some(effort),
        _ => None,
    }
}

pub(super) fn args(
    spec: &ExternalSubagentSpec,
    launch: &ExecLaunch,
    roots: &[PathBuf],
) -> Vec<String> {
    let mut args = exec_args(
        launch,
        &ExecOptions {
            resume: spec.resume_session.as_deref(),
            model: spec.model.as_deref(),
            effort: spec.reasoning_effort.as_deref(),
            roots: if spec.agent_team_mode { roots } else { &[] },
            images: &spec.image_files,
            mcp_override: shared::session_mcp_config_override(spec),
        },
    );
    args.push("-".to_owned());
    args
}

pub(super) fn proxy_command(proxy: &ProxyLaunch<'_>) -> std::process::Command {
    let mut command = std::process::Command::new(binary());
    command.args(exec_args(
        &ExecLaunch::new(proxy.cwd.to_path_buf(), HOST_SANDBOX),
        &ExecOptions {
            resume: proxy.session_id,
            model: proxy.identity.worker_model_override.as_deref(),
            effort: proxy.identity.reasoning_effort.as_deref(),
            roots: proxy.writable_roots,
            images: &[],
            mcp_override: None,
        },
    ));
    proxy.push_prompt_args(&mut command);
    command
}

struct ExecOptions<'a> {
    resume: Option<&'a str>,
    model: Option<&'a str>,
    effort: Option<&'a str>,
    roots: &'a [PathBuf],
    images: &'a [String],
    mcp_override: Option<String>,
}

fn exec_args(launch: &ExecLaunch, options: &ExecOptions<'_>) -> Vec<String> {
    let mut args = vec![
        "exec".to_owned(),
        "--json".to_owned(),
        "--skip-git-repo-check".to_owned(),
        "--sandbox".to_owned(),
        launch.sandbox.to_owned(),
        "--disable".to_owned(),
        "multi_agent".to_owned(),
        "--disable".to_owned(),
        "multi_agent_v2".to_owned(),
    ];
    if options.resume.is_none() {
        args.extend([
            "--cd".to_owned(),
            launch.cwd.to_string_lossy().into_owned(),
            "--no-subagents".to_owned(),
        ]);
        if launch.sandbox != BackendSandbox::ReadOnly.as_str() {
            shared::push_add_dir_args(&mut args, &launch.cwd, options.roots);
        }
        for image in options.images {
            args.extend(["--image".to_owned(), image.clone()]);
        }
    }
    if let Some(model) = options.model {
        args.push(format!("--model={model}"));
    }
    if let Some(effort) = options.effort.and_then(normalize_effort) {
        args.push(format!("--effort={effort}"));
    }
    if let Some(value) = &options.mcp_override {
        args.extend(["-c".to_owned(), value.clone()]);
    }
    if let Some(session) = options.resume {
        // Sandbox is a parent exec option. Omitting --cd preserves the saved cwd.
        args.extend([
            "resume".to_owned(),
            "--all".to_owned(),
            session.to_ascii_lowercase(),
        ]);
    }
    args
}
