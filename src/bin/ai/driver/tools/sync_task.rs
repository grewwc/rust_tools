// =============================================================================
// Driver-internal foreground subagent runner
// =============================================================================
// Explicit commands such as `/audit` and attached-image parsing run one
// subagent inside the active turn's runtime, instead of routing it through the
// kernel scheduler like `task_spawn`. This lets the command block on a single
// subagent without relying on the outer driver loop to make progress, because
// that loop is awaiting this call. The selected backend may run in-process or
// use an external worker. No model-facing tool reaches this runner.
//
// Execution model:
//   1. Read `DRIVER_CTX` to obtain a snapshot of the parent runtime
//      (`app_proto`, `mcp_client`, skill / agent manifests).
//   2. Run pre-flight (subagent + model selection, inherit parsing) via
//      `task_tools::prepare_subagent_task`.
//   3. Fork a `task_app` from `app_proto`, applying the inherit
//      flags. Activate the chosen subagent on the clone.
//   4. Run the selected backend in `tokio::spawn` under a fresh `DRIVER_CTX`.
//   5. Block on a `oneshot::Receiver` via `Handle::current().block_on` to
//      surface the sub-agent's terminal status to the caller.
// =============================================================================

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::ai::{
    agents,
    driver::{runtime_ctx, turn_runtime},
    history,
    tools::task_tools,
    types::{App, ToolResult},
};

use super::super::runtime_ctx::DriverContext;

const TIMEOUT_RECOVERY_MAX_CHARS: usize = 24_000;
const TIMEOUT_RECOVERY_TAIL_MESSAGES: usize = 40;

struct SyncSubagentHistoryGuard {
    path: PathBuf,
    memory_path: Option<PathBuf>,
    cwd_dir: Option<PathBuf>,
    /// Retain failed or timed-out subagent history on Drop so the parent can
    /// recover partial evidence.
    preserve_on_drop: Arc<AtomicBool>,
}

impl SyncSubagentHistoryGuard {
    fn new(path: PathBuf, preserve_on_drop: Arc<AtomicBool>) -> Self {
        Self {
            path,
            memory_path: None,
            cwd_dir: None,
            preserve_on_drop,
        }
    }

    fn with_scoped_artifacts(
        mut self,
        memory_path: Option<PathBuf>,
        cwd_dir: Option<PathBuf>,
    ) -> Self {
        self.memory_path = memory_path;
        self.cwd_dir = cwd_dir;
        self
    }

    fn preserve_memory(&mut self) {
        self.release_memory_index();
        self.memory_path = None;
    }

    /// Preserving the private memory file keeps it on disk for later evidence
    /// reads, but the derived SQLite index holds a database connection in this
    /// process. Drop the cached index so a finished sub-agent does not pin a
    /// handle for the rest of the parent's lifetime; a later access reopens it.
    fn release_memory_index(&self) {
        if let Some(memory_path) = self.memory_path.as_deref() {
            crate::ai::tools::storage::memory_store::remove_memory_index_entry(memory_path);
        }
    }
}

impl Drop for SyncSubagentHistoryGuard {
    fn drop(&mut self) {
        if self.preserve_on_drop.load(Ordering::Acquire) {
            // Keep a recovery snapshot of the history written before failure or timeout.
            match history::preserve_subagent_history(&self.path) {
                Some(preserved) => {
                    eprintln!(
                        "[Warning] preserved sync subagent history at {}",
                        preserved.display()
                    );
                }
                None => {
                    // No preserved snapshot is available; clean up remaining child artifacts.
                    if let Err(error) = history::delete_subagent_history(&self.path) {
                        eprintln!(
                            "[Warning] failed to clean up sync subagent history {}: {error}",
                            self.path.display()
                        );
                    }
                }
            }
        } else if let Err(error) = history::delete_subagent_history(&self.path) {
            eprintln!(
                "[Warning] failed to clean up sync subagent history {}: {error}",
                self.path.display()
            );
        }
        if let Some(memory_path) = self.memory_path.take()
            && let Err(error) = history::delete_subagent_memory(&memory_path)
        {
            eprintln!(
                "[Warning] failed to clean up sync subagent memory {}: {error}",
                memory_path.display()
            );
        }
        if let Some(cwd_dir) = self.cwd_dir.take()
            && let Err(error) = std::fs::remove_dir_all(&cwd_dir)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "[Warning] failed to clean up sync subagent cwd {}: {error}",
                cwd_dir.display()
            );
        }
    }
}

/// Refresh interval for the subagent "running" heartbeat. A synchronous sub-agent does not own
/// the terminal itself; the foreground wait loop uses this single-line heartbeat to show
/// progress until the task completes / is cancelled / times out.
const SUBAGENT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(2);

type BoxedSubagentFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;

fn fork_sync_subagent_with_parent_policy(ctx: &DriverContext) -> (App, bool) {
    // Capture the caller's active mode before the fork removes its team skill.
    let parent_agent_team_mode = task_tools::is_agent_team_mode();
    (ctx.app_proto.fork_for_subagent(), parent_agent_team_mode)
}

fn scope_sync_subagent_parent_policy(
    parent_agent_team_mode: bool,
    wrapped: BoxedSubagentFuture,
) -> BoxedSubagentFuture {
    Box::pin(turn_runtime::SUBAGENT_PARENT_AGENT_TEAM_MODE.scope(parent_agent_team_mode, wrapped))
}

fn suppress_subagent_terminal_output(wrapped: BoxedSubagentFuture) -> BoxedSubagentFuture {
    Box::pin(runtime_ctx::SUPPRESS_TERMINAL_OUTPUT.scope(true, wrapped))
}

/// Reasoning-effort tier requested by a subagent dispatch.
///
/// The user-facing tier table ([`crate::ai::provider::ReasoningEffort::parse`]) deliberately
/// stops at the graded tiers: "none" / "off" carry control semantics that the CLI resolves
/// itself, so the table never claims them. The internal dispatch needs both controls: "none"
/// for the effort-only floor and "off" for a vendor's dedicated thinking switch. Everything
/// else is delegated to the shared table.
fn parse_subagent_reasoning_effort(value: &str) -> Option<crate::ai::provider::ReasoningEffort> {
    if value.trim().eq_ignore_ascii_case("none") {
        Some(crate::ai::provider::ReasoningEffort::None)
    } else {
        crate::ai::provider::ReasoningEffort::parse(value)
    }
}

/// Parses the internal dispatch override. `"off"` is not a graded tier: it asks the request
/// layer to disable thinking through the vendor switch, or to emit the `"none"` floor for
/// effort-only dialects.
fn parse_subagent_reasoning_override(
    value: &str,
) -> Option<Option<crate::ai::provider::ReasoningEffort>> {
    if value.trim().eq_ignore_ascii_case("off") {
        Some(None)
    } else {
        parse_subagent_reasoning_effort(value).map(Some)
    }
}

/// Foreground subagent entry point with caller-selected timeout and wrap-up policy. Used by
/// driver-internal commands (`/audit`) and attached-image parsing; no model tool can call it.
pub(super) fn execute_sync_task_with_pre_timeout_wrap_up(
    tool_call_id: &str,
    args: &Value,
    hard_timeout: Duration,
    wrap_up_lead_time: Option<Duration>,
) -> Result<ToolResult, String> {
    // Recursion depth guard: prevents a mode:all heavy agent from delegating through a
    // foreground subagent into unbounded nesting. Consistent with `spawn_subagent_kernel_task`.
    let parent_depth = runtime_ctx::current_subagent_depth();
    let child_depth = parent_depth + 1;
    if child_depth > task_tools::MAX_SUBAGENT_SPAWN_DEPTH {
        return Err(format!(
            "Subagent nesting depth {} exceeds maximum {}. \
             The current agent is already a nested subagent; further delegation \
             would risk unbounded recursion. Execute the work directly instead.",
            child_depth,
            task_tools::MAX_SUBAGENT_SPAWN_DEPTH,
        ));
    }
    let prepared = task_tools::prepare_subagent_task(args)?;
    let ctx = runtime_ctx::try_current().ok_or_else(|| {
        "foreground subagent dispatch requires an active driver turn (DRIVER_CTX is not set)"
            .to_string()
    })?;

    let (mut task_app, parent_agent_team_mode) = fork_sync_subagent_with_parent_policy(&ctx);
    // Dispatch overrides:
    // - `image_files`: attaches images directly to the sub-agent's first user message so a VL
    //   model sees them in the first round, avoiding the redundant read_file-then-re-attach
    //   base64 round trip;
    // - `reasoning_effort`: controls the child's reasoning level. The image-parse dispatch
    //   sends "off" for pure transcription; graded tiers remain available for other callers.
    if let Some(images) = args.get("image_files").and_then(|v| v.as_array()) {
        let resolved = images
            .iter()
            .filter_map(|v| v.as_str())
            // build_content reads with fs::read on the raw path without resolving cwd; resolve
            // relative paths to absolute under effective_cwd to match the original read_file
            // resolution semantics, so a CWD mismatch cannot leave images unreadable.
            .map(|s| {
                let p = std::path::Path::new(s);
                if p.is_absolute() {
                    s.to_string()
                } else {
                    crate::ai::driver::runtime_ctx::effective_cwd()
                        .unwrap_or_default()
                        .join(p)
                        .to_string_lossy()
                        .into_owned()
                }
            })
            .collect::<Vec<_>>();
        // Persisted history stores image attachments as opaque session-asset keys
        // (`build_reference_content` rejects paths outside the session assets
        // directory). The sub-agent path skips `finalize_question`, which snapshots
        // @-references for the foreground, so capture the caller-provided files here.
        let assets_dir = {
            let store = history::SessionStore::new(task_app.config.history_file.as_path());
            store.session_assets_dir(&task_app.session_id)
        };
        task_app.attached_image_files =
            crate::ai::driver::input::snapshot_image_attachments(resolved, assets_dir.as_path())
                .map_err(|error| format!("failed to snapshot task images: {error}"))?;
    }
    if let Some(override_value) = args
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .and_then(parse_subagent_reasoning_override)
    {
        task_app.cli.reasoning_effort_override = Some(override_value);
    }
    // Key: the sub-agent no longer shares shutdown/streaming/cancel_stream flags with the parent.
    // Sharing would let a single Ctrl+C aimed at the sub-agent flip the global shutdown and take
    // down the main agent too (worst when the sub-agent is stuck in the silent prepare phase with
    // streaming=false). Give it a fresh set of private flags: targeted cancel only flips the
    // sub-agent's own cancel, and the parent survives intact.
    let subagent_shutdown = Arc::new(AtomicBool::new(false));
    let subagent_streaming = Arc::new(AtomicBool::new(false));
    let subagent_cancel = Arc::new(AtomicBool::new(false));
    task_app.shutdown = subagent_shutdown.clone();
    task_app.streaming = subagent_streaming.clone();
    task_app.cancel_stream = subagent_cancel.clone();

    let parent_history_path = ctx.app_proto.session_history_file.clone();
    let task_id = uuid::Uuid::new_v4().simple().to_string();
    let private_memory_path = (!prepared.inherit.memory)
        .then(|| runtime_ctx::make_subagent_memory_path(&parent_history_path, &task_id));
    let scratch_base = parent_history_path
        .parent()
        .map(|path| path.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    let parent_history = task_app.session_history_file.clone();
    let child_history = subagent_history_path(&parent_history, &task_id);
    crate::ai::history::prepare_subagent_history(
        &parent_history,
        &child_history,
        prepared.inherit.history,
        true,
    )
    .map_err(|err| format!("failed to prepare subagent history: {err}"))?;
    let private_cwd_dir = if prepared.inherit.cwd {
        None
    } else {
        runtime_ctx::make_subagent_cwd(&scratch_base, &task_id)
    };
    // Explicit inheritance: snapshot the parent's effective cwd now and carry
    // it into the child via `SUBAGENT_CWD`, instead of relying on the ambient
    // process cwd being right at every tool call inside the subagent. The
    // inherited directory is resolution-only here: unlike `private_cwd_dir`
    // it is never registered with the history guard, so the guard cannot
    // delete the parent's working directory when the subagent ends.
    let inherited_cwd_dir = if prepared.inherit.cwd {
        runtime_ctx::effective_cwd().ok()
    } else {
        None
    };
    // Set before aborting so the guard retains subagent history for recovery.
    let preserve_history_on_timeout = Arc::new(AtomicBool::new(false));
    let history_cleanup =
        SyncSubagentHistoryGuard::new(child_history.clone(), preserve_history_on_timeout.clone())
            .with_scoped_artifacts(private_memory_path.clone(), private_cwd_dir.clone());
    // Whether or not history is inherited, the sub-agent only writes its own history file and
    // must never write back to the parent's canonical history.
    task_app.session_history_file = child_history.clone();
    let _ = crate::ai::driver::commands::session::restore_prune_marks_for_history(&mut task_app);

    let mut audit_checkpoints = false;
    let mut agent_prompt = None;
    if let Some(agent) =
        agents::find_agent_by_name(ctx.agent_manifests.as_ref(), &prepared.agent_name)
    {
        if agent.disabled {
            return Err(format!(
                "Selected subagent '{}' is disabled.",
                prepared.agent_name
            ));
        }
        audit_checkpoints = agent.audit_checkpoints;
        let prompt = agent.build_system_prompt();
        let prompt = prompt.trim();
        agent_prompt = (!prompt.is_empty()).then(|| prompt.to_string());
        let capped_agent = task_tools::capped_subagent_manifest(agent);
        super::super::activate_primary_agent(&mut task_app, &capped_agent);
    }

    // `agent-team` is parent-only orchestration: a child has no task tools, so forwarding it
    // would only duplicate instructions the child cannot use.
    task_app.forced_skills.retain(|name| name != "agent-team");
    let task_skill_manifests = if prepared.inherit.skills {
        std::sync::Arc::new(
            ctx.skill_manifests
                .iter()
                .filter(|skill| skill.name != "agent-team")
                .cloned()
                .collect::<Vec<_>>(),
        )
    } else {
        std::sync::Arc::new(Vec::new())
    };

    let task_mcp = ctx.mcp_client.clone();
    let task_agent_manifests = ctx.agent_manifests.clone();
    let log_description = prepared.description.clone();
    let log_agent_name = prepared.agent_name.clone();
    let backend_id = prepared.backend.id();
    let backend = backend_id.resolve();
    let execution_mode = backend.execution_mode();
    let default_progress = backend.descriptor().text.default_progress;
    let kernel_reasoning_effort =
        crate::ai::request::reasoning_effort_display_label(&task_app, &prepared.model);
    let backend_reasoning_effort =
        crate::ai::request::resolve_reasoning_effort(&task_app, &task_app.current_model)
            .map(|effort| effort.as_str().to_string());
    let identity = backend.attribution(&task_tools::ModelContext {
        kernel_model: &prepared.model,
        backend_model: prepared.backend_model.as_deref(),
        session_worker_model: ctx.app_proto.session_default_subagent_model.as_deref(),
        kernel_reasoning_effort: Some(kernel_reasoning_effort),
        backend_reasoning_effort: backend_reasoning_effort.as_deref(),
        selection_explanation: &prepared.selection_explanation,
    });
    let log_model = identity.model;
    let log_reasoning_effort = identity.reasoning_effort;
    let log_selection_explanation = identity.selection_explanation;

    println!(
        "\n[Task] Launching subagent '{}' with model {} inherit={} for: {}{}",
        prepared.agent_name,
        task_tools::format_subagent_model_label(
            &format!("'{log_model}'"),
            log_reasoning_effort.as_deref()
        ),
        prepared.inherit.describe(),
        prepared.description,
        crate::ai::tools::task_tools::backend_launch_tag(
            prepared.backend,
            prepared.show_backend_launch_tag
        ),
    );
    println!("{}", log_selection_explanation);

    let started = Instant::now();
    let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), String>>();

    let subagent_app = task_app;
    let task_skill_manifests_for_spawn = task_skill_manifests.clone();
    let task_mcp_for_spawn = task_mcp.clone();
    let task_agent_manifests_for_spawn = task_agent_manifests.clone();
    let prompt = if audit_checkpoints {
        inject_audit_progress_protocol(&prepared.prompt)
    } else {
        prepared.prompt.clone()
    };
    let response_schema = prepared.response_schema.clone();
    let model = prepared.model.clone();
    let auto_model_fallback = prepared.auto_model_fallback;

    let spawn_driver_ctx = DriverContext::from_app_snapshot(
        &subagent_app,
        task_mcp_for_spawn.clone(),
        task_skill_manifests_for_spawn.clone(),
        task_agent_manifests_for_spawn.clone(),
    );

    // The wait loop listens to the **sub-agent's own** shutdown/cancel flags (not the parent's).
    // The first Ctrl+C goes through ForegroundSubagentGuard to flip `subagent_cancel` in a
    // targeted way, waking the wait loop and cancelling the sub-agent while the parent is
    // unaffected.
    let wait_shutdown = subagent_shutdown.clone();
    let wait_cancel = subagent_cancel.clone();
    // Slot used by the sub-agent's `finalize_turn` to publish its final
    // assistant text. Created here, scoped via `SUBAGENT_RESULT_SLOT` over
    // the spawned future, and read once the sub-agent returns.
    let result_slot: runtime_ctx::SubagentResultSlot = Arc::new(tokio::sync::Mutex::new(
        runtime_ctx::SubagentResult::default(),
    ));
    let result_slot_for_scope = result_slot.clone();
    // Slot the sub-agent writes its current execution phase into; the wait
    // loop reads it to annotate the heartbeat line ("… · calling model").
    let phase_slot = runtime_ctx::new_subagent_progress_slot();
    let phase_slot_for_scope = phase_slot.clone();
    let phase_slot_for_backend = phase_slot.clone();
    let wrap_up_signal = wrap_up_lead_time.map(|_| Arc::new(AtomicBool::new(false)));
    let wrap_up_signal_for_scope = wrap_up_signal.clone();

    // External inputs are frozen before the driver's callback owns the app.
    let backend_cwd = if prepared.inherit.cwd {
        inherited_cwd_dir
            .clone()
            .or_else(|| crate::ai::driver::runtime_ctx::effective_cwd().ok())
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        private_cwd_dir.clone().unwrap_or_else(std::env::temp_dir)
    };
    let backend_cancel = subagent_cancel.clone();
    let backend_workspace_allowed = prepared.inherit.cwd;
    let backend_sandbox = prepared.backend_sandbox;
    let backend_model = prepared.backend_model.clone();
    let backend_reasoning_effort = log_reasoning_effort.clone();
    let subagent_image_files = prepared.image_files.clone();
    let continuation = backend.continuation(&task_tools::ContinueContext {
        continue_from: prepared.backend_continue_from.as_deref(),
        parent_history: &parent_history_path,
        prompt: &prompt,
    });
    let backend_result_slot = result_slot.clone();
    let kernel_result_slot = result_slot.clone();
    let backend_session_slot: task_tools::backend_session::SessionSlot =
        Arc::new(std::sync::Mutex::new(None));
    let backend_session_slot_for_run = backend_session_slot.clone();
    let task_id_for_run = task_id.clone();

    let inner_fut = async move {
        let mut subagent_app = subagent_app;
        crate::ai::tools::registry::common::clear_tool_cancel();
        let events = task_tools::Events {
            phase_slot: Some(phase_slot_for_backend),
            session_slot: Some(backend_session_slot_for_run.clone()),
        };
        let outcome = match continuation {
            Err(error) => task_tools::Outcome::failed(
                error,
                &events,
                backend.descriptor().text.default_progress,
            ),
            Ok(continuation) => {
                if backend.descriptor().supports_resume {
                    task_tools::backend_session::track_session_slot(
                        backend_id,
                        &task_id_for_run,
                        backend_session_slot_for_run.clone(),
                    );
                }
                let (resume_session, prompt, side_note_files) = continuation.into_parts();
                let context = match execution_mode {
                    task_tools::ExecutionMode::External => {
                        task_tools::RunContext::External(task_tools::ExternalSubagentSpec {
                            prompt,
                            cwd: backend_cwd,
                            workspace_allowed: backend_workspace_allowed,
                            backend_sandbox,
                            model: backend_model,
                            skills: crate::ai::skills::render_external_skill_context(
                                task_skill_manifests_for_spawn.as_slice(),
                                &runtime_ctx::active_skill_names(),
                            ),
                            agent_prompt,
                            resume_session,
                            side_note_files,
                            reasoning_effort: backend_reasoning_effort,
                            image_files: subagent_image_files,
                            phase_slot: events.phase_slot.clone(),
                        })
                    }
                    task_tools::ExecutionMode::KernelDriver => {
                        task_tools::RunContext::kernel(move |events, _cancel| {
                            Box::pin(async move {
                                let run = turn_runtime::run_turn(
                                    &mut subagent_app,
                                    &task_mcp_for_spawn,
                                    task_skill_manifests_for_spawn.as_slice(),
                                    usize::MAX,
                                    prompt,
                                    String::new(),
                                    Vec::new(),
                                    model,
                                    None,
                                    None,
                                    false,
                                    false,
                                );
                                let result = if let Some(spec) = auto_model_fallback {
                                    runtime_ctx::AUTO_MODEL_FALLBACK.scope(spec, run).await
                                } else {
                                    run.await
                                }
                                .map_err(|error| format!("{error}"));
                                let captured = kernel_result_slot.lock().await.clone();
                                let progress_snapshot = events
                                    .phase_slot
                                    .as_ref()
                                    .and_then(runtime_ctx::subagent_progress_state_snapshot);
                                task_tools::Outcome {
                                    execution_error: result.err(),
                                    parent_payload: captured.parent_payload,
                                    validation_body: captured.final_assistant_text,
                                    progress: progress_snapshot
                                        .as_ref()
                                        .map(|snapshot| snapshot.display_status_line())
                                        .unwrap_or_else(|| default_progress.to_string()),
                                    ..task_tools::Outcome::default()
                                }
                            })
                        })
                    }
                };
                backend.run(context, events, backend_cancel).await
            }
        };
        // External failures retain the existing empty-body contract; kernel
        // evidence remains in the driver's result slot for recovery below.
        if outcome.execution_error.is_none()
            || execution_mode == task_tools::ExecutionMode::KernelDriver
        {
            let mut guard = backend_result_slot.lock().await;
            guard.parent_payload = outcome.parent_payload;
            guard.final_assistant_text = outcome.validation_body;
        }
        if let Some(session) = outcome.backend_session {
            *backend_session_slot_for_run
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) = Some(session);
        }
        let result = outcome.execution_error.map_or(Ok(()), Err);
        let _ = tx.send(result.clone());
        result
    };

    let mut wrapped: BoxedSubagentFuture = Box::pin(inner_fut);
    let persona_memory_path = spawn_driver_ctx.app_proto.current_persona_memory_file();

    // Always install the result slot scope so `finalize_turn` can publish
    // the answer back to us regardless of inherit settings. Also install the
    // phase slot so the sub-agent's `run_turn` can report its current phase.
    wrapped =
        Box::pin(runtime_ctx::PERSONA_MEMORY_PATH.scope(persona_memory_path.clone(), wrapped));
    wrapped = Box::pin(runtime_ctx::SUBAGENT_PHASE.scope(phase_slot_for_scope, wrapped));
    if let Some(wrap_up_signal) = wrap_up_signal_for_scope {
        wrapped = Box::pin(runtime_ctx::SUBAGENT_WRAP_UP_SIGNAL.scope(wrap_up_signal, wrapped));
    }
    wrapped = Box::pin(runtime_ctx::SUBAGENT_RESULT_SLOT.scope(result_slot_for_scope, wrapped));
    // Scope the spawned future, including finalization and result publication. The parent's
    // block_in_place calls only wait for this task; they do not execute the child turn.
    wrapped = scope_sync_subagent_parent_policy(parent_agent_team_mode, wrapped);
    wrapped = Box::pin(runtime_ctx::SUBAGENT_DEPTH.scope(child_depth, wrapped));
    if execution_mode == task_tools::ExecutionMode::External {
        wrapped = Box::pin(runtime_ctx::SUBAGENT_TASK_ID.scope(task_id.clone(), wrapped));
    }

    let mut memory_merge = None;
    if let Some(mem_path) = private_memory_path {
        // Sub-agent memory is private by default: merge whitelisted entries back into the main file
        let main_path = persona_memory_path;
        let private_for_merge = mem_path.clone();
        wrapped = Box::pin(runtime_ctx::SUBAGENT_MEMORY_PATH.scope(mem_path, wrapped));
        memory_merge = Some((private_for_merge, main_path));
    }

    if let Some(scratch) = private_cwd_dir {
        wrapped = Box::pin(runtime_ctx::SUBAGENT_CWD.scope(scratch, wrapped));
    }
    if let Some(dir) = inherited_cwd_dir {
        wrapped = Box::pin(runtime_ctx::SUBAGENT_CWD.scope(dir, wrapped));
    }

    wrapped = suppress_subagent_terminal_output(wrapped);

    let memory_merge_error = Arc::new(std::sync::Mutex::new(None));
    let memory_merge_error_for_task = memory_merge_error.clone();
    let guarded = async move {
        let mut history_cleanup = history_cleanup;
        let outcome = wrapped.await;
        // Retain history on execution failure so the parent can recover partial evidence
        // even when the child did not publish a final answer.
        if outcome.is_err() {
            history_cleanup
                .preserve_on_drop
                .store(true, Ordering::Release);
        }
        if let Some((private_memory, main_memory)) = memory_merge {
            match crate::ai::tools::service::memory::merge_subagent_whitelist(
                &private_memory,
                &main_memory,
            ) {
                Ok(_) => {}
                Err(error) => {
                    history_cleanup.preserve_memory();
                    *memory_merge_error_for_task
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner()) = Some(error);
                }
            }
        }
    };
    let subagent_handle = tokio::spawn(runtime_ctx::DRIVER_CTX.scope(spawn_driver_ctx, guarded));

    // Register the sub-agent's private cancel flag in the foreground sub-agent registry: on
    // Ctrl+C the SIGINT handler preferentially cancels the top-of-stack sub-agent (by flipping
    // this flag) instead of shutting down the main agent. The guard unregisters automatically
    // when this function returns, so stale entries never leak.
    let _foreground_guard =
        crate::ai::driver::signal::ForegroundSubagentGuard::register(subagent_cancel.clone());

    // Wait on result delivery, interrupt notifications, and the hard timeout.
    // Heartbeat and optional wrap-up deadlines also wake the wait loop.
    //
    // The atomic flag is only a condition check, not a wake-up mechanism; every normal path that
    // writes cancel/shutdown must call signal_request_interrupt()/request_shutdown() to send Notify.
    let join_result: Result<Result<(), String>, String> = tokio::task::block_in_place(|| {
        tokio::runtime::Handle::current().block_on(wait_for_sync_task_completion_with_wrap_up(
            rx,
            wait_shutdown,
            wait_cancel,
            phase_slot.clone(),
            started,
            hard_timeout,
            wrap_up_lead_time,
            wrap_up_signal,
        ))
    });
    if join_result.is_err() {
        subagent_cancel.store(true, Ordering::Release);
        // Preserve recovery evidence before aborting; the guard observes this flag on Drop.
        preserve_history_on_timeout.store(true, Ordering::Release);
        subagent_handle.abort();
    }
    // `abort` only sends a cancel request; the DB, which the task may still be writing to, must
    // not be deleted until the task has actually exited.
    let _ =
        tokio::task::block_in_place(|| tokio::runtime::Handle::current().block_on(subagent_handle));

    let duration = started.elapsed();
    let elapsed_secs = duration.as_secs_f64();

    // Recover partial work only after the spawned task has exited and its guard has
    // attempted to preserve history. Missing snapshots still produce a diagnostic.
    let failure_phase = phase_slot
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone();
    match &join_result {
        Err(timeout_error) => publish_recovery_evidence(
            &child_history,
            &result_slot,
            timeout_error,
            &format!("{failure_phase:?}"),
        ),
        Ok(Err(failure_error)) => publish_recovery_evidence(
            &child_history,
            &result_slot,
            failure_error,
            &format!("{failure_phase:?}"),
        ),
        Ok(Ok(())) => {}
    }

    let captured_result = result_slot
        .try_lock()
        .ok()
        .map(|guard| guard.clone())
        .unwrap_or_default();
    let mut captured_output = captured_result.parent_payload;
    let response_for_validation = captured_result.final_assistant_text;
    let backend_session = task_tools::backend_session::captured_session(&backend_session_slot);
    let memory_merge_error = memory_merge_error
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .take();

    let (mut status, mut error) = match (join_result, memory_merge_error) {
        (Ok(Ok(())), Some(error)) => ("FAILED", Some(error)),
        (Ok(Ok(())), None) => ("COMPLETED", None),
        (Ok(Err(err)), _) => ("FAILED", Some(err)),
        (Err(err), _) => (subagent_wait_error_status(&err), Some(err)),
    };
    if status == "COMPLETED" {
        match task_tools::parse_subagent_handoff(&response_for_validation) {
            Ok(Some(handoff)) => {
                status = "BLOCKED";
                error = Some(format!("{}: {}", handoff.kind.as_str(), handoff.reason));
                captured_output = handoff.suggested_action.unwrap_or_default();
            }
            Ok(None) => {}
            Err(parse_error) => {
                status = "FAILED";
                error = Some(parse_error);
            }
        }
    }
    if status == "COMPLETED"
        && let Err(validation_error) = task_tools::validate_subagent_response(
            response_schema.as_ref(),
            &response_for_validation,
        )
    {
        status = "FAILED";
        error = Some(validation_error);
    }
    let verification = (status == "COMPLETED")
        .then(|| {
            task_tools::extract_task_verification(
                &response_for_validation,
                response_schema.as_ref(),
            )
        })
        .flatten();
    let backend_session =
        task_tools::backend_session::record_session(backend_id, &task_id, backend_session);
    let mut rendered = format_subagent_output(
        status,
        &log_description,
        &log_agent_name,
        &log_model,
        log_reasoning_effort.as_deref(),
        elapsed_secs,
        &log_selection_explanation,
        &captured_output,
        error.as_deref(),
        backend_session.as_deref(),
    );
    if let Some(verification) = &verification {
        rendered.push('\n');
        rendered.push_str(&verification.inline_assessment());
    }
    let content = format!("[task_id={task_id}]\n{rendered}");
    let report = verification.map(|verification| task_tools::TaskReportTask {
        task_id: Some(task_id.clone()),
        description: log_description.clone(),
        agent: log_agent_name.clone(),
        model: log_model.clone(),
        backend: Some(backend_id.as_str().to_string()),
        reasoning_effort: log_reasoning_effort.clone(),
        status: status.to_ascii_lowercase(),
        elapsed_ms: Some(task_tools::duration_ms(duration)),
        output: Some(captured_output),
        error,
        verification: Some(verification),
        selection_explanation: Some(log_selection_explanation),
        ..task_tools::TaskReportTask::default()
    });
    let evidence = history::DeliveredTaskEvidence {
        task_id: &task_id,
        description: &log_description,
        agent_name: &log_agent_name,
        model: &log_model,
        status: &status.to_ascii_lowercase(),
        payload: &content,
    };
    match report.as_ref() {
        Some(report) => history::record_delivered_task_evidence_with_report(
            ctx.app_proto.config.history_file.as_path(),
            &ctx.app_proto.session_id,
            evidence,
            Some(report),
        ),
        None => history::record_delivered_task_evidence(
            ctx.app_proto.config.history_file.as_path(),
            &ctx.app_proto.session_id,
            evidence,
        ),
    }
    .map_err(|error| format!("failed to persist foreground subagent evidence: {error}"))?;
    Ok(ToolResult {
        task_report: report.map(task_tools::TaskReport::for_task),
        tool_call_id: tool_call_id.to_string(),
        content,
    })
}

async fn wait_for_sync_task_completion(
    rx: tokio::sync::oneshot::Receiver<Result<(), String>>,
    parent_shutdown: Arc<AtomicBool>,
    parent_cancel: Arc<AtomicBool>,
    phase_slot: runtime_ctx::SubagentPhaseSlot,
    started: Instant,
    hard_timeout: Duration,
) -> Result<Result<(), String>, String> {
    wait_for_sync_task_completion_with_wrap_up(
        rx,
        parent_shutdown,
        parent_cancel,
        phase_slot,
        started,
        hard_timeout,
        None,
        None,
    )
    .await
}

async fn wait_for_sync_task_completion_with_wrap_up(
    mut rx: tokio::sync::oneshot::Receiver<Result<(), String>>,
    parent_shutdown: Arc<AtomicBool>,
    parent_cancel: Arc<AtomicBool>,
    phase_slot: runtime_ctx::SubagentPhaseSlot,
    started: Instant,
    hard_timeout: Duration,
    wrap_up_lead_time: Option<Duration>,
    wrap_up_signal: Option<runtime_ctx::SubagentWrapUpSignal>,
) -> Result<Result<(), String>, String> {
    // The heartbeat is shown only on an interactive TTY: it uses `\r` + line clearing for
    // single-line in-place refresh, and those control sequences would pollute output when piped
    // or redirected, so non-TTY is disabled entirely.
    let show_heartbeat = std::io::IsTerminal::is_terminal(&std::io::stdout());
    let wait_for_result = async {
        let mut wrap_up_deadline = wrap_up_lead_time.zip(wrap_up_signal).map(|(lead, signal)| {
            (
                Box::pin(tokio::time::sleep(hard_timeout.saturating_sub(lead))),
                signal,
            )
        });
        let interrupt_notify = crate::ai::driver::signal::request_interrupt_notify();
        let mut heartbeat = tokio::time::interval(SUBAGENT_HEARTBEAT_INTERVAL);
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // The first tick of the interval is ready immediately; consume it first so the first
        // heartbeat appears one interval later, avoiding a flicker when the subagent emits its
        // first packet quickly.
        heartbeat.tick().await;
        let mut heartbeat_visible = false;
        loop {
            if parent_shutdown.load(Ordering::Relaxed) {
                clear_heartbeat_line(show_heartbeat, &mut heartbeat_visible);
                return Err("subagent task aborted: parent shutdown requested".to_string());
            }
            if parent_cancel.load(Ordering::Relaxed) {
                clear_heartbeat_line(show_heartbeat, &mut heartbeat_visible);
                return Err("subagent task aborted: stream cancel requested".to_string());
            }

            // Register the Notify future before re-checking the atomic, so a signal arriving
            // between the check and the registration cannot be lost.
            let notified = interrupt_notify.notified();
            if parent_shutdown.load(Ordering::Relaxed) || parent_cancel.load(Ordering::Relaxed) {
                continue;
            }

            tokio::select! {
                biased;
                res = &mut rx => {
                    clear_heartbeat_line(show_heartbeat, &mut heartbeat_visible);
                    return match res {
                        Ok(inner) => Ok(inner),
                        Err(e) => Err(format!(
                            "subagent task channel closed before result: {e}"
                        )),
                    };
                }
                _ = async {
                    match wrap_up_deadline.as_mut() {
                        Some((deadline, _)) => deadline.as_mut().await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    let (_, signal) = wrap_up_deadline
                        .take()
                        .expect("wrap-up deadline must exist when it fires");
                    signal.store(true, Ordering::Release);
                }
                _ = notified => {
                    continue;
                }
                _ = heartbeat.tick(), if show_heartbeat => {
                    let phase = runtime_ctx::subagent_progress_snapshot(&phase_slot)
                        .unwrap_or_default();
                    print_heartbeat_line(started.elapsed(), &phase);
                    heartbeat_visible = true;
                }
            }
        }
    };

    match tokio::time::timeout(hard_timeout, wait_for_result).await {
        Ok(result) => result,
        Err(_) => Err(format!(
            "subagent task exceeded hard timeout of {}s",
            hard_timeout.as_secs()
        )),
    }
}

/// Maximum number of published audit checkpoints retained in a recovery payload.
const TIMEOUT_RECOVERY_MAX_CHECKPOINTS: usize = 6;

/// Appends the audit progress protocol to a subagent prompt that does not carry it yet, so an
/// audit child publishes `AUDIT_CHECKPOINT` records whatever launched it. The `/audit` command
/// already embeds the protocol in its instruction, and a second pass must not duplicate it.
fn inject_audit_progress_protocol(prompt: &str) -> String {
    if prompt.contains("<audit_progress_protocol>") {
        return prompt.to_string();
    }
    format!(
        "{prompt}\n\n{}",
        crate::ai::driver::commands::audit::AUDIT_PROGRESS_PROTOCOL
    )
}

const TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS: usize = 600;

/// Collects the `AUDIT_CHECKPOINT:` records already published by a sub-agent that was cut short.
///
/// Recover report-shaped records for findings and completed branches alongside
/// the raw tail excerpt. Only published assistant content is scanned; reasoning
/// drafts are excluded. These records remain assistant-authored evidence.
/// Duplicates move to the newest position, and only the newest few survive so a
/// runaway auditor cannot flood the recovery payload.
fn extract_audit_checkpoint_records(messages: &[history::Message]) -> Vec<String> {
    let mut records: Vec<String> = Vec::new();
    for message in messages {
        // Assistant messages only: the audit prompt (a user message) and tool output can both
        // contain the protocol's literal placeholder record, and republishing that as a partial
        // finding would invent evidence.
        if message.role != "assistant" {
            continue;
        }
        let text = crate::ai::history::value_to_string(&message.content);
        for line in text.lines() {
            let trimmed = line.trim();
            let trimmed = ["- ", "* ", "> ", "# "]
                .iter()
                .find_map(|marker| trimmed.strip_prefix(marker))
                .map(str::trim_start)
                .unwrap_or(trimmed);
            let Some(record) = trimmed.strip_prefix("AUDIT_CHECKPOINT:") else {
                continue;
            };
            let record = record.trim();
            if record.is_empty() {
                continue;
            }
            let mut record = format!("AUDIT_CHECKPOINT: {record}");
            if record.chars().count() > TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS {
                record = record
                    .chars()
                    .take(TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS - 1)
                    .collect();
                record.push('…');
            }
            // Re-publishing a record moves it to the newest position, so the window below keeps
            // the checkpoints emitted closest to the cut and never evicts the freshest emission.
            if let Some(position) = records.iter().position(|existing| existing == &record) {
                records.remove(position);
            }
            records.push(record);
        }
    }
    if records.len() > TIMEOUT_RECOVERY_MAX_CHECKPOINTS {
        records.drain(..records.len() - TIMEOUT_RECOVERY_MAX_CHECKPOINTS);
    }
    records
}

/// Fill an empty result slot with bounded evidence from preserved child history.
/// Include a diagnostic when recovery cannot read that history.
fn publish_recovery_evidence(
    child_history: &Path,
    result_slot: &runtime_ctx::SubagentResultSlot,
    failure_error: &str,
    phase: &str,
) {
    let preserved = history::preserved_subagent_history_path(child_history);
    // Read the recent messages (including tool output) as recoverable evidence; even a read
    // failure must still publish a structured diagnosis so the hard timeout never degrades into
    // an empty result with no context.
    let (excerpt, checkpoints, extraction_error) = if preserved.exists() {
        match history::build_message_arr(TIMEOUT_RECOVERY_TAIL_MESSAGES, &preserved) {
            Ok(messages) => (
                history::messages_to_markdown_capped(
                    &messages,
                    &preserved.to_string_lossy(),
                    TIMEOUT_RECOVERY_MAX_CHARS,
                ),
                extract_audit_checkpoint_records(&messages),
                None,
            ),
            Err(error) => (String::new(), Vec::new(), Some(error.to_string())),
        }
    } else {
        (
            String::new(),
            Vec::new(),
            Some("preserved child history was not found".to_string()),
        )
    };
    let payload = format_timeout_recovery_payload(
        failure_error,
        phase,
        &preserved,
        excerpt.trim(),
        &checkpoints,
        extraction_error.as_deref(),
    );
    if let Ok(mut guard) = result_slot.try_lock() {
        if guard.parent_payload.trim().is_empty() && guard.final_assistant_text.trim().is_empty() {
            guard.parent_payload = payload;
        }
    }
}

fn format_timeout_recovery_payload(
    failure_error: &str,
    phase: &str,
    preserved: &Path,
    excerpt: &str,
    checkpoints: &[String],
    extraction_error: Option<&str>,
) -> String {
    // Classify the recovery status from the error text so the parent (and the terminal renderer)
    // can tell a hard timeout, a cancel/interrupt, and a plain subagent failure apart.
    let status = if failure_error.contains("exceeded hard timeout") {
        "timed_out"
    } else if failure_error.contains("aborted") || failure_error.contains("cancel") {
        "interrupted"
    } else {
        "failed"
    };
    let evidence = if excerpt.is_empty() {
        "No non-empty message was recovered; use the diagnostic and the preserved path below to continue from here."
    } else {
        excerpt
    };
    let extraction = extraction_error
        .map(|error| format!("\nhistory_extraction_error: {error}"))
        .unwrap_or_default();
    // Put published checkpoints before raw context so the parent can locate
    // partial findings and coverage gaps.
    let checkpoint_section = if checkpoints.is_empty() {
        String::new()
    } else {
        format!(
            "\n## AUDIT_CHECKPOINT records (partial findings published before the cut)\n\n{}",
            checkpoints.join("\n")
        )
    };
    format!(
        "SUBAGENT_TIMEOUT_RECOVERY_V1\nstatus: {status}\nerror: {failure_error}\nlast_phase: {phase}\npreserved_child_history: {}{extraction}{checkpoint_section}\n\n## Work completed before the interruption (recovery excerpt)\n\n{evidence}\n\nThis is stage-by-stage evidence, not a complete audit conclusion; continue from it instead of starting over.",
        preserved.display(),
    )
}

/// Builds a subagent heartbeat that occupies at most one physical terminal line. Long paths,
/// plan and other phase details must be truncated to the current terminal width, otherwise the
/// terminal auto-wraps and the next `\r` can only overwrite the last line, so stale state
/// accumulates over time.
fn render_heartbeat_line(elapsed: Duration, phase: &str) -> String {
    let secs = elapsed.as_secs();
    let phase = phase.trim();
    let line = if phase.is_empty() {
        format!("⏳ subagent running… {secs}s (Ctrl+C to cancel)")
    } else {
        format!("⏳ subagent running… {secs}s · {phase} (Ctrl+C to cancel)")
    };
    crate::ai::stream::clamp_line_to_terminal_row_with_reserve(&line, 0)
}

/// Refreshes a single subagent heartbeat line in place (no newline). Uses `\r` to return to the
/// line start plus `\x1b[2K` to clear the whole line, so repeated heartbeats occupy the same
/// line; rendered dim so it does not distract.
fn print_heartbeat_line(elapsed: Duration, phase: &str) {
    use std::io::Write;
    // The side-note composer owns the footer row while open: skip the in-place
    // heartbeat so its bare `\r\x1b[2K` cannot displace the output cursor or
    // erase/misplace the DECSTBM-reserved composer.
    if crate::ai::stream::side_note_input::side_note_composer_active() {
        return;
    }
    let line = render_heartbeat_line(elapsed, phase);
    print!("\r\x1b[2K\x1b[2m{line}\x1b[0m");
    let _ = std::io::stdout().flush();
}

/// Clear the heartbeat on result delivery or cancellation so it does not share
/// a line with subsequent foreground output.
fn clear_heartbeat_line(show_heartbeat: bool, heartbeat_visible: &mut bool) {
    if show_heartbeat && *heartbeat_visible {
        // Same ownership rule as `print_heartbeat_line`: never clear while the
        // composer owns the footer row; just drop the flag so a later clear does
        // not erase a row it never drew.
        if crate::ai::stream::side_note_input::side_note_composer_active() {
            *heartbeat_visible = false;
            return;
        }
        use std::io::Write;
        print!("\r\x1b[2K");
        let _ = std::io::stdout().flush();
        *heartbeat_visible = false;
    }
}

/// Build the textual representation returned to the parent agent. Always
/// includes the captured sub-agent output when available, so the parent
/// actually sees what the sub-agent produced instead of just a status
/// header.
fn format_subagent_output(
    status: &str,
    description: &str,
    agent: &str,
    model: &str,
    reasoning_effort: Option<&str>,
    elapsed_secs: f64,
    selection_explanation: &str,
    captured_output: &str,
    error: Option<&str>,
    backend_session: Option<&str>,
) -> String {
    let mut parts = vec![format!(
        "[Task: {} via {} @ {}] {} after {:.1}s",
        description,
        agent,
        task_tools::format_subagent_model_label(model, reasoning_effort),
        status,
        elapsed_secs
    )];
    if !selection_explanation.is_empty() {
        parts.push(selection_explanation.to_string());
    }
    if let Some(err) = error
        && !err.trim().is_empty()
    {
        parts.push(format!("Error: {}", err));
    }
    let trimmed_output = captured_output.trim();
    if !trimmed_output.is_empty() {
        parts.push(trimmed_output.to_string());
    } else {
        parts.push("(subagent did not produce any final assistant text)".to_string());
    }
    if let Some(session) = backend_session
        && !session.trim().is_empty()
    {
        parts.push(task_tools::backend_session_footer(session));
    }
    if status == "BLOCKED" {
        parts.push(task_tools::SUBAGENT_BLOCKED_PARENT_GUIDANCE.to_string());
    }
    parts.push(task_tools::SUBAGENT_PARENT_SUMMARY_REMINDER.to_string());
    parts.join("\n")
}

fn subagent_wait_error_status(err: &str) -> &'static str {
    let err = err.to_ascii_lowercase();
    if err.contains("hard timeout") {
        "TIMED_OUT"
    } else if err.contains("aborted") || err.contains("cancel") {
        "CANCELLED"
    } else {
        "FAILED"
    }
}

fn subagent_history_path(base: &std::path::Path, task_id: &str) -> PathBuf {
    crate::ai::driver::process_context::history_path_with_suffix(
        base,
        &format!(".subagent-{task_id}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sync_dispatch_passes_selected_agent_prompt() {
        use crate::ai::mcp::McpClient;
        use task_tools::external_backend_test_support::{
            PromptCaptureBackend, isolate_dispatch_test, selected_agent_manifests,
        };

        if isolate_dispatch_test(
            "ai::driver::tools::sync_task::tests::sync_dispatch_passes_selected_agent_prompt",
        ) {
            return;
        }
        let _env_guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let backend = PromptCaptureBackend::new();
        for requested_agent in [Some("prompt-worker"), None] {
            let expected_name = requested_agent.unwrap_or("build");
            let app = backend.app();
            app.os.lock().unwrap().begin_foreground(
                "parent".into(),
                "capture selected agent".into(),
                10,
                8,
                None,
            );
            let manifests = selected_agent_manifests();
            let selected = manifests
                .iter()
                .find(|agent| agent.name == expected_name)
                .unwrap();
            let agent_prompt = selected.build_system_prompt().trim().to_string();
            let other_prompt = manifests
                .iter()
                .find(|agent| agent.name != expected_name)
                .unwrap()
                .prompt
                .trim()
                .to_string();
            let mut args = serde_json::json!({
                "description": "Capture selected agent",
                "prompt": "Perform the requested task.",
                "model": app.current_model,
                "backend": "traecli",
                "backend_model": "test-model",
                "inherit": "cwd,skills,memory",
            });
            if let Some(agent) = requested_agent {
                args["agent"] = serde_json::json!(agent);
            }
            let context = DriverContext::from_app_snapshot(
                &app,
                Arc::new(std::sync::Mutex::new(McpClient::new())),
                Arc::new(Vec::new()),
                manifests,
            );
            runtime_ctx::TURN_IDENTITY
                .scope(
                    (app.session_id.clone(), 0usize),
                    runtime_ctx::DRIVER_CTX.scope(
                        context,
                        runtime_ctx::SUBAGENT_CWD.scope(backend.root.clone(), async {
                            let prepared = task_tools::prepare_subagent_task(&args).unwrap();
                            assert_eq!(prepared.agent_name, expected_name);
                            let result = super::execute_sync_task_with_pre_timeout_wrap_up(
                                "capture-agent-prompt",
                                &args,
                                Duration::from_secs(5),
                                None,
                            )
                            .unwrap();
                            assert!(result.content.contains("COMPLETED"), "{}", result.content);
                            assert!(result.content.contains(expected_name), "{}", result.content);
                            let captured = backend.captured_prompt();
                            let expected_prefix = format!(
                                "## Agent instructions\n<agent_instructions>\n{agent_prompt}\n</agent_instructions>\n"
                            );
                            assert!(captured.starts_with(&expected_prefix), "{captured}");
                            assert!(captured.contains(&prepared.prompt), "{captured}");
                            assert!(!captured.contains(&other_prompt), "{captured}");
                            assert_eq!(captured.matches("## Agent instructions\n").count(), 1);
                        }),
                    ),
                )
                .await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sync_task_parent_policy_captures_parent_before_fork_and_scopes_child() {
        let _env_guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());

        // Exercise the sync fork/spawn/blocking boundary without a model request. The
        // kernel_parent_policy_* tests in finalize.rs verify the selected formatter's output.
        for team_parent in [true, false] {
            let mut app = crate::ai::middleware::test_util::test_app();
            // A session default alone must not override the caller's active mode.
            app.session_default_skills = vec!["agent-team".to_string()];
            let parent = DriverContext::new(
                app,
                Arc::new(std::sync::Mutex::new(crate::ai::mcp::McpClient::new())),
                Arc::new(Vec::new()),
                Arc::new(Vec::new()),
            );
            let (child_app, parent_agent_team_mode) =
                runtime_ctx::DRIVER_CTX.sync_scope(parent.clone(), || {
                    runtime_ctx::set_active_skill_names(if team_parent {
                        vec!["agent-team".to_string()]
                    } else {
                        Vec::new()
                    });
                    fork_sync_subagent_with_parent_policy(&parent)
                });
            assert_eq!(parent_agent_team_mode, team_parent);
            assert!(child_app.session_default_skills.is_empty());
            let child = DriverContext::new(
                child_app,
                parent.mcp_client.clone(),
                parent.skill_manifests.clone(),
                parent.agent_manifests.clone(),
            );

            for expected_result in [Ok(()), Err("unchanged sync kernel error".to_string())] {
                let result_slot: runtime_ctx::SubagentResultSlot = Arc::new(
                    tokio::sync::Mutex::new(runtime_ctx::SubagentResult::default()),
                );
                let child_result = expected_result.clone();
                let run: BoxedSubagentFuture = Box::pin(async move {
                    tokio::task::yield_now().await;
                    assert!(!task_tools::is_agent_team_mode());
                    assert_eq!(
                        turn_runtime::SUBAGENT_PARENT_AGENT_TEAM_MODE.with(|mode| *mode),
                        team_parent,
                    );
                    assert!(!runtime_ctx::terminal_output_enabled());
                    runtime_ctx::publish_subagent_result(
                        "unchanged parent payload",
                        "{\"ok\":true}",
                    )
                    .await;
                    child_result
                });
                let wrapped = scope_sync_subagent_parent_policy(parent_agent_team_mode, run);
                let wrapped = suppress_subagent_terminal_output(wrapped);
                let handle = tokio::spawn(runtime_ctx::DRIVER_CTX.scope(
                    child.clone(),
                    runtime_ctx::SUBAGENT_RESULT_SLOT.scope(result_slot.clone(), wrapped),
                ));
                let result = tokio::task::block_in_place(|| {
                    tokio::runtime::Handle::current().block_on(handle)
                })
                .expect("child should finish without panicking");
                assert_eq!(result, expected_result);
                let captured = result_slot.lock().await;
                assert_eq!(captured.parent_payload, "unchanged parent payload");
                assert_eq!(captured.final_assistant_text, "{\"ok\":true}");
                task_tools::validate_subagent_response(
                    Some(&serde_json::json!({
                        "type": "object",
                        "required": ["ok"],
                        "properties": { "ok": { "type": "boolean" } },
                    })),
                    &captured.final_assistant_text,
                )
                .expect("validation should still receive the original final answer");
                assert!(
                    turn_runtime::SUBAGENT_PARENT_AGENT_TEAM_MODE
                        .try_with(|_| ())
                        .is_err()
                );
                assert!(runtime_ctx::terminal_output_enabled());
            }

            for panic_child in [false, true] {
                let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
                let run: BoxedSubagentFuture = Box::pin(async move {
                    assert_eq!(
                        turn_runtime::SUBAGENT_PARENT_AGENT_TEAM_MODE.with(|mode| *mode),
                        team_parent,
                    );
                    ready_tx.send(()).expect("parent should still wait");
                    if panic_child {
                        panic!("expected sync parent policy test panic");
                    }
                    std::future::pending::<Result<(), String>>().await
                });
                let handle = tokio::spawn(runtime_ctx::DRIVER_CTX.scope(
                    child.clone(),
                    scope_sync_subagent_parent_policy(parent_agent_team_mode, run),
                ));
                ready_rx.await.expect("child should enter the policy scope");
                if !panic_child {
                    handle.abort();
                }
                let error = tokio::task::block_in_place(|| {
                    tokio::runtime::Handle::current().block_on(handle)
                })
                .expect_err("child should be cancelled or panic");
                assert_eq!(error.is_panic(), panic_child);
                assert_eq!(error.is_cancelled(), !panic_child);
                assert!(
                    turn_runtime::SUBAGENT_PARENT_AGENT_TEAM_MODE
                        .try_with(|_| ())
                        .is_err()
                );
            }
            runtime_ctx::DRIVER_CTX.sync_scope(parent, || {
                assert_eq!(task_tools::is_agent_team_mode(), team_parent);
            });
        }
    }

    #[test]
    fn subagent_effort_accepts_the_reasoning_floor_and_keeps_the_shared_tiers() {
        // The dispatch contract is internal: it may ask for the "none" floor that the
        // user-facing tier table deliberately leaves to the CLI.
        assert_eq!(
            parse_subagent_reasoning_effort("none"),
            Some(crate::ai::provider::ReasoningEffort::None)
        );
        assert_eq!(
            parse_subagent_reasoning_effort(" None "),
            Some(crate::ai::provider::ReasoningEffort::None)
        );
        assert_eq!(
            parse_subagent_reasoning_effort("minimal"),
            Some(crate::ai::provider::ReasoningEffort::Minimal)
        );
        assert_eq!(parse_subagent_reasoning_effort("off"), None);
        assert_eq!(parse_subagent_reasoning_effort("bogus"), None);
    }

    #[test]
    fn subagent_override_distinguishes_off_from_a_graded_tier() {
        assert_eq!(parse_subagent_reasoning_override("off"), Some(None));
        assert_eq!(parse_subagent_reasoning_override(" OFF "), Some(None));
        assert_eq!(
            parse_subagent_reasoning_override("none"),
            Some(Some(crate::ai::provider::ReasoningEffort::None))
        );
        assert_eq!(
            parse_subagent_reasoning_override("minimal"),
            Some(Some(crate::ai::provider::ReasoningEffort::Minimal))
        );
        assert_eq!(parse_subagent_reasoning_override("bogus"), None);
    }

    #[tokio::test]
    async fn sync_task_wait_signals_wrap_up_before_hard_timeout() {
        let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), String>>();
        let signal: runtime_ctx::SubagentWrapUpSignal = Arc::new(AtomicBool::new(false));
        let signal_for_wait = signal.clone();
        let phase_slot = runtime_ctx::new_subagent_progress_slot();
        let waiter = tokio::spawn(wait_for_sync_task_completion_with_wrap_up(
            rx,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            phase_slot,
            Instant::now(),
            Duration::from_millis(800),
            Some(Duration::from_millis(600)),
            Some(signal_for_wait),
        ));

        tokio::time::timeout(Duration::from_millis(600), async {
            while !signal.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("wrap-up signal should arrive before the hard timeout");
        tx.send(Ok(()))
            .expect("waiting child should still accept its completion");
        assert_eq!(waiter.await.expect("waiter should not panic"), Ok(Ok(())));
    }

    fn flags() -> (Arc<AtomicBool>, Arc<AtomicBool>) {
        (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        )
    }

    fn phase() -> runtime_ctx::SubagentPhaseSlot {
        runtime_ctx::new_subagent_progress_slot()
    }

    #[test]
    fn sync_task_heartbeat_is_safe_and_clamped_to_one_terminal_row() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        unsafe { std::env::set_var("COLUMNS", "48") };

        let slot = runtime_ctx::new_subagent_progress_slot();
        let phase = runtime_ctx::SUBAGENT_PHASE.sync_scope(slot.clone(), || {
            runtime_ctx::publish_subagent_phase(
                "using read_file · \x1b[2J/Users/example/a/very/long/path.rs\x07",
            );
            runtime_ctx::subagent_progress_snapshot(&slot).expect("progress should be published")
        });
        let line = render_heartbeat_line(Duration::from_secs(66), &phase);

        assert!(!phase.chars().any(char::is_control));
        assert!(!line.chars().any(char::is_control));
        assert!(
            line.ends_with('…'),
            "long heartbeat should be truncated: {line}"
        );
        assert!(unicode_width::UnicodeWidthStr::width(line.as_str()) <= 48);
        unsafe { std::env::remove_var("COLUMNS") };
    }

    #[tokio::test]
    async fn sync_task_subagent_future_suppresses_terminal_output() {
        assert!(runtime_ctx::terminal_output_enabled());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let fut: BoxedSubagentFuture = Box::pin(async move {
            let _ = tx.send(runtime_ctx::terminal_output_enabled());
            Ok(())
        });

        let _ = suppress_subagent_terminal_output(fut).await;

        assert!(
            !rx.await
                .expect("subagent future should report terminal state")
        );
        assert!(runtime_ctx::terminal_output_enabled());
    }

    #[tokio::test]
    async fn sync_task_wait_returns_subagent_result() {
        let (shutdown, cancel) = flags();
        let (tx, rx) = tokio::sync::oneshot::channel();
        tx.send(Ok(())).unwrap();

        let result = wait_for_sync_task_completion(
            rx,
            shutdown,
            cancel,
            phase(),
            Instant::now(),
            Duration::from_secs(1),
        )
        .await;

        assert_eq!(result, Ok(Ok(())));
    }

    #[tokio::test]
    async fn sync_task_wait_wakes_on_cancel_notify() {
        let _signal_guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        crate::ai::driver::signal::clear_request_interrupt();
        let (shutdown, cancel) = flags();
        let (_tx, rx) = tokio::sync::oneshot::channel();
        let cancel_for_trigger = cancel.clone();

        let waiter = tokio::spawn(wait_for_sync_task_completion(
            rx,
            shutdown,
            cancel,
            phase(),
            Instant::now(),
            Duration::from_secs(5),
        ));
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel_for_trigger.store(true, Ordering::Relaxed);
        crate::ai::driver::signal::signal_request_interrupt();

        let result = tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("sync task wait should wake from Notify")
            .expect("wait task should not panic");
        assert_eq!(
            result,
            Err("subagent task aborted: stream cancel requested".to_string())
        );
        crate::ai::driver::signal::clear_request_interrupt();
    }

    #[tokio::test]
    async fn sync_task_wait_respects_hard_timeout() {
        let (shutdown, cancel) = flags();
        let (_tx, rx) = tokio::sync::oneshot::channel();

        let result = wait_for_sync_task_completion(
            rx,
            shutdown,
            cancel,
            phase(),
            Instant::now(),
            Duration::from_millis(10),
        )
        .await;

        assert_eq!(
            result,
            Err("subagent task exceeded hard timeout of 0s".to_string())
        );
    }

    #[test]
    fn sync_task_formats_timeout_as_parent_visible_output() {
        let hard_timeout = Duration::from_secs(10 * 60);
        let timeout_error = format!(
            "subagent task exceeded hard timeout of {}s",
            hard_timeout.as_secs()
        );
        for effort in [None, Some("high")] {
            let output = format_subagent_output(
                subagent_wait_error_status(&timeout_error),
                "verify behavior",
                "build",
                "qwen3.7-max",
                effort,
                hard_timeout.as_secs_f64(),
                "model_reason=auto-selected",
                "",
                Some(&timeout_error),
                None,
            );

            let expected_header = if effort.is_some() {
                "[Task: verify behavior via build @ qwen3.7-max (effort: high)]"
            } else {
                "[Task: verify behavior via build @ qwen3.7-max]"
            };
            assert!(output.starts_with(expected_header));
            assert!(output.contains("TIMED_OUT"));
            assert!(output.contains(&format!("Error: {timeout_error}")));
            assert!(output.contains("(subagent did not produce any final assistant text)"));
            assert!(output.contains(task_tools::SUBAGENT_PARENT_SUMMARY_REMINDER));
        }
    }

    #[test]
    fn subagent_history_path_preserves_sqlite_extension() {
        let got = subagent_history_path(std::path::Path::new("/tmp/session.sqlite"), "abc123");

        assert_eq!(
            got,
            std::path::PathBuf::from("/tmp/session.subagent-abc123.sqlite")
        );
    }

    #[test]
    fn subagent_history_path_preserves_text_extension() {
        let got = subagent_history_path(std::path::Path::new("/tmp/session.txt"), "abc123");

        assert_eq!(
            got,
            std::path::PathBuf::from("/tmp/session.subagent-abc123.txt")
        );
    }

    #[test]
    fn inherited_sync_subagent_history_is_forked_from_parent() {
        let root =
            std::env::temp_dir().join(format!("ai-sync-history-fork-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let parent_path = root.join("session.sqlite");
        let child_path = subagent_history_path(&parent_path, "abc123");
        let parent = rusqlite::Connection::open(&parent_path).unwrap();
        parent
            .execute("CREATE TABLE evidence(value TEXT)", [])
            .unwrap();
        parent
            .execute("INSERT INTO evidence VALUES ('parent')", [])
            .unwrap();
        drop(parent);

        crate::ai::history::prepare_subagent_history(&parent_path, &child_path, true, true)
            .unwrap();

        let child = rusqlite::Connection::open(&child_path).unwrap();
        assert_eq!(
            child
                .query_row("SELECT value FROM evidence", [], |row| row
                    .get::<_, String>(0))
                .unwrap(),
            "parent"
        );
        child
            .execute("INSERT INTO evidence VALUES ('child')", [])
            .unwrap();
        drop(child);

        let parent = rusqlite::Connection::open(&parent_path).unwrap();
        assert_eq!(
            parent
                .query_row("SELECT COUNT(*) FROM evidence", [], |row| row
                    .get::<_, i64>(0))
                .unwrap(),
            1
        );
        drop(parent);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn sync_subagent_text_history_uses_text_backend() {
        let root =
            std::env::temp_dir().join(format!("ai-sync-text-history-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let parent_path = root.join("session.txt");
        let inherited_path = subagent_history_path(&parent_path, "inherited");
        let empty_path = subagent_history_path(&parent_path, "empty");
        std::fs::write(&parent_path, "user:parent evidence\n").unwrap();

        crate::ai::history::prepare_subagent_history(&parent_path, &inherited_path, true, true)
            .unwrap();
        crate::ai::history::prepare_subagent_history(&parent_path, &empty_path, false, true)
            .unwrap();

        assert_eq!(
            std::fs::read_to_string(&inherited_path).unwrap(),
            "user:parent evidence\n"
        );
        assert_eq!(std::fs::read_to_string(&empty_path).unwrap(), "");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn sync_subagent_history_guard_removes_database_sidecars_and_lock() {
        let root =
            std::env::temp_dir().join(format!("ai-sync-history-cleanup-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let child_path = root.join("session.subagent-child.sqlite");
        std::fs::write(&child_path, b"db").unwrap();
        std::fs::write(format!("{}-wal", child_path.display()), b"wal").unwrap();
        std::fs::write(format!("{}-shm", child_path.display()), b"shm").unwrap();
        let lock_path = child_path.with_file_name(format!(
            ".{}.state.lock",
            child_path.file_name().unwrap().to_string_lossy()
        ));
        std::fs::write(&lock_path, b"").unwrap();
        let memory_path = root.join("agent_memory.subagent-child.jsonl");
        let memory_db_path = root.join("agent_memory.subagent-child.db");
        std::fs::write(&memory_path, b"[]").unwrap();
        std::fs::write(&memory_db_path, b"db").unwrap();
        std::fs::write(format!("{}-wal", memory_db_path.display()), b"wal").unwrap();
        let cwd_path = root.join("subagent-cwd-child");
        std::fs::create_dir_all(cwd_path.join("nested")).unwrap();
        std::fs::write(cwd_path.join("scratch.txt"), b"scratch").unwrap();
        // Subagent-scoped assets (plan_state / side_note / working-checkpoint) live in
        // `<stem>.assets` next to the child history; guard Drop must reclaim them too.
        let assets_dir = root.join("session.subagent-child.assets");
        std::fs::create_dir_all(assets_dir.join("side_notes")).unwrap();
        std::fs::write(assets_dir.join("plan-state.json"), b"{}").unwrap();

        drop(
            SyncSubagentHistoryGuard::new(child_path.clone(), Arc::new(AtomicBool::new(false)))
                .with_scoped_artifacts(Some(memory_path.clone()), Some(cwd_path.clone())),
        );

        assert!(!child_path.exists());
        assert!(!std::path::Path::new(&format!("{}-wal", child_path.display())).exists());
        assert!(!std::path::Path::new(&format!("{}-shm", child_path.display())).exists());
        assert!(!lock_path.exists());
        assert!(!memory_path.exists());
        assert!(!memory_db_path.exists());
        assert!(!std::path::Path::new(&format!("{}-wal", memory_db_path.display())).exists());
        assert!(!cwd_path.exists());
        assert!(
            !assets_dir.exists(),
            "guard Drop must remove subagent assets dir"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn sync_subagent_memory_is_merged_before_cleanup() {
        let root = std::env::temp_dir().join(format!(
            "ai-sync-memory-merge-order-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let child_path = root.join("session.subagent-child.sqlite");
        let private_memory = root.join("agent_memory.subagent-child.jsonl");
        let main_memory = root.join("agent_memory.jsonl");
        std::fs::write(&child_path, b"db").unwrap();
        std::fs::write(
            &private_memory,
            serde_json::json!({
                "id": "mem-sync-merge",
                "timestamp": "2026-07-31T00:00:00Z",
                "category": "project_memory",
                "note": "durable synchronous conclusion",
                "tags": [],
                "source": "test",
                "priority": 180,
                "owner_pid": 42,
                "owner_pgid": 42,
                "image_path": null
            })
            .to_string()
                + "\n",
        )
        .unwrap();
        let guard = SyncSubagentHistoryGuard::new(child_path, Arc::new(AtomicBool::new(false)))
            .with_scoped_artifacts(Some(private_memory.clone()), None);

        assert_eq!(
            crate::ai::tools::service::memory::merge_subagent_whitelist(
                &private_memory,
                &main_memory
            )
            .unwrap(),
            1
        );
        drop(guard);

        assert!(!private_memory.exists());
        assert!(
            std::fs::read_to_string(&main_memory)
                .unwrap()
                .contains("durable synchronous conclusion")
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn timeout_recovery_payload_keeps_partial_audit_work() {
        let payload = format_timeout_recovery_payload(
            "audit subagent exceeded hard timeout (600s)",
            "CallingTool",
            Path::new("/tmp/audit-timeout.sqlite"),
            "### 🤖 ASSISTANT\n\nchecked src/a.rs",
            &[String::from(
                "AUDIT_CHECKPOINT: checked src/a.rs; finding at src/a.rs:42",
            )],
            None,
        );

        assert!(payload.contains("SUBAGENT_TIMEOUT_RECOVERY_V1"));
        assert!(payload.contains("last_phase: CallingTool"));
        assert!(payload.contains("src/a.rs:42"));
        assert!(payload.contains("## AUDIT_CHECKPOINT records"));
        assert!(payload.contains("/tmp/audit-timeout.sqlite"));
        assert!(payload.contains("instead of starting over"));
    }

    #[test]
    fn timeout_recovery_payload_exposes_missing_history_diagnostic() {
        let payload = format_timeout_recovery_payload(
            "audit subagent exceeded hard timeout (600s)",
            "WaitingForModel",
            Path::new("/tmp/missing.sqlite"),
            "",
            &[],
            Some("preserved child history was not found"),
        );

        assert!(payload.contains("history_extraction_error"));
        assert!(payload.contains("preserved child history was not found"));
        assert!(payload.contains("No non-empty message was recovered"));
    }

    #[test]
    fn recovery_payload_classifies_run_turn_failure_as_failed() {
        let payload = format_timeout_recovery_payload(
            "model request failed: provider returned 500",
            "CallingTool",
            Path::new("/tmp/audit-failed.sqlite"),
            "AUDIT_CHECKPOINT: checked src/a.rs",
            &[],
            None,
        );

        assert!(payload.contains("status: failed"));
        assert!(payload.contains("provider returned 500"));
    }

    #[test]
    fn recovery_payload_classifies_cancel_as_interrupted() {
        let payload = format_timeout_recovery_payload(
            "subagent task aborted: stream cancel requested",
            "CallingTool",
            Path::new("/tmp/audit-cancel.sqlite"),
            "",
            &[],
            None,
        );

        assert!(payload.contains("status: interrupted"));
    }

    fn assistant_text(text: &str) -> crate::ai::history::Message {
        crate::ai::history::Message {
            role: "assistant".to_string(),
            content: Value::String(text.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn audit_child_prompt_receives_the_progress_protocol_once() {
        let injected = inject_audit_progress_protocol("check the staged diff");

        assert!(injected.starts_with("check the staged diff"));
        assert!(injected.contains("<audit_progress_protocol>"));
        assert!(injected.contains("AUDIT_CHECKPOINT:"));
        // The `/audit` command already embeds the protocol in its instruction, so a second
        // pass must not duplicate the block.
        assert_eq!(inject_audit_progress_protocol(&injected), injected);
    }

    #[test]
    fn timeout_recovery_extracts_latest_published_audit_checkpoints() {
        let messages = vec![
            assistant_text("no checkpoint in this message"),
            assistant_text("AUDIT_CHECKPOINT: {\"findings\": []}"),
            assistant_text(
                "- AUDIT_CHECKPOINT: {\"findings\": [{\"severity\": \"P3\", \"title\": \"t\"}]}\n\
                 a later line without a record",
            ),
            assistant_text("AUDIT_CHECKPOINT: {\"findings\": []}"),
        ];

        let records = extract_audit_checkpoint_records(&messages);

        assert_eq!(records.len(), 2, "{records:?}");
        // The record re-published last is the freshest emission, so it must end up last instead
        // of holding the position of its first occurrence, where a window drop could evict it.
        assert_eq!(
            records[0],
            "AUDIT_CHECKPOINT: {\"findings\": [{\"severity\": \"P3\", \"title\": \"t\"}]}"
        );
        assert_eq!(records[1], "AUDIT_CHECKPOINT: {\"findings\": []}");
    }

    #[test]
    fn timeout_recovery_ignores_checkpoints_outside_assistant_messages() {
        let mut injected = assistant_text("AUDIT_CHECKPOINT: {\"findings\": []}");
        injected.role = "user".to_string();
        let messages = vec![
            injected,
            assistant_text("AUDIT_CHECKPOINT: {\"coverage_gaps\": [\"src/a.rs:1-9\"]}"),
        ];

        let records = extract_audit_checkpoint_records(&messages);

        // The audit prompt itself carries the protocol's placeholder line, so text that is not
        // the auditor's own output must never fabricate a record.
        assert_eq!(
            records,
            vec![String::from(
                "AUDIT_CHECKPOINT: {\"coverage_gaps\": [\"src/a.rs:1-9\"]}"
            )]
        );
    }

    #[test]
    fn timeout_recovery_checkpoint_window_keeps_the_freshest_emission() {
        let mut messages: Vec<crate::ai::history::Message> = (0..TIMEOUT_RECOVERY_MAX_CHECKPOINTS
            + 2)
            .map(|index| assistant_text(&format!("AUDIT_CHECKPOINT: {{\"i\": {index}}}")))
            .collect();
        // Re-publishing the earliest record makes it the freshest emission, so the window drop
        // has to remove an older record instead of the one published closest to the cut.
        messages.push(assistant_text("AUDIT_CHECKPOINT: {\"i\": 0}"));

        let records = extract_audit_checkpoint_records(&messages);

        assert_eq!(
            records.len(),
            TIMEOUT_RECOVERY_MAX_CHECKPOINTS,
            "{records:?}"
        );
        assert_eq!(
            records.last().map(String::as_str),
            Some("AUDIT_CHECKPOINT: {\"i\": 0}")
        );
        assert!(
            !records.iter().any(|record| record.contains("\"i\": 1")),
            "{records:?}"
        );
    }

    #[test]
    fn timeout_recovery_truncated_checkpoint_keeps_the_cap_and_marks_the_cut() {
        let long = format!("AUDIT_CHECKPOINT: {{\"title\": \"{}\"}}", "x".repeat(700));

        let records = extract_audit_checkpoint_records(&[assistant_text(&long)]);

        assert_eq!(records.len(), 1);
        assert_eq!(
            records[0].chars().count(),
            TIMEOUT_RECOVERY_MAX_CHECKPOINT_CHARS
        );
        assert!(records[0].ends_with('…'), "{}", records[0]);
    }

    #[test]
    fn timeout_recovery_payload_renders_checkpoint_section_only_when_present() {
        let with_records = format_timeout_recovery_payload(
            "audit subagent exceeded hard timeout (600s)",
            "CallingTool",
            Path::new("/tmp/audit-timeout.sqlite"),
            "",
            &[String::from(
                "AUDIT_CHECKPOINT: {\"coverage_gaps\": [\"src/b.rs\"]}",
            )],
            None,
        );
        assert!(
            with_records.contains("## AUDIT_CHECKPOINT records"),
            "{with_records}"
        );
        assert!(with_records.contains("src/b.rs"), "{with_records}");

        let without_records = format_timeout_recovery_payload(
            "audit subagent exceeded hard timeout (600s)",
            "CallingTool",
            Path::new("/tmp/audit-timeout.sqlite"),
            "tail excerpt",
            &[],
            None,
        );
        assert!(
            !without_records.contains("## AUDIT_CHECKPOINT records"),
            "{without_records}"
        );
    }

    #[test]
    fn publish_recovery_evidence_fills_empty_result_slot_on_missing_history() {
        let slot: runtime_ctx::SubagentResultSlot = Arc::new(tokio::sync::Mutex::new(
            runtime_ctx::SubagentResult::default(),
        ));
        let missing =
            std::env::temp_dir().join(format!("ai-recovery-missing-{}", uuid::Uuid::new_v4()));

        publish_recovery_evidence(
            &missing,
            &slot,
            "model request failed: provider returned 500",
            "CallingTool",
        );

        let captured = slot
            .try_lock()
            .expect("slot should be free after publishing")
            .clone();
        assert!(
            captured
                .parent_payload
                .contains("SUBAGENT_TIMEOUT_RECOVERY_V1")
        );
        assert!(captured.parent_payload.contains("status: failed"));
        assert!(
            captured
                .parent_payload
                .contains("preserved child history was not found")
        );
    }

    #[test]
    fn inherited_sync_subagent_history_fork_failure_is_returned() {
        let root =
            std::env::temp_dir().join(format!("sync-task-fork-error-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let child = root.join("child.sqlite");

        let error =
            crate::ai::history::prepare_subagent_history(&root, &child, true, true).unwrap_err();

        assert!(!error.to_string().is_empty());
        assert!(!child.exists());
        let _ = std::fs::remove_dir_all(root);
    }
}
