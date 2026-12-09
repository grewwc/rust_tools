use super::*;
use crate::ai::driver::runtime_ctx::{self, SubagentProgressSnapshot};

const TASK_WAIT_LINE_MAX_CHARS: usize = 300;
const CHECKPOINT_SUMMARY_MAX_CHARS: usize = 160;
const TASK_WAIT_DEADLINE_PREFIX: &str = "[task-wait] still running:";

#[derive(Clone, Copy)]
pub(super) enum TaskWaitReturnReason {
    Parked,
    ResultsReady,
    BudgetElapsed,
    Interrupted,
    Woke,
}

impl TaskWaitReturnReason {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Parked => "parked",
            Self::ResultsReady => "results_ready",
            Self::BudgetElapsed => "budget_elapsed",
            Self::Interrupted => "interrupted",
            Self::Woke => "woke",
        }
    }
}

/// Consult the current agent's active skills, never the manifest catalog or session history.
pub(crate) fn is_agent_team_mode() -> bool {
    runtime_ctx::try_current().is_some_and(|context| {
        context.active_skill_names.read().is_ok_and(|names| {
            names
                .iter()
                .any(|name| name.eq_ignore_ascii_case("agent-team"))
        })
    })
}

/// Recognize compact `task_wait` summaries; terminal results use the collection format.
pub(crate) fn is_agent_team_wait_deadline_message(message: &str) -> bool {
    message.starts_with(TASK_WAIT_DEADLINE_PREFIX)
}

#[derive(Clone)]
struct TaskDigest {
    task_id: String,
    status: String,
    phase: String,
    idle_secs: u64,
    revision: u64,
    sequence: u64,
    checkpoint_summary: Option<String>,
}

impl TaskDigest {
    fn new(
        task_id: &str,
        status: String,
        progress: Option<&SubagentProgressSnapshot>,
        elapsed: Duration,
        pending_side_note: Option<String>,
    ) -> Self {
        let mut digest = Self::from_progress(task_id, status, progress, elapsed);
        if let Some(pending) = pending_side_note {
            if digest.phase == "-" {
                digest.phase = pending;
            } else {
                digest.phase.push_str(" · ");
                digest.phase.push_str(&pending);
            }
        }
        digest
    }

    fn from_progress(
        task_id: &str,
        status: String,
        progress: Option<&SubagentProgressSnapshot>,
        elapsed: Duration,
    ) -> Self {
        Self {
            task_id: task_id.to_string(),
            status,
            phase: progress.map_or_else(|| "-".to_string(), |p| compact_line(&p.phase, 80)),
            idle_secs: progress.map_or(elapsed, |p| p.stale_for).as_secs(),
            revision: progress.map_or(0, |p| p.checkpoint_revision),
            sequence: progress.map_or(0, |p| p.sequence),
            checkpoint_summary: progress
                .and_then(|p| p.checkpoint_summary.as_deref())
                .map(|summary| compact_line(summary, CHECKPOINT_SUMMARY_MAX_CHARS)),
        }
    }

    fn status_line(&self) -> String {
        let mut line = format!(
            "{} status={} phase={} idle={}s rev={}",
            self.task_id, self.status, self.phase, self.idle_secs, self.revision
        );
        if let Some(summary) = &self.checkpoint_summary
            && !summary.is_empty()
        {
            line.push_str(" checkpoint=");
            line.push_str(summary);
        }
        line
    }
}

fn compact_line(text: &str, max_chars: usize) -> String {
    let sanitized: String = text
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let normalized = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = normalized.chars();
    let mut line: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() && max_chars > 0 {
        line.pop();
        line.push('…');
    }
    line
}

fn format_status_digest(tasks: &[TaskDigest], cursor: &mut StatusCursor) -> String {
    format_status_digest_filtered(tasks, cursor, None)
}

fn format_status_digest_filtered(
    tasks: &[TaskDigest],
    cursor: &mut StatusCursor,
    task_id: Option<&str>,
) -> String {
    let mut running = 0;
    let mut done = 0;
    let mut failed = 0;
    for task in tasks {
        match TaskTerminalStatus::parse(&task.status) {
            Some(TaskTerminalStatus::Completed) => done += 1,
            Some(_) => failed += 1,
            None => running += 1,
        }
    }
    let mut lines = vec![format!(
        "[task-status] running={running} done={done} failed={failed}"
    )];
    if task_id.is_none() {
        cursor.retain(|task_id, _| tasks.iter().any(|task| &task.task_id == task_id));
    }
    for task in tasks {
        let revision = (
            task.status.clone(),
            task.phase.clone(),
            task.revision,
            task.sequence,
        );
        // Explicit lookup always includes its progress summary, even when its revision is quiet.
        if task_id.is_some() || cursor.get(&task.task_id) != Some(&revision) {
            lines.push(task.status_line());
        }
        cursor.insert(task.task_id.clone(), revision);
    }
    lines.join("\n")
}

pub(super) fn execute_agent_team_task_status(
    tracked: &[(String, AsyncTaskEntry)],
) -> Result<String, String> {
    execute_agent_team_task_status_filtered(tracked, None)
}

pub(super) fn execute_agent_team_task_status_filtered(
    tracked: &[(String, AsyncTaskEntry)],
    task_id: Option<&str>,
) -> Result<String, String> {
    start_task_report(false);
    let persistence_owner = runtime_ctx::try_current()
        .filter(|context| {
            context
                .app_proto
                .config
                .agent_team_optimizations()
                .persist_status_cursor()
        })
        .and_then(|_| current_task_owner_pid_opt());
    let mut tasks = Vec::new();
    let mut completed_outputs = Vec::new();
    let mut finished_ids = Vec::new();
    let kernel_result = with_os_kernel(|os| {
        for (task_id, entry) in tracked {
            let (state, queued) = task_state_label(os, entry)?;
            // Snapshot before collection releases the progress slot. This read does not consume
            // checkpoint excerpts, which remain available through the existing evidence path.
            // A queued task has no progress and no running time to report.
            let progress = (!queued)
                .then(|| {
                    task_progress_slot(task_id)
                        .and_then(|slot| runtime_ctx::subagent_progress_state_snapshot(&slot))
                })
                .flatten();
            let mut task = TaskDigest::new(
                task_id,
                state,
                progress.as_ref(),
                if queued {
                    Duration::ZERO
                } else {
                    entry.started_at.elapsed()
                },
                pending_task_side_note_progress(task_id),
            );
            if let Some(collected) = drain_task_result(
                os,
                task_id,
                entry,
                "subagent result collected by task_status",
            )? {
                task.status = collected.result.status;
                completed_outputs.push(collected.rendered);
                finished_ids.push(task_id.clone());
            }
            tasks.push(task);
        }
        Ok(())
    });
    for task_id in &finished_ids {
        remove_task_entry(task_id);
    }
    if let Err(mut error) = kernel_result {
        if !completed_outputs.is_empty() {
            error.push_str("\n\n[Task results collected before the error]\n");
            error.push_str(&completed_outputs.join("\n\n---\n\n"));
        }
        return Err(error);
    }

    // Advance the cursor only after every fallible collection succeeds. Terminal result bodies
    // always bypass the digest/cursor and retain the existing durable collection format.
    let mut persistence_warnings = Vec::new();
    let mut output = if let Some(context) = runtime_ctx::try_current() {
        let mut cursor = lock_unpoisoned(&context.agent_team_task_status_cursor);
        if let Some(owner_pid) = persistence_owner {
            match read_status_cursor(
                &context.app_proto.config.history_file, &context.app_proto.session_id, owner_pid,
            ) {
                Ok(stored) => merge_status_cursor(&mut cursor, &stored),
                Err(error) => persistence_warnings.push(format!(
                    "[task-status cursor warning] Failed to restore the status cursor: {error}. Status summaries may repeat after resume."
                )),
            }
        }
        let output = if task_id.is_some() {
            format_status_digest_filtered(&tasks, &mut cursor, task_id)
        } else {
            format_status_digest(&tasks, &mut cursor)
        };
        if let Some(owner_pid) = persistence_owner
            && let Err(error) = write_status_cursor(
                &context.app_proto.config.history_file,
                &context.app_proto.session_id,
                owner_pid,
                &cursor,
            )
        {
            persistence_warnings.push(format!(
                "[task-status cursor warning] Failed to persist the status cursor: {error}. The sampled status and collected terminal results are retained; resume may repeat status summaries."
            ));
        }
        output
    } else {
        format_status_digest_filtered(&tasks, &mut StatusCursor::default(), task_id)
    };
    if !completed_outputs.is_empty() {
        output.push_str("\n\n");
        output.push_str(&completed_outputs.join("\n\n---\n\n"));
    }
    if !persistence_warnings.is_empty() {
        output.push('\n');
        output.push_str(&persistence_warnings.join("\n"));
    }
    start_task_report(task_id.is_none());
    Ok(output)
}

fn format_wait_digest(
    tasks: &[TaskDigest],
    reason: TaskWaitReturnReason,
    waited: Duration,
) -> String {
    let header = format!(
        "{TASK_WAIT_DEADLINE_PREFIX} reason={} waited={}s",
        reason.as_str(),
        waited.as_secs()
    );
    let pending = tasks
        .iter()
        .map(|task| {
            format!(
                "{}(idle={}s,phase={})",
                task.task_id, task.idle_secs, task.phase
            )
        })
        .collect::<Vec<_>>();
    let full = format!("{header} {}", pending.join(" "));
    if full.chars().count() <= TASK_WAIT_LINE_MAX_CHARS {
        return full;
    }

    let omission_hint = |omitted| {
        format!(" (+{omitted} omitted; task_status for IDs, task_evidence_read for detail)")
    };
    // Reserve the return metadata and recovery hint before adding any whole task rows.
    let mut output = header;
    let mut shown = 0;
    for task in &pending {
        let remaining = pending.len() - shown - 1;
        let hint_len = if remaining > 0 {
            omission_hint(remaining).chars().count()
        } else {
            0
        };
        if output.chars().count() + 1 + task.chars().count() + hint_len > TASK_WAIT_LINE_MAX_CHARS {
            break;
        }
        output.push(' ');
        output.push_str(task);
        shown += 1;
    }
    if shown < pending.len() {
        output.push_str(&omission_hint(pending.len() - shown));
    }
    output
}

pub(super) fn format_agent_team_task_wait(
    task_ids: &[String],
    reason: TaskWaitReturnReason,
    waited: Duration,
) -> String {
    let tasks = task_ids
        .iter()
        .filter_map(|task_id| {
            // Read progress and side notes before the registry callback: side-note lookup
            // re-enters the task registry, whose mutex is not reentrant.
            let progress = task_progress_slot(task_id)
                .and_then(|slot| runtime_ctx::subagent_progress_state_snapshot(&slot));
            let pending_side_note = pending_task_side_note_progress(task_id);
            with_task_entry(task_id, |entry| {
                // An undispatched task has no progress and no running time to report.
                let queued = entry.dispatched_at.is_none();
                TaskDigest::new(
                    task_id,
                    "running".to_string(),
                    if queued { None } else { progress.as_ref() },
                    if queued {
                        Duration::ZERO
                    } else {
                        entry.started_at.elapsed()
                    },
                    pending_side_note,
                )
            })
        })
        .collect::<Vec<_>>();
    format_wait_digest(&tasks, reason, waited)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(task_id: &str, status: &str, revision: u64) -> TaskDigest {
        TaskDigest {
            task_id: task_id.to_string(),
            status: status.to_string(),
            phase: "read".to_string(),
            idle_secs: 12,
            revision,
            sequence: revision,
            checkpoint_summary: Some("saved finding".to_string()),
        }
    }

    fn waited_secs(output: &str) -> u64 {
        output
            .split_whitespace()
            .find_map(|token| token.strip_prefix("waited="))
            .and_then(|value| value.strip_suffix('s'))
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("missing wait duration: {output}"))
    }

    #[test]
    fn agent_team_quiet_wait_reason_and_elapsed_preserve_task_idle() {
        for (reason, token) in [
            (TaskWaitReturnReason::Parked, "parked"),
            (TaskWaitReturnReason::BudgetElapsed, "budget_elapsed"),
            (TaskWaitReturnReason::ResultsReady, "results_ready"),
            (TaskWaitReturnReason::Interrupted, "interrupted"),
            (TaskWaitReturnReason::Woke, "woke"),
        ] {
            let output = format_wait_digest(
                &[task("task-a", "running", 0)],
                reason,
                Duration::from_secs(17),
            );
            assert_eq!(
                output,
                format!(
                    "[task-wait] still running: reason={token} waited=17s task-a(idle=12s,phase=read)"
                )
            );
        }
    }

    #[test]
    fn agent_team_quiet_status_empty_registry() {
        let mut cursor = StatusCursor::default();
        cursor.insert(
            "old".to_string(),
            ("running".to_string(), "read".to_string(), 1, 1),
        );
        assert_eq!(
            format_status_digest(&[], &mut cursor),
            "[task-status] running=0 done=0 failed=0"
        );
        assert!(cursor.is_empty());
    }

    #[test]
    fn agent_team_quiet_status_changed_and_unchanged_revisions() {
        let mut cursor = StatusCursor::default();
        let mut tasks = vec![
            task("task-a", "running", 1),
            task("task-b", "completed", 2),
            task("task-c", "failed", 3),
        ];
        let first = format_status_digest(&tasks, &mut cursor);
        assert!(first.starts_with("[task-status] running=1 done=1 failed=1\n"));
        assert!(
            first.contains(
                "task-a status=running phase=read idle=12s rev=1 checkpoint=saved finding"
            )
        );
        assert_eq!(first.lines().count(), 4);
        tasks[0].idle_secs = 40;
        assert_eq!(format_status_digest(&tasks, &mut cursor).lines().count(), 1);
        tasks[0].revision += 1;
        let changed = format_status_digest(&tasks, &mut cursor);
        assert_eq!(changed.lines().count(), 2);
        assert!(changed.contains("task-a status=running phase=read idle=40s rev=2"));
        tasks[0].sequence += 1;
        assert_eq!(format_status_digest(&tasks, &mut cursor).lines().count(), 2);
        tasks[0].status = "completed".to_string();
        assert!(format_status_digest(&tasks, &mut cursor).contains("task-a status=completed"));
    }

    #[test]
    fn agent_team_quiet_status_and_timeout_truncate_unicode_to_one_line() {
        let progress = SubagentProgressSnapshot {
            phase: "read\nfiles".to_string(),
            checkpoint_summary: Some("界".repeat(161)),
            checkpoint_excerpt: Some("full checkpoint must not appear".to_string()),
            checkpoint_revision: 1,
            elapsed: Duration::from_secs(20),
            stale_for: Duration::from_secs(12),
            checkpoint_due: false,
            sequence: 1,
            timeline: Vec::new(),
        };
        let row = TaskDigest::from_progress(
            "task-a",
            "running".to_string(),
            Some(&progress),
            Duration::ZERO,
        );
        assert_eq!(
            row.checkpoint_summary.as_ref().unwrap().chars().count(),
            160
        );
        assert!(row.checkpoint_summary.as_ref().unwrap().ends_with('…'));
        assert_eq!(row.status_line().lines().count(), 1);
        assert!(!row.status_line().contains("full checkpoint"));
        let timeout = format_wait_digest(
            &vec![row; 20],
            TaskWaitReturnReason::BudgetElapsed,
            Duration::from_secs(30),
        );
        assert!(timeout.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
        assert_eq!(timeout.lines().count(), 1);
        assert!(timeout.contains("omitted"));
        assert!(timeout.contains("task_status"));
        assert!(timeout.contains("task_evidence_read"));
        assert!(timeout.contains("reason=budget_elapsed waited=30s"));
        assert!(timeout.contains("idle=12s,phase=read files"));
        assert!(!timeout.contains("TASK_WAIT_TIMEOUT"));
        assert!(!timeout.contains("goal"));
        assert!(!timeout.contains("task_wait"));
    }

    #[test]
    fn agent_team_quiet_wait_truncates_at_whole_task_ids_with_recovery() {
        let tasks = (0..8)
            .map(|index| task(&format!("task-{index}-{}", "x".repeat(48)), "running", 0))
            .collect::<Vec<_>>();
        for (reason, token) in [
            (TaskWaitReturnReason::Parked, "parked"),
            (TaskWaitReturnReason::BudgetElapsed, "budget_elapsed"),
            (TaskWaitReturnReason::ResultsReady, "results_ready"),
            (TaskWaitReturnReason::Interrupted, "interrupted"),
            (TaskWaitReturnReason::Woke, "woke"),
        ] {
            let waited = Duration::MAX;
            let header = format!(
                "{TASK_WAIT_DEADLINE_PREFIX} reason={token} waited={}s",
                waited.as_secs()
            );
            let output = format_wait_digest(&tasks, reason, waited);
            assert!(output.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
            assert_eq!(output.lines().count(), 1);
            let (shown, hint) = output
                .strip_prefix(&header)
                .unwrap()
                .split_once(" (+")
                .unwrap();
            let shown_ids = shown
                .split_whitespace()
                .map(|row| row.split_once("(idle=").unwrap().0)
                .collect::<Vec<_>>();
            assert!(!shown_ids.is_empty());
            assert!(shown_ids.len() < tasks.len());
            for (id, task) in shown_ids.iter().zip(&tasks) {
                assert_eq!(*id, task.task_id);
            }
            assert!(hint.starts_with(&format!("{} omitted;", tasks.len() - shown_ids.len())));
            assert!(hint.contains("task_status"));
            assert!(hint.contains("task_evidence_read"));

            let oversized = task(&format!("task-{}", "x".repeat(300)), "running", 0);
            let output = format_wait_digest(&[oversized], reason, waited);
            assert!(output.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
            assert!(output.starts_with(&format!("{header} (+1 omitted;")));
            assert!(output.contains("task_status"));
            assert!(output.contains("task_evidence_read"));
            assert!(!output.contains("task-xxx"));
        }
    }

    #[test]
    fn agent_team_quiet_mode_defaults_false_and_reads_only_active_skills() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        assert!(!is_agent_team_mode());
        let context = runtime_ctx::DriverContext::new(
            super::super::tests::test_app_with_model("test-model".to_string()),
            Arc::new(Mutex::new(crate::ai::mcp::McpClient::new())),
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
        );
        runtime_ctx::DRIVER_CTX.sync_scope(context.clone(), || {
            assert!(!is_agent_team_mode());
            runtime_ctx::set_active_skill_names(vec!["AGENT-TEAM".to_string()]);
            assert!(is_agent_team_mode());
            runtime_ctx::set_active_skill_names(vec!["other".to_string()]);
            assert!(!is_agent_team_mode());
        });
        context
            .active_skill_names
            .write()
            .unwrap()
            .push("agent-team".to_string());
        let _fallback = runtime_ctx::DriverCtxThreadFallback::install(Some(context));
        assert!(is_agent_team_mode());
    }

    struct RuntimeFixture {
        context: Arc<runtime_ctx::DriverContext>,
        owner_pid: u64,
        root: PathBuf,
        task_ids: Vec<String>,
    }

    impl RuntimeFixture {
        fn new() -> Self {
            let mut app = super::super::tests::test_app_with_model("test-model".to_string());
            app.session_id = format!("agent-team-quiet-{}", Uuid::new_v4().simple());
            let root = runtime_ctx::temp_dir().unwrap().join(&app.session_id);
            app.config.history_file = root.join("history.sqlite");
            app.session_history_file = app.config.history_file.clone();
            let owner_pid = app.os.lock().unwrap().begin_foreground(
                "owner".to_string(),
                "original goal must not repeat".to_string(),
                10,
                8,
                None,
            );
            let context = runtime_ctx::DriverContext::new(
                app,
                Arc::new(Mutex::new(crate::ai::mcp::McpClient::new())),
                Arc::new(Vec::new()),
                Arc::new(Vec::new()),
            );
            context
                .active_skill_names
                .write()
                .unwrap()
                .push("agent-team".to_string());
            Self {
                context,
                owner_pid,
                root,
                task_ids: Vec::new(),
            }
        }

        fn spawn(&mut self) -> String {
            let task_id = format!("task-{}", Uuid::new_v4().simple());
            let (pid, channel, futex) = {
                let mut os = self.context.app_proto.os.lock().unwrap();
                let pid = os
                    .spawn(
                        Some(self.owner_pid),
                        "child".to_string(),
                        "child goal".to_string(),
                        20,
                        4,
                        None,
                        None,
                    )
                    .unwrap();
                let channel = os.channel_create(Some(pid), 1, "quiet-result".to_string());
                let futex = os.futex_create(0, "quiet-complete".to_string());
                (pid, channel.raw(), futex)
            };
            insert_task_entry_for_test(
                task_id.clone(),
                AsyncTaskEntry {
                    evidence_history_file: None,
                    session_id: self.context.app_proto.session_id.clone(),
                    owner_pid: self.owner_pid,
                    pid,
                    result_channel_id: channel,
                    completion_futex_addr: futex,
                    description: "quiet test".to_string(),
                    agent_name: "build".to_string(),
                    backend: None,
                    model: "test-model".to_string(),
                    selection_explanation: "test selection".to_string(),
                    inherit: InheritOptions::default(),
                    abort_handle: None,
                    cancel_stream: Arc::new(AtomicBool::new(false)),
                    started_at: Instant::now(),
                    dispatched_at: Some(Instant::now()),
                    last_progress_notification_at: None,
                    last_progress_persisted_at: None,
                },
            );
            lock_unpoisoned(&TASK_PROGRESS_REGISTRY)
                .insert(task_id.clone(), runtime_ctx::new_subagent_progress_slot());
            self.task_ids.push(task_id.clone());
            task_id
        }

        fn scope<T>(&self, action: impl FnOnce() -> T) -> T {
            self.context
                .app_proto
                .os
                .lock()
                .unwrap()
                .set_current_pid(Some(self.owner_pid));
            runtime_ctx::TURN_IDENTITY
                .sync_scope((self.context.app_proto.session_id.clone(), 0), || {
                    runtime_ctx::DRIVER_CTX.sync_scope(self.context.clone(), action)
                })
        }

        fn scope_with_global_os<T>(&self, action: impl FnOnce() -> T) -> T {
            struct RestoreGlobalOs(Option<SharedKernel>);

            impl Drop for RestoreGlobalOs {
                fn drop(&mut self) {
                    *lock_unpoisoned(&GLOBAL_OS) = self.0.take();
                }
            }

            let _restore = RestoreGlobalOs(
                lock_unpoisoned(&GLOBAL_OS).replace(self.context.app_proto.os.clone()),
            );
            self.scope(action)
        }

        fn publish(&self, task_id: &str, status: &str, output: &str, error: Option<&str>) {
            let entry = with_task_entry(task_id, Clone::clone).unwrap();
            self.context
                .app_proto
                .os
                .lock()
                .unwrap()
                .channel_send(
                    Some(entry.pid),
                    ChannelId(entry.result_channel_id),
                    serde_json::json!({
                        "status": status, "output": output, "error": error,
                    })
                    .to_string(),
                )
                .unwrap();
        }

        fn publication_channel(&self, task_id: &str) -> AsyncTaskEntry {
            let mut entry = with_task_entry(task_id, Clone::clone).unwrap();
            let mut os = self.context.app_proto.os.lock().unwrap();
            os.channel_close(None, ChannelId(entry.result_channel_id))
                .unwrap();
            os.channel_destroy(None, ChannelId(entry.result_channel_id))
                .unwrap();
            entry.result_channel_id = os
                .channel_create_tagged_with_holders(
                    Some(self.owner_pid),
                    1,
                    "verification-result".into(),
                    ChannelOwnerTag::TaskResult,
                    vec!["task_result.producer".into(), "task_result.consumer".into()],
                )
                .raw();
            drop(os);
            lock_task_registry()
                .get_mut(&task_id.to_string())
                .unwrap()
                .result_channel_id = entry.result_channel_id;
            entry
        }

        fn publish_verification(
            &self,
            task_id: &str,
            output: &str,
            verification: Value,
        ) -> AsyncTaskEntry {
            let entry = self.publication_channel(task_id);
            self.scope(|| with_os_kernel(|os| publish_task_result(
                os, Some(task_id), entry.pid, entry.result_channel_id,
                serde_json::json!({"status": "completed", "output": output, "verification": verification}).to_string(),
            ))).unwrap();
            entry
        }
    }

    impl Drop for RuntimeFixture {
        fn drop(&mut self) {
            for task_id in &self.task_ids {
                remove_task_entry(task_id);
                lock_unpoisoned(&TASK_PROGRESS_REGISTRY).remove(task_id);
            }
            lock_unpoisoned(&TASK_WAIT_STATES)
                .retain(|key, _| key.session_id != self.context.app_proto.session_id);
            lock_unpoisoned(&TASK_WAIT_NOOP_COUNTS)
                .retain(|key, _| key.session_id != self.context.app_proto.session_id);
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn queued_task_is_reported_distinctly_from_a_running_task() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let _config = StatusConfigGuard::new("ai.agent_team.optimizations_enabled = true\n");
        let mut fixture = RuntimeFixture::new();
        let queued_id = fixture.spawn();
        let running_id = fixture.spawn();
        // The queued task has never been dispatched; the running one left the ready queue.
        lock_task_registry()
            .get_mut(&queued_id)
            .unwrap()
            .dispatched_at = None;
        let running_pid = with_task_entry(&running_id, |entry| entry.pid).unwrap();
        let taken = fixture
            .context
            .app_proto
            .os
            .lock()
            .unwrap()
            .take_ready_process(running_pid);
        assert!(
            taken.is_some(),
            "a spawned child is ready until it is taken"
        );
        let tracked = || {
            [&queued_id, &running_id]
                .iter()
                .map(|id| ((*id).clone(), with_task_entry(id, Clone::clone).unwrap()))
                .collect::<Vec<_>>()
        };

        let digest = fixture
            .scope(|| execute_agent_team_task_status(&tracked()))
            .unwrap();
        assert!(
            digest.contains(&format!("{queued_id} status=queued phase=- idle=0s rev=0")),
            "{digest}"
        );
        assert!(
            digest.contains(&format!("{running_id} status=running phase=starting")),
            "{digest}"
        );

        let table = fixture
            .scope(|| super::super::dispatch::execute_full_task_status(tracked()))
            .unwrap();
        let row = |task_id: &str| {
            table
                .lines()
                .find(|line| line.starts_with(task_id))
                .unwrap_or_else(|| panic!("{task_id} must have a status row: {table}"))
        };
        assert!(row(&queued_id).contains(" queued "), "{table}");
        assert!(row(&running_id).contains(" running "), "{table}");
        assert!(
            !table.contains(&format!("progress[{queued_id}]")),
            "{table}"
        );
        assert!(
            table.contains(&format!("progress[{running_id}]")),
            "{table}"
        );

        let wait = format_agent_team_task_wait(
            &[queued_id.clone(), running_id.clone()],
            TaskWaitReturnReason::Parked,
            Duration::ZERO,
        );
        assert!(
            wait.contains(&format!("{queued_id}(idle=0s,phase=-)")),
            "{wait}"
        );
        assert!(
            wait.contains(&format!("{running_id}(idle=0s,phase=starting)")),
            "{wait}"
        );

        let anchor = fixture
            .scope(|| {
                build_agent_team_outstanding_task_anchor(&fixture.context.app_proto.session_id)
            })
            .unwrap()
            .unwrap();
        assert!(
            anchor.contains(&format!("{queued_id} status=queued phase=- idle=0s")),
            "{anchor}"
        );
        assert!(
            anchor.contains(&format!("{running_id} status=running phase=starting")),
            "{anchor}"
        );
    }

    #[test]
    fn task_verification_survives_publication_channel_loss_and_delivered_read() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let _config = StatusConfigGuard::new("ai.agent_team.optimizations_enabled = true\n");
        for team in [false, true] {
            let mut fixture = RuntimeFixture::new();
            if !team {
                fixture.context.active_skill_names.write().unwrap().clear();
            }
            let task_id = fixture.spawn();
            let verification = super::super::verification::fix_verification_fixture();
            let body = format!(
                "  unchanged final bytes  \n<task_verification>{verification}</task_verification>\n  "
            );
            let metadata = extract_task_verification(&body, None).unwrap();
            let entry = fixture.publish_verification(
                &task_id,
                &body,
                serde_json::to_value(&metadata).unwrap(),
            );
            {
                let mut os = fixture.context.app_proto.os.lock().unwrap();
                let result = read_task_result(os.as_mut(), entry.result_channel_id, true)
                    .unwrap()
                    .unwrap();
                assert_eq!(result.output, body);
                assert_eq!(result.verification, Some(metadata.clone()));
                os.channel_release_named(
                    ChannelId(entry.result_channel_id),
                    "task_result.consumer",
                )
                .unwrap();
                os.channel_destroy(None, ChannelId(entry.result_channel_id))
                    .unwrap();
            }
            lock_unpoisoned(&TASK_PROGRESS_REGISTRY).remove(&task_id);
            let (rendered, report) = fixture.scope(|| {
                capture_task_report("task_wait", || {
                    execute_task_wait(&serde_json::json!({"task_ids": [&task_id]}))
                })
            });
            let rendered = rendered.unwrap();
            assert!(rendered.contains("schema_status=valid"), "{rendered}");
            assert!(rendered.contains("acceptance=needs_parent_review"));
            let report = report.unwrap();
            assert!(report.supported());
            assert_eq!(report.tasks[0].output.as_deref(), Some(body.as_str()));
            assert_eq!(report.tasks[0].verification, Some(metadata));
            assert!(with_task_entry(&task_id, |_| ()).is_none());
            let delivered = fixture
                .scope(|| {
                    execute_task_evidence_read(&serde_json::json!({
                        "task_id": task_id, "source": "delivered", "view": "raw",
                    }))
                })
                .unwrap();
            let delivered: Value = serde_json::from_str(&delivered).unwrap();
            assert_eq!(delivered["status"], "completed");
            assert_eq!(delivered["payload"], rendered);
            assert!(delivered["payload"].as_str().unwrap().contains(body.trim()));
            assert!(delivered.get("verification").is_none());
            assert_eq!(delivered["assessment"]["provenance"], "worker_reported");
            assert_eq!(delivered["assessment"]["schema_status"], "valid");
            assert_eq!(delivered["assessment"]["gaps"], serde_json::json!([]));
            let selected = fixture.scope(|| execute_task_evidence_read(&serde_json::json!({
                "task_id": task_id, "source": "delivered", "fields": ["verification", "assessment", "output"],
            }))).unwrap();
            let selected: Value = serde_json::from_str(&selected).unwrap();
            assert_eq!(selected["verification"], verification);
            assert_eq!(selected["payload"]["verification"], verification);
            assert_eq!(selected["payload"]["assessment"], delivered["assessment"]);
            assert_eq!(selected["payload"]["output"], body);
            assert!(
                crate::ai::history::read_integrated_task_ids(
                    &fixture.context.app_proto.config.history_file,
                    &fixture.context.app_proto.session_id,
                )
                .unwrap()
                .is_empty()
            );
        }
    }

    #[test]
    fn task_verification_delivered_read_is_read_only() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let _config = StatusConfigGuard::new("ai.agent_team.optimizations_enabled = true\n");
        let mut fixture = RuntimeFixture::new();
        fixture.context.active_skill_names.write().unwrap().clear();
        let mut future = super::super::verification::fix_verification_fixture();
        future["version"] = serde_json::json!(2);
        future["checks"] = serde_json::json!({"future": "shape"});
        let mut tasks = Vec::new();
        for (verification, expected) in [
            (
                super::super::verification::fix_verification_fixture(),
                "valid",
            ),
            (
                serde_json::json!({"schema": "ai.task-verification", "version": 1, "checks": false}),
                "invalid",
            ),
            (future, "unsupported"),
        ] {
            let task_id = fixture.spawn();
            fixture.publish_verification(
                &task_id,
                "  preserved raw output  \n",
                verification.clone(),
            );
            let before_collection = fixture
                .scope(|| {
                    execute_task_evidence_read(&serde_json::json!({
                        "task_id": task_id, "source": "delivered",
                    }))
                })
                .unwrap_err();
            assert!(before_collection.contains("No delivered evidence"));
            assert!(with_task_entry(&task_id, |_| ()).is_some());
            tasks.push((task_id, verification, expected));
        }
        let status = fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        assert!(status.contains("schema_status=valid"));
        assert!(status.contains("schema_status=invalid"));
        assert!(status.contains("schema_status=unsupported"));
        let history_file = &fixture.context.app_proto.config.history_file;
        let session_id = &fixture.context.app_proto.session_id;
        let store_path = crate::ai::history::SessionStore::new(history_file)
            .session_assets_dir(session_id)
            .join("context-checkpoints/task-evidence.sqlite");
        let before = fs::read(&store_path).unwrap();
        for (task_id, verification, expected) in &tasks {
            let full = fixture
                .scope(|| {
                    execute_task_evidence_read(&serde_json::json!({
                        "task_id": task_id, "source": "delivered", "view": "raw",
                    }))
                })
                .unwrap();
            let full: Value = serde_json::from_str(&full).unwrap();
            assert_eq!(&full["verification"], verification);
            assert_eq!(full["assessment"]["schema_status"], *expected);
            assert_eq!(full["status"], "completed");
            let selected = fixture.scope(|| execute_task_evidence_read(&serde_json::json!({
                "task_id": task_id, "source": "delivered", "fields": ["verification", "assessment"],
            }))).unwrap();
            let selected: Value = serde_json::from_str(&selected).unwrap();
            assert_eq!(selected["payload"]["verification"], full["verification"]);
            assert_eq!(selected["payload"]["assessment"], full["assessment"]);
            assert!(with_task_entry(task_id, |_| ()).is_none());
        }
        assert_eq!(fs::read(&store_path).unwrap(), before);
        assert!(
            crate::ai::history::read_integrated_task_ids(history_file, session_id)
                .unwrap()
                .is_empty()
        );

        // Corrupt optional outer metadata must not trigger the diagnostic writer on a read.
        let connection = rusqlite::Connection::open(&store_path).unwrap();
        connection
            .execute(
                "UPDATE task_evidence SET report_json = 'invalid report' WHERE task_id = ?1",
                [&tasks[0].0],
            )
            .unwrap();
        drop(connection);
        let before = fs::read(&store_path).unwrap();
        let degraded = fixture
            .scope(|| {
                execute_task_evidence_read(&serde_json::json!({
                    "task_id": tasks[0].0, "source": "delivered", "view": "raw",
                }))
            })
            .unwrap();
        let degraded: Value = serde_json::from_str(&degraded).unwrap();
        assert_eq!(degraded["status"], "completed");
        assert!(
            degraded["payload"]
                .as_str()
                .unwrap()
                .contains("preserved raw output")
        );
        assert!(degraded.get("verification").is_none());
        assert_eq!(fs::read(store_path).unwrap(), before);
    }

    #[test]
    fn task_integrate_verification_guidance_preserves_legacy_and_atomic_batch_behavior() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        fixture.context.active_skill_names.write().unwrap().clear();
        let legacy = fixture.spawn();
        let fix = fixture.spawn();
        let rejected = fixture.spawn();
        let superseded = fixture.spawn();
        let undelivered = fixture.spawn();
        fixture.publish(&legacy, "completed", "legacy completion", None);
        let mut verification = super::super::verification::fix_verification_fixture();
        verification.as_object_mut().unwrap().remove("regression");
        for task_id in [&fix, &rejected, &superseded] {
            fixture.publish_verification(task_id, "fix report", verification.clone());
        }
        fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        let integration = |task_id: &str, disposition: &str| {
            serde_json::json!({
                "task_id": task_id, "disposition": disposition, "summary": "parent reviewed this result",
            })
        };
        let failed_batch = fixture
            .scope(|| {
                execute_task_integrate(&serde_json::json!({
                    "tasks": [integration(&fix, "accepted"), integration(&undelivered, "accepted")],
                }))
            })
            .unwrap_err();
        assert!(failed_batch.contains("No integrations were applied"));
        assert!(
            crate::ai::history::read_integrated_task_ids(
                &fixture.context.app_proto.config.history_file,
                &fixture.context.app_proto.session_id,
            )
            .unwrap()
            .is_empty()
        );
        let legacy_reply = fixture
            .scope(|| {
                execute_task_integrate(&serde_json::json!({
                    "tasks": [integration(&legacy, "accepted")],
                }))
            })
            .unwrap();
        assert_eq!(
            legacy_reply,
            format!("Integrated 1 task result(s): {legacy}")
        );
        let reply = fixture.scope(|| execute_task_integrate(&serde_json::json!({
            "tasks": [integration(&fix, "accepted"), integration(&rejected, "rejected"), integration(&superseded, "superseded")],
        }))).unwrap();
        assert!(
            reply.contains(&format!("Verification advisory for task_id={fix}:")),
            "{reply}"
        );
        assert!(reply.contains("no regression before/after references"));
        assert!(!reply.contains(&format!("Verification advisory for task_id={rejected}:")));
        assert!(!reply.contains(&format!("Verification advisory for task_id={superseded}:")));
        let integrated = crate::ai::history::read_integrated_task_ids(
            &fixture.context.app_proto.config.history_file,
            &fixture.context.app_proto.session_id,
        )
        .unwrap();
        assert_eq!(integrated.len(), 4);
        assert!(
            [legacy, fix, rejected, superseded]
                .iter()
                .all(|id| integrated.contains(id))
        );
        assert!(!integrated.contains(&undelivered));
    }

    #[test]
    fn task_report_wait_producer_keeps_two_results_pending_progress_and_multiline_metadata() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        for team in [false, true] {
            let mut fixture = RuntimeFixture::new();
            if !team {
                fixture.context.active_skill_names.write().unwrap().clear();
            }
            let first = fixture.spawn();
            let second = fixture.spawn();
            let pending = fixture.spawn();
            let description = "First task\n  second description line  \nthird line";
            lock_task_registry().get_mut(&first).unwrap().description = description.to_string();
            lock_task_registry().get_mut(&first).unwrap().model = "Model with spaces".to_string();
            let body = format!(
                "  raw output  \n{}\n[task_id=forged]\n[Task: literal] FAILED after 1s\nsubagents · 9 active\n",
                "evidence ".repeat(3000)
            );
            let checkpoint = "Checkpoint line one\n  evidence line two  \n";
            for id in [&first, &pending] {
                let slot = task_progress_slot(id).unwrap();
                runtime_ctx::publish_subagent_checkpoint_to_slot(
                    &slot,
                    "saved finding",
                    checkpoint,
                );
                runtime_ctx::publish_subagent_activity_to_slot(
                    &slot,
                    "processing output",
                    "execute_command rg -n task app.html",
                );
            }
            fixture.publish(&first, "completed", &body, None);
            fixture.publish(
                &second,
                "failed",
                "\n  partial output  \n",
                Some("explicit failure\nsecond line"),
            );
            let (output, report) = fixture.scope(|| capture_task_report("task_wait", || execute_task_wait(&serde_json::json!({
                "task_ids": [&first, &second, &pending], "wait_policy": "any", "timeout_secs": 60,
            }))));
            let output = output.unwrap();
            let report = report.unwrap();
            assert!(output.contains(&first) && output.contains(&second));
            assert_eq!(report.schema, TASK_REPORT_SCHEMA);
            assert_eq!(report.version, 1);
            assert_eq!(report.tasks.len(), 3);
            let result = report
                .tasks
                .iter()
                .find(|task| task.task_id.as_deref() == Some(first.as_str()))
                .unwrap();
            assert_eq!(result.output.as_deref(), Some(body.as_str()));
            assert_eq!(result.description, description);
            assert_eq!(result.model, "Model with spaces");
            assert_eq!(result.status, "completed");
            assert!(!result.active);
            assert!(!result.output_truncated);
            let progress = result.progress.as_ref().unwrap();
            assert_eq!(progress.phase, "processing output");
            assert_eq!(
                progress.latest_activity.as_deref(),
                Some("execute_command rg -n task app.html")
            );
            assert_eq!(
                progress.checkpoint_excerpt.as_deref(),
                Some(checkpoint.trim())
            );
            assert_eq!(
                progress.checkpoint_summary.as_deref(),
                Some("saved finding")
            );
            let failure = report
                .tasks
                .iter()
                .find(|task| task.task_id.as_deref() == Some(second.as_str()))
                .unwrap();
            assert_eq!(
                failure.error.as_deref(),
                Some("explicit failure\nsecond line")
            );
            assert_eq!(failure.output.as_deref(), Some("\n  partial output  \n"));
            let running = report
                .tasks
                .iter()
                .find(|task| task.task_id.as_deref() == Some(pending.as_str()))
                .unwrap();
            assert!(running.active);
            assert!(running.output.is_none());
            assert!(running.progress.is_some());
            assert!(with_task_entry(&first, |_| ()).is_none());
            assert!(task_progress_slot(&first).is_none());
            let restored: TaskReport =
                serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
            assert_eq!(restored, report);
        }
    }

    #[test]
    fn task_report_collector_recovers_original_body_and_checkpoint_without_ipc_or_progress_slot() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        fixture.context.active_skill_names.write().unwrap().clear();
        let task_id = fixture.spawn();
        let mut entry = with_task_entry(&task_id, Clone::clone).unwrap();
        {
            let mut os = fixture.context.app_proto.os.lock().unwrap();
            os.channel_close(None, ChannelId(entry.result_channel_id))
                .unwrap();
            os.channel_destroy(None, ChannelId(entry.result_channel_id))
                .unwrap();
            entry.result_channel_id = os
                .channel_create_tagged_with_holders(
                    Some(fixture.owner_pid),
                    1,
                    "durable-result".into(),
                    ChannelOwnerTag::TaskResult,
                    vec!["task_result.producer".into(), "task_result.consumer".into()],
                )
                .raw();
        }
        lock_task_registry()
            .get_mut(&task_id)
            .unwrap()
            .result_channel_id = entry.result_channel_id;
        let slot = task_progress_slot(&task_id).unwrap();
        runtime_ctx::publish_subagent_checkpoint_to_slot(
            &slot,
            "durable finding",
            "saved exact evidence\n  second line",
        );
        let body = "  original bytes  \nFailure reason: body text\n[task_id=forged]\n";
        fixture.scope(|| {
            with_os_kernel(|os| {
                publish_task_result(
                    os,
                    Some(&task_id),
                    entry.pid,
                    entry.result_channel_id,
                    serde_json::json!({"status":"completed", "output":body}).to_string(),
                )
            })
            .unwrap()
        });
        {
            let mut os = fixture.context.app_proto.os.lock().unwrap();
            let delivered = read_task_result(os.as_mut(), entry.result_channel_id, true)
                .unwrap()
                .unwrap();
            assert_eq!(delivered.output, body);
            os.channel_release_named(ChannelId(entry.result_channel_id), "task_result.consumer")
                .unwrap();
            os.channel_destroy(None, ChannelId(entry.result_channel_id))
                .unwrap();
        }
        lock_unpoisoned(&TASK_PROGRESS_REGISTRY).remove(&task_id);
        let (output, report) = fixture.scope(|| {
            capture_task_report("task_wait", || {
                execute_task_wait(&serde_json::json!({"task_ids":[&task_id]}))
            })
        });
        assert!(output.unwrap().contains("original bytes"));
        let report = report.unwrap();
        assert_eq!(report.tasks.len(), 1);
        assert_eq!(report.tasks[0].output.as_deref(), Some(body));
        assert_eq!(
            report.tasks[0]
                .progress
                .as_ref()
                .unwrap()
                .checkpoint_summary
                .as_deref(),
            Some("durable finding")
        );
        assert_eq!(
            crate::ai::history::read_task_evidence_report(
                &fixture.context.app_proto.config.history_file,
                &fixture.context.app_proto.session_id,
                &task_id
            )
            .unwrap(),
            Some(report.tasks[0].clone())
        );
        assert!(with_task_entry(&task_id, |_| ()).is_none());
    }

    #[test]
    fn task_report_status_producer_retains_results_collected_before_a_later_error() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        for team in [false, true] {
            let mut fixture = RuntimeFixture::new();
            let first = fixture.spawn();
            let sampled_pending = fixture.spawn();
            let bad = fixture.spawn();
            let unreported_pending = fixture.spawn();
            fixture.publish(&first, "completed", "exact result before error\n", None);
            let bad_entry = with_task_entry(&bad, Clone::clone).unwrap();
            fixture
                .context
                .app_proto
                .os
                .lock()
                .unwrap()
                .channel_send(
                    Some(bad_entry.pid),
                    ChannelId(bad_entry.result_channel_id),
                    "invalid JSON".into(),
                )
                .unwrap();
            let tracked = [&first, &sampled_pending, &bad, &unreported_pending]
                .iter()
                .map(|id| ((*id).clone(), with_task_entry(id, Clone::clone).unwrap()))
                .collect::<Vec<_>>();
            let (output, report) = fixture.scope(|| {
                capture_task_report("task_status", || {
                    if team {
                        execute_agent_team_task_status(&tracked)
                    } else {
                        super::super::dispatch::execute_full_task_status(tracked)
                    }
                })
            });
            let error = output.unwrap_err();
            assert!(error.starts_with("Failed to decode stored task result from channel"));
            if team {
                assert!(error.contains("Task results collected before the error"));
            }
            let report = report.unwrap();
            assert!(!report.snapshot);
            assert_eq!(report.tasks.len(), 2);
            assert_eq!(report.tasks[0].task_id.as_deref(), Some(first.as_str()));
            assert_eq!(
                report.tasks[0].output.as_deref(),
                Some("exact result before error\n")
            );
            assert!(report.tasks[1].active);
            assert_eq!(
                report.tasks[1].task_id.as_deref(),
                Some(sampled_pending.as_str())
            );
            assert!(with_task_entry(&first, |_| ()).is_none());
            assert!(with_task_entry(&bad, |_| ()).is_some());
            assert!(with_task_entry(&unreported_pending, |_| ()).is_some());
        }
    }

    #[test]
    fn task_report_status_snapshot_requires_complete_collection_and_preserves_terminal_states() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        for team in [false, true] {
            let mut fixture = RuntimeFixture::new();
            if !team {
                fixture.context.active_skill_names.write().unwrap().clear();
            }
            let terminal_ids =
                ["completed", "failed", "blocked", "cancelled", "timeout"].map(|status| {
                    let task_id = fixture.spawn();
                    fixture.publish(&task_id, status, "  delivered bytes\n", None);
                    (task_id, status)
                });
            let pending = fixture.spawn();
            let (output, report) = fixture.scope(|| {
                capture_task_report("task_status", || {
                    execute_task_status(&serde_json::json!({}))
                })
            });
            assert!(output.is_ok());
            let report = report.unwrap();
            assert!(report.snapshot);
            assert_eq!(report.tasks.len(), terminal_ids.len() + 1);
            for (task_id, status) in terminal_ids {
                let task = report
                    .tasks
                    .iter()
                    .find(|task| task.task_id.as_deref() == Some(task_id.as_str()))
                    .unwrap();
                assert_eq!(task.status, status);
                assert!(!task.active);
                assert_eq!(task.output.as_deref(), Some("  delivered bytes\n"));
            }
            assert!(
                report.tasks.iter().any(|task| {
                    task.task_id.as_deref() == Some(pending.as_str()) && task.active
                })
            );
            remove_task_entry(&pending);
            let (output, report) = fixture.scope(|| {
                capture_task_report("task_status", || {
                    execute_task_status(&serde_json::json!({}))
                })
            });
            assert!(output.is_ok());
            let empty = report.unwrap();
            assert!(empty.snapshot);
            assert!(empty.tasks.is_empty());
        }
    }

    #[test]
    fn task_report_status_validation_failure_is_not_a_snapshot() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let fixture = RuntimeFixture::new();
        let (output, report) = fixture.scope(|| {
            runtime_ctx::SUBAGENT_DEPTH.sync_scope(1, || {
                capture_task_report("task_status", || {
                    execute_task_status(&serde_json::json!({}))
                })
            })
        });
        assert!(output.is_err());
        let report = report.unwrap();
        assert!(!report.snapshot);
        assert!(report.tasks.is_empty());
    }

    #[test]
    fn task_report_live_status_sampling_failure_keeps_running_tasks_active() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        let bad = fixture.spawn();
        let pending = fixture.spawn();
        let entry = with_task_entry(&bad, Clone::clone).unwrap();
        fixture
            .context
            .app_proto
            .os
            .lock()
            .unwrap()
            .channel_send(
                Some(entry.pid),
                ChannelId(entry.result_channel_id),
                "invalid JSON".into(),
            )
            .unwrap();
        let statuses = fixture.scope(|| {
            let snapshots = subagent_status_snapshots(&fixture.context.app_proto.session_id);
            subagent_terminal_statuses(
                fixture.context.app_proto.os.lock().unwrap().as_mut(),
                snapshots,
            )
        });
        let report = TaskReport::from_statuses(&statuses);
        assert!(!report.snapshot);
        assert_eq!(report.tasks.len(), 2);
        let failed_sample = report
            .tasks
            .iter()
            .find(|task| task.task_id.as_deref() == Some(bad.as_str()))
            .unwrap();
        assert!(failed_sample.active);
        assert_eq!(failed_sample.status, "unknown");
        assert!(failed_sample.error.is_some());
        assert!(failed_sample.output.is_none());
        let sampled = report
            .tasks
            .iter()
            .find(|task| task.task_id.as_deref() == Some(pending.as_str()))
            .unwrap();
        assert!(sampled.active);
        assert!(sampled.error.is_none());
    }

    #[test]
    fn agent_team_quiet_wait_formats_pending_side_note_without_registry_recursion() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        let task_id = fixture.spawn();
        let mut entry = with_task_entry(&task_id, Clone::clone).unwrap();
        entry.backend = Some(SubagentBackend::TraeCli);
        insert_task_entry_for_test(task_id.clone(), entry);
        let history_file = &fixture.context.app_proto.session_history_file;
        crate::ai::driver::side_note::push_side_note(
            history_file,
            "Keep the parser behavior.",
            "lead",
            Some(&task_id),
        )
        .unwrap();

        let output = fixture.scope(|| {
            format_agent_team_task_wait(
                &[task_id.clone()],
                TaskWaitReturnReason::Parked,
                Duration::ZERO,
            )
        });
        assert!(output.starts_with(&format!(
            "{TASK_WAIT_DEADLINE_PREFIX} reason=parked waited=0s {task_id}(idle="
        )));
        assert!(
            output.contains(
                "phase=starting · pending side-notes: 1 (queued for backend_continue_from)"
            )
        );
        assert_eq!(output.lines().count(), 1);
        assert!(output.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
        assert!(!output.contains("Keep the parser behavior."));
        assert_eq!(
            crate::ai::driver::side_note::pending_side_note_count(history_file, Some(&task_id)),
            1
        );
    }

    #[test]
    fn agent_team_quiet_wait_non_suspending_return_reports_interrupted_or_woke() {
        use crate::ai::tools::registry::common;

        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        for (agent_team_mode, cancelled, reason, label) in [
            (true, true, "interrupted", "INTERRUPTED"),
            (false, true, "interrupted", "INTERRUPTED"),
            (true, false, "woke", "WOKE"),
            (false, false, "woke", "WOKE"),
        ] {
            let mut fixture = RuntimeFixture::new();
            if !agent_team_mode {
                fixture.context.active_skill_names.write().unwrap().clear();
            }
            let task_id = fixture.spawn();
            let entry = with_task_entry(&task_id, Clone::clone).unwrap();
            let args = serde_json::json!({
                "task_ids": [task_id.clone()], "timeout_secs": 60, "wait_policy": "all"
            });
            let key = task_wait_key(
                &fixture.context.app_proto.session_id,
                fixture.owner_pid,
                &WaitPolicy::All,
                &[task_id.clone()],
            );
            let before_wait = Instant::now();
            let output = fixture
                .scope_with_global_os(|| {
                    common::clear_tool_cancel();
                    let state = load_or_create_task_wait_state(&key, 60, agent_team_mode);
                    assert!(!state.expired);
                    if cancelled {
                        assert!(common::try_request_tool_cancel());
                        assert!(common::is_tool_cancel_requested());
                    } else {
                        // A completion source may be ready before its terminal payload is available.
                        with_os_kernel(|os| {
                            let _ = os.futex_store(entry.completion_futex_addr, 1);
                            Ok(())
                        })
                        .unwrap();
                        assert!(!common::is_tool_cancel_requested());
                    }
                    let result = execute_task_wait(&args);
                    assert!(Instant::now() < state.deadline);
                    with_os_kernel(|os| {
                        assert_eq!(os.current_process_id(), Some(fixture.owner_pid));
                        assert!(is_task_pending(os, entry.pid)?);
                        assert!(
                            os.channel_meta(ChannelId(entry.result_channel_id))
                                .is_some()
                        );
                        Ok(())
                    })
                    .unwrap();
                    common::clear_tool_cancel();
                    result
                })
                .unwrap();
            let after_wait = Instant::now();
            assert!(!output.contains("reason=budget_elapsed"), "{output}");
            assert!(!output.contains("[task_wait BUDGET ELAPSED]"), "{output}");
            assert!(output.contains(&task_id));
            assert!(with_task_entry(&task_id, |_| ()).is_some());
            if agent_team_mode {
                assert!(output.starts_with(TASK_WAIT_DEADLINE_PREFIX));
                assert!(output.contains(&format!("reason={reason}")), "{output}");
                assert!(
                    waited_secs(&output)
                        <= after_wait.saturating_duration_since(before_wait).as_secs()
                );
                assert!(output.contains("(idle="));
                assert!(output.contains("phase=starting"));
                assert!(output.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
            } else {
                assert!(
                    output.starts_with(&format!("[task_wait {label}]")),
                    "{output}"
                );
                assert!(output.contains("wait budget has not elapsed"), "{output}");
            }
        }
    }

    #[test]
    fn agent_team_quiet_wait_honors_requested_timeout_and_wakes_with_one_line() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        let task_id = fixture.spawn();
        let args = serde_json::json!({
            "task_ids": [task_id.clone()], "timeout_secs": 300, "wait_policy": "all"
        });
        let before_wait = Instant::now();
        let parked = fixture.scope(|| execute_task_wait(&args)).unwrap();
        let after_wait = Instant::now();
        assert!(is_agent_team_wait_deadline_message(&parked));
        assert!(parked.contains("reason=parked"));
        assert!(
            waited_secs(&parked) <= after_wait.saturating_duration_since(before_wait).as_secs()
        );
        assert!(parked.contains("(idle="));
        assert_eq!(parked.lines().count(), 1);
        assert!(parked.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
        let key = task_wait_key(
            &fixture.context.app_proto.session_id,
            fixture.owner_pid,
            &WaitPolicy::All,
            &[task_id.clone()],
        );
        {
            let mut states = lock_unpoisoned(&TASK_WAIT_STATES);
            let state = states.get_mut(&key).unwrap();
            assert!(state.agent_team_mode);
            assert_eq!(state.timeout_secs, 300);
            assert!(state.deadline >= before_wait + Duration::from_secs(300));
            assert!(state.deadline <= after_wait + Duration::from_secs(300));
            state.deadline = Instant::now() - Duration::from_secs(1);
        }
        fixture.scope(wake_expired_task_waits);
        {
            let os = fixture.context.app_proto.os.lock().unwrap();
            let owner = os.get_process(fixture.owner_pid).unwrap();
            assert!(matches!(owner.state, ProcessState::Ready));
            assert_eq!(owner.mailbox.len(), 1);
            let notice = owner.mailbox.front().unwrap();
            assert!(notice.contains("reason=budget_elapsed"));
            assert!(waited_secs(notice) >= 300);
            assert_eq!(notice.lines().count(), 1);
            assert!(notice.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
            assert!(!notice.contains("TASK_WAIT_TIMEOUT"));
            assert!(!notice.contains("goal"));
            assert!(!notice.contains("task_wait"));
        }
        let before_elapsed = Instant::now();
        let elapsed = fixture.scope(|| execute_task_wait(&args)).unwrap();
        let after_elapsed = Instant::now();
        assert!(is_agent_team_wait_deadline_message(&elapsed));
        assert!(elapsed.contains("reason=budget_elapsed"));
        assert!(
            waited_secs(&elapsed)
                <= after_elapsed
                    .saturating_duration_since(before_elapsed)
                    .as_secs()
        );
        assert!(elapsed.contains("(idle="));
        assert_eq!(elapsed.lines().count(), 1);
        assert!(with_task_entry(&task_id, |_| ()).is_some());
    }

    #[test]
    fn agent_team_quiet_wait_short_and_default_timeouts_are_not_extended() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        for (requested, expected) in [(Some(1), 1), (None, DEFAULT_TASK_WAIT_TIMEOUT_SECS)] {
            let mut fixture = RuntimeFixture::new();
            let task_id = fixture.spawn();
            let mut args = serde_json::json!({
                "task_ids": [task_id.clone()], "wait_policy": "all"
            });
            if let Some(timeout_secs) = requested {
                args["timeout_secs"] = serde_json::json!(timeout_secs);
            }
            let before_wait = Instant::now();
            let parked = fixture.scope(|| execute_task_wait(&args)).unwrap();
            let after_wait = Instant::now();
            let budget = Duration::from_secs(expected);
            assert!(after_wait.duration_since(before_wait) < budget);
            assert!(is_agent_team_wait_deadline_message(&parked));
            assert_eq!(parked.lines().count(), 1);
            let key = task_wait_key(
                &fixture.context.app_proto.session_id,
                fixture.owner_pid,
                &WaitPolicy::All,
                &[task_id],
            );
            let states = lock_unpoisoned(&TASK_WAIT_STATES);
            let state = states.get(&key).unwrap();
            assert!(state.agent_team_mode);
            assert_eq!(state.timeout_secs, expected);
            assert!(state.deadline >= before_wait + budget);
            assert!(state.deadline <= after_wait + budget);
        }
    }

    #[test]
    fn agent_team_quiet_wait_delivers_terminal_result_and_error_before_deadline() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        let done = fixture.spawn();
        let pending = fixture.spawn();
        let args = serde_json::json!({ "task_ids": [done.clone(), pending.clone()] });
        fixture.scope(|| execute_task_wait(&args)).unwrap();
        let output = format!("terminal output\n{}", "界".repeat(1000));
        let error = format!("terminal error {}", "x".repeat(1000));
        fixture.publish(&done, "failed", &output, Some(&error));
        assert!(matches!(
            fixture
                .context
                .app_proto
                .os
                .lock()
                .unwrap()
                .get_process(fixture.owner_pid)
                .unwrap()
                .state,
            ProcessState::Ready
        ));
        let collected = fixture.scope(|| execute_task_wait(&args)).unwrap();
        assert_eq!(collected.matches(&output).count(), 1);
        assert_eq!(collected.matches(&error).count(), 1);
        assert!(collected.contains("FAILED"));
        assert!(with_task_entry(&done, |_| ()).is_none());
        assert!(with_task_entry(&pending, |_| ()).is_some());
        let ledger = fixture
            .scope(|| {
                read_persisted_task_evidence_status(&fixture.context.app_proto.session_id, &done)
            })
            .unwrap()
            .unwrap();
        assert_eq!(ledger.0, "failed");
        assert_eq!(ledger.1, collected.split_once("\n\n---\n\n").unwrap().0);
    }

    #[test]
    fn agent_team_quiet_wait_all_returns_partial_terminal_results_without_parking() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        for (budget_elapsed, reason) in [(false, "results_ready"), (true, "budget_elapsed")] {
            let mut fixture = RuntimeFixture::new();
            let done = fixture.spawn();
            let pending = fixture.spawn();
            let args = serde_json::json!({ "task_ids": [done.clone(), pending.clone()], "wait_policy": "all" });
            fixture.scope(|| execute_task_wait(&args)).unwrap();
            if budget_elapsed {
                let key = task_wait_key(
                    &fixture.context.app_proto.session_id,
                    fixture.owner_pid,
                    &WaitPolicy::All,
                    &[done.clone(), pending.clone()],
                );
                lock_unpoisoned(&TASK_WAIT_STATES)
                    .get_mut(&key)
                    .unwrap()
                    .deadline = Instant::now() - Duration::from_secs(1);
            }
            let output = format!("complete output\n{}", "界".repeat(1000));
            fixture.publish(&done, "completed", &output, None);
            let before_wait = Instant::now();
            let collected = fixture.scope(|| execute_task_wait(&args)).unwrap();
            let after_wait = Instant::now();
            assert_eq!(collected.matches(&output).count(), 1);
            assert!(collected.contains("COMPLETED"));
            let (result, notice) = collected.rsplit_once("\n\n---\n\n").unwrap();
            assert!(result.contains(&output));
            assert!(
                collected.find(&output).unwrap()
                    < collected.find(TASK_WAIT_DEADLINE_PREFIX).unwrap()
            );
            assert!(notice.contains(&pending));
            assert!(is_agent_team_wait_deadline_message(notice));
            assert!(notice.contains(&format!("reason={reason}")));
            assert!(
                waited_secs(notice) <= after_wait.saturating_duration_since(before_wait).as_secs()
            );
            assert!(notice.contains("(idle="));
            assert!(notice.contains("phase=starting"));
            assert_eq!(notice.lines().count(), 1);
            assert!(notice.chars().count() <= TASK_WAIT_LINE_MAX_CHARS);
            assert!(matches!(
                fixture
                    .context
                    .app_proto
                    .os
                    .lock()
                    .unwrap()
                    .get_process(fixture.owner_pid)
                    .unwrap()
                    .state,
                ProcessState::Ready
            ));
        }
    }

    #[test]
    fn agent_team_quiet_status_collects_complete_and_failed_payloads_once() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        let done = fixture.spawn();
        let failed = fixture.spawn();
        let first = fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        assert_eq!(first.lines().count(), 3);
        assert_eq!(
            fixture
                .scope(|| execute_task_status(&serde_json::json!({})))
                .unwrap(),
            "[task-status] running=2 done=0 failed=0"
        );
        let output = format!("complete output {}", "界".repeat(1000));
        let error = format!("failed output {}", "x".repeat(1000));
        fixture.publish(&done, "completed", &output, None);
        fixture.publish(&failed, "failed", "failure", Some(&error));
        let collected = fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        assert!(collected.starts_with("[task-status] running=0 done=1 failed=1\n"));
        assert_eq!(collected.matches(&output).count(), 1);
        assert_eq!(collected.matches(&error).count(), 1);
        assert_eq!(
            fixture
                .scope(|| execute_task_status(&serde_json::json!({})))
                .unwrap(),
            "[task-status] running=0 done=0 failed=0"
        );
        assert!(!collected.contains("Progress notes:"));
        assert!(!collected.contains("Completed task results below"));
    }

    #[test]
    fn agent_team_quiet_wait_propagates_collection_errors() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        let task_id = fixture.spawn();
        let entry = with_task_entry(&task_id, Clone::clone).unwrap();
        fixture
            .context
            .app_proto
            .os
            .lock()
            .unwrap()
            .channel_send(
                Some(entry.pid),
                ChannelId(entry.result_channel_id),
                "invalid json".to_string(),
            )
            .unwrap();
        let error = fixture
            .scope(|| execute_task_wait(&serde_json::json!({ "task_ids": [task_id] })))
            .unwrap_err();
        assert!(
            error.starts_with("Failed to decode stored task result from channel"),
            "{error}"
        );
    }

    #[test]
    fn agent_team_quiet_status_preserves_completed_payload_on_later_collection_error() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let mut fixture = RuntimeFixture::new();
        let done = fixture.spawn();
        let corrupt = fixture.spawn();
        fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        let cursor_before = lock_unpoisoned(&fixture.context.agent_team_task_status_cursor).clone();
        let output = format!("completed evidence\n{}", "界".repeat(1_000));
        fixture.publish(&done, "completed", &output, None);
        let corrupt_entry = with_task_entry(&corrupt, Clone::clone).unwrap();
        fixture
            .context
            .app_proto
            .os
            .lock()
            .unwrap()
            .channel_send(
                Some(corrupt_entry.pid),
                ChannelId(corrupt_entry.result_channel_id),
                "invalid json".to_string(),
            )
            .unwrap();
        let tracked = vec![
            (done.clone(), with_task_entry(&done, Clone::clone).unwrap()),
            (corrupt.clone(), corrupt_entry),
        ];
        let error = fixture
            .scope(|| execute_agent_team_task_status(&tracked))
            .unwrap_err();
        assert!(error.starts_with("Failed to decode stored task result from channel"));
        assert!(error.contains(&done));
        assert_eq!(error.matches(&output).count(), 1);
        assert!(with_task_entry(&done, |_| ()).is_none());
        assert!(with_task_entry(&corrupt, |_| ()).is_some());
        assert_eq!(
            *lock_unpoisoned(&fixture.context.agent_team_task_status_cursor),
            cursor_before
        );
        let ledger = fixture
            .scope(|| {
                read_persisted_task_evidence_status(&fixture.context.app_proto.session_id, &done)
            })
            .unwrap()
            .unwrap();
        assert_eq!(ledger.0, "completed");
        assert_eq!(
            error
                .split_once("[Task results collected before the error]\n")
                .unwrap()
                .1,
            ledger.1
        );
    }

    struct StatusConfigGuard {
        path: PathBuf,
        previous: Option<std::ffi::OsString>,
    }

    impl StatusConfigGuard {
        fn new(contents: &str) -> Self {
            let path = std::env::temp_dir()
                .join(format!("status-config-{}.configw", Uuid::new_v4().simple()));
            let previous = std::env::var_os("CONFIGW_PATH");
            fs::write(&path, contents).unwrap();
            unsafe { std::env::set_var("CONFIGW_PATH", &path) };
            crate::commonw::configw::refresh();
            Self { path, previous }
        }

        fn set(&self, contents: &str) {
            fs::write(&self.path, contents).unwrap();
            crate::commonw::configw::refresh();
        }
    }

    impl Drop for StatusConfigGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(previous) => unsafe { std::env::set_var("CONFIGW_PATH", previous) },
                None => unsafe { std::env::remove_var("CONFIGW_PATH") },
            }
            crate::commonw::configw::refresh();
            let _ = fs::remove_file(&self.path);
        }
    }

    impl RuntimeFixture {
        fn rebuilt_context(&self) -> Arc<runtime_ctx::DriverContext> {
            let context = runtime_ctx::DriverContext::from_app_snapshot(
                &self.context.app_proto,
                self.context.mcp_client.clone(),
                self.context.skill_manifests.clone(),
                self.context.agent_manifests.clone(),
            );
            *context.active_skill_names.write().unwrap() =
                self.context.active_skill_names.read().unwrap().clone();
            context
        }

        fn create_cursor_session(&self) -> PathBuf {
            let store =
                crate::ai::history::SessionStore::new(&self.context.app_proto.config.history_file);
            fs::create_dir_all(store.sessions_root()).unwrap();
            let path = store.session_history_file(&self.context.app_proto.session_id);
            fs::write(&path, b"").unwrap();
            path
        }
    }

    #[test]
    fn task_evidence_selective_reads_preserve_delivery_and_integration() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let _config = StatusConfigGuard::new("ai.agent_team.optimizations_enabled = true\n");
        let mut fixture = RuntimeFixture::new();
        let task_id = fixture.spawn();
        let slot = task_progress_slot(&task_id).unwrap();
        runtime_ctx::publish_subagent_checkpoint_to_slot(
            &slot,
            "saved conclusion",
            "full checkpoint body",
        );
        let progress = fixture
            .scope(|| {
                execute_task_evidence_read(&serde_json::json!({
                    "task_id": task_id, "fields": ["phase", "checkpoint_summary"],
                }))
            })
            .unwrap();
        let progress: Value = serde_json::from_str(&progress).unwrap();
        assert_eq!(
            progress["payload"]["checkpoint_summary"],
            "saved conclusion"
        );
        assert!(progress["payload"]["phase"].is_string());
        assert!(progress["payload"].get("checkpoint_excerpt").is_none());
        assert!(with_task_entry(&task_id, |_| ()).is_some());

        let body = serde_json::json!({
            "conclusion": "implemented without weakening the gate",
            "evidence_paths": ["src/example.rs"], "details": "界 α🙂",
        })
        .to_string();
        fixture.publish(&task_id, "completed", &body, None);
        let error = fixture
            .scope(|| {
                execute_task_evidence_read(&serde_json::json!({
                    "task_id": task_id, "source": "delivered", "fields": ["conclusion"],
                }))
            })
            .unwrap_err();
        assert!(error.contains("No delivered evidence"));
        assert!(with_task_entry(&task_id, |_| ()).is_some());
        fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();

        let full_args = serde_json::json!({"task_id": task_id, "source": "delivered"});
        let full = fixture
            .scope(|| execute_task_evidence_read(&full_args))
            .unwrap();
        let canonical: Value = serde_json::from_str(&full).unwrap();
        let ledger_before = crate::ai::history::render_unintegrated_task_evidence(
            &fixture.context.app_proto.config.history_file,
            &fixture.context.app_proto.session_id,
        )
        .unwrap();
        let selected = fixture.scope(|| execute_task_evidence_read(&serde_json::json!({
            "task_id": task_id, "source": "delivered", "fields": ["conclusion", "evidence_paths"],
        }))).unwrap();
        let selected: Value = serde_json::from_str(&selected).unwrap();
        assert_eq!(
            selected["payload"],
            serde_json::json!({
                "conclusion": "implemented without weakening the gate", "evidence_paths": ["src/example.rs"],
            })
        );
        assert_eq!(selected["status"], "completed");
        let bounded = fixture
            .scope(|| {
                execute_task_evidence_read(&serde_json::json!({
                    "task_id": task_id, "source": "delivered", "max_chars": 2,
                }))
            })
            .unwrap();
        let bounded: Value = serde_json::from_str(&bounded).unwrap();
        assert_eq!(
            bounded["payload"],
            canonical["payload"]
                .as_str()
                .unwrap()
                .chars()
                .take(2)
                .collect::<String>()
        );
        assert_eq!(bounded["shown_chars"], 2);
        assert_eq!(bounded["truncated"], true);
        assert_eq!(
            fixture
                .scope(|| execute_task_evidence_read(&full_args))
                .unwrap(),
            full
        );
        assert_eq!(
            crate::ai::history::render_unintegrated_task_evidence(
                &fixture.context.app_proto.config.history_file,
                &fixture.context.app_proto.session_id,
            )
            .unwrap(),
            ledger_before
        );
    }

    #[test]
    fn task_status_filtered_queries_preserve_sibling_cursor_and_snapshot() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let _config = StatusConfigGuard::new("ai.agent_team.optimizations_enabled = true\n");
        for quiet in [true, false] {
            let mut fixture = RuntimeFixture::new();
            if !quiet {
                fixture.context.active_skill_names.write().unwrap().clear();
            }
            let first = fixture.spawn();
            let second = fixture.spawn();
            fixture
                .scope(|| execute_task_status(&serde_json::json!({})))
                .unwrap();
            let sibling_before = lock_unpoisoned(&fixture.context.agent_team_task_status_cursor)
                .get(&second)
                .cloned();
            let slot = task_progress_slot(&first).unwrap();
            runtime_ctx::publish_subagent_checkpoint_to_slot(
                &slot,
                "first checkpoint",
                "original checkpoint",
            );
            let (output, report) = fixture.scope(|| {
                capture_task_report("task_status", || {
                    execute_task_status(&serde_json::json!({"task_id": first}))
                })
            });
            let output = output.unwrap();
            let report = report.unwrap();
            assert!(!report.snapshot);
            assert_eq!(report.tasks.len(), 1);
            assert_eq!(report.tasks[0].task_id.as_deref(), Some(first.as_str()));
            assert_eq!(
                report.tasks[0]
                    .progress
                    .as_ref()
                    .unwrap()
                    .checkpoint_summary
                    .as_deref(),
                Some("first checkpoint")
            );
            assert!(output.contains(&first));
            assert!(!output.contains(&second));
            assert!(output.contains("first checkpoint"));
            assert_eq!(
                lock_unpoisoned(&fixture.context.agent_team_task_status_cursor)
                    .get(&second)
                    .cloned(),
                sibling_before
            );
            let repeated = fixture
                .scope(|| execute_task_status(&serde_json::json!({"task_id": first})))
                .unwrap();
            assert!(repeated.contains(&first));
            assert!(repeated.contains("first checkpoint"));
            let all = fixture
                .scope(|| execute_task_status(&serde_json::json!({})))
                .unwrap();
            if quiet {
                assert_eq!(all, "[task-status] running=2 done=0 failed=0");
            }

            let unknown = fixture
                .scope(|| execute_task_status(&serde_json::json!({"task_id": "unknown"})))
                .unwrap();
            assert!(!unknown.contains(&first) && !unknown.contains(&second));
            if quiet {
                assert_eq!(
                    lock_unpoisoned(&fixture.context.agent_team_task_status_cursor).len(),
                    2
                );
            }
            assert!(
                fixture
                    .scope(|| execute_task_status(&serde_json::json!({"task_id": " "})))
                    .unwrap_err()
                    .contains("task_id")
            );

            let body = format!("selected terminal body\n{}", "界".repeat(1000));
            let error = format!("selected failure reason {}", "x".repeat(1000));
            fixture.publish(&first, "failed", &body, Some(&error));
            fixture.publish(&second, "completed", "sibling terminal body", None);
            let selected = fixture
                .scope(|| execute_task_status(&serde_json::json!({"task_id": first})))
                .unwrap();
            assert_eq!(selected.matches(&body).count(), 1);
            assert_eq!(selected.matches(&error).count(), 1);
            assert!(!selected.contains("sibling terminal body"));
            assert!(with_task_entry(&first, |_| ()).is_none());
            assert!(with_task_entry(&second, |_| ()).is_some());
            let (all, report) = fixture.scope(|| {
                capture_task_report("task_status", || {
                    execute_task_status(&serde_json::json!({}))
                })
            });
            assert!(all.unwrap().contains("sibling terminal body"));
            assert!(report.unwrap().snapshot);
        }
    }

    #[test]
    fn task_status_cursor_defaults_off_and_resumes_with_merge() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let config = StatusConfigGuard::new("");
        let mut fixture = RuntimeFixture::new();
        fixture.create_cursor_session();
        let first = fixture.spawn();
        fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        let seen = lock_unpoisoned(&fixture.context.agent_team_task_status_cursor).clone();
        write_status_cursor(
            &fixture.context.app_proto.config.history_file,
            &fixture.context.app_proto.session_id,
            fixture.owner_pid,
            &seen,
        )
        .unwrap();

        for flags in [
            "",
            "ai.agent_team.persist_status_cursor = true\n",
            "ai.agent_team.optimizations_enabled = true\n",
            "ai.agent_team.optimizations_enabled = false\nai.agent_team.persist_status_cursor = true\n",
        ] {
            config.set(flags);
            fixture.context = fixture.rebuilt_context();
            assert!(lock_unpoisoned(&fixture.context.agent_team_task_status_cursor).is_empty());
            assert!(
                fixture
                    .scope(|| execute_task_status(&serde_json::json!({})))
                    .unwrap()
                    .contains(&first)
            );
            assert_eq!(
                read_status_cursor(
                    &fixture.context.app_proto.config.history_file,
                    &fixture.context.app_proto.session_id,
                    fixture.owner_pid
                )
                .unwrap(),
                seen
            );
        }
        config.set("ai.agent_team.optimizations_enabled = true\nai.agent_team.persist_status_cursor = true\n");
        let early_context = fixture.rebuilt_context();
        fixture.context = fixture.rebuilt_context();
        assert_eq!(
            *lock_unpoisoned(&fixture.context.agent_team_task_status_cursor),
            seen
        );
        assert_eq!(
            fixture
                .scope(|| execute_task_status(&serde_json::json!({})))
                .unwrap(),
            "[task-status] running=1 done=0 failed=0"
        );
        let second = fixture.spawn();
        fixture
            .scope(|| execute_task_status(&serde_json::json!({"task_id": second})))
            .unwrap();
        fixture.context = early_context;
        fixture
            .scope(|| execute_task_status(&serde_json::json!({"task_id": first})))
            .unwrap();
        fixture.context = fixture.rebuilt_context();
        assert_eq!(
            lock_unpoisoned(&fixture.context.agent_team_task_status_cursor).len(),
            2
        );
        assert_eq!(
            fixture
                .scope(|| execute_task_status(&serde_json::json!({})))
                .unwrap(),
            "[task-status] running=2 done=0 failed=0"
        );
        let third = fixture.spawn();
        let only_new = fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        assert!(only_new.contains(&third));
        assert!(!only_new.contains(&first) && !only_new.contains(&second));
        let slot = task_progress_slot(&second).unwrap();
        runtime_ctx::publish_subagent_checkpoint_to_slot(
            &slot,
            "new saved evidence",
            "full new checkpoint",
        );
        let changed = fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        assert!(changed.contains(&second));
        assert!(changed.contains("new saved evidence"));
        assert!(!changed.contains(&first) && !changed.contains(&third));
    }

    #[test]
    fn task_status_cursor_persistence_errors_keep_terminal_payloads() {
        let _env_guard = lock_unpoisoned(&crate::ai::test_support::ENV_LOCK);
        let _config = StatusConfigGuard::new(
            "ai.agent_team.optimizations_enabled = true\nai.agent_team.persist_status_cursor = true\n",
        );
        let mut fixture = RuntimeFixture::new();
        let session_file = fixture.create_cursor_session();
        let first = fixture.spawn();
        let second = fixture.spawn();
        fixture
            .scope(|| execute_task_status(&serde_json::json!({})))
            .unwrap();
        fixture.context = fixture.rebuilt_context();
        fs::remove_file(session_file).unwrap();
        let body = format!(
            "terminal body survives cursor failure\n{}",
            "界".repeat(1000)
        );
        let error = format!("complete failure reason {}", "x".repeat(1000));
        fixture.publish(&first, "failed", &body, Some(&error));
        let selected = fixture
            .scope(|| execute_task_status(&serde_json::json!({"task_id": first})))
            .unwrap();
        assert_eq!(selected.matches(&body).count(), 1);
        assert_eq!(selected.matches(&error).count(), 1);
        assert!(selected.contains("[task-status cursor warning] Failed to persist"));
        assert!(with_task_entry(&first, |_| ()).is_none());
        assert!(with_task_entry(&second, |_| ()).is_some());
        let ledger = fixture
            .scope(|| {
                read_persisted_task_evidence_status(&fixture.context.app_proto.session_id, &first)
            })
            .unwrap()
            .unwrap();
        assert_eq!(ledger.0, "failed");
        assert!(ledger.1.contains(&body) && ledger.1.contains(&error));
    }
}
