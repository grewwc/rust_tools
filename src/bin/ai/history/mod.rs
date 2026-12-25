mod archive;
mod blob;
mod checkpoint;
pub(crate) mod compress;
mod markdown;
#[cfg(test)]
#[path = "compress/prefix_cert_integration_tests.rs"]
mod prefix_cert_integration_tests;
pub(in crate::ai) mod reply_reference;
pub(in crate::ai) mod session_snapshot;
mod sessions;
mod sqlite;
mod suspended;
mod task_evidence;
pub(in crate::ai) mod tool_guidance;
mod types;

/// The "model summarization" port the history compressor depends on
/// (dependency inversion): the persistence layer never calls the request
/// pipeline directly; `request/aux.rs` implements this for `App` and injects
/// it.
///
/// Note: `&self` and `messages` share the same lifetime `'a`. The summary
/// future borrows both; if they had independent lifetimes, the returned
/// `Box<dyn Future + Send + '_>` could not satisfy both borrow lifetimes in
/// type checking (`lifetime may not live long enough`).
pub(in crate::ai) trait HistoryMessageSummarizer {
    fn summarize_history_messages<'a>(
        &'a self,
        messages: &'a [Message],
        max_chars: usize,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send + 'a>>;
}

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::ai::types::App;
use aios_kernel::flock::is_sqlite_path;
#[cfg(test)]
pub(in crate::ai) use blob::append_history_with_reasoning_source_for_test;
#[allow(unused_imports)]
pub(in crate::ai) use blob::{
    append_history, append_history_messages, append_history_messages_for_model, build_message_arr,
    coalesce_repeated_wait_wake_notes, delete_history_artifacts, parse_history_blob,
    replace_history_messages, truncate_history_messages,
};
#[allow(unused_imports)]
pub(in crate::ai) use checkpoint::{
    CheckpointBranch, CheckpointHead, CheckpointInfo, CheckpointStore,
    MAX_CHECKPOINT_STORAGE_BYTES, MAX_CHECKPOINTS_PER_SESSION, checkpoint_status_label,
    is_reserved_checkpoint_name,
};
#[allow(unused_imports)]
pub(in crate::ai) use compress::messages_history_budget_chars_pub;
#[allow(unused_imports)]
pub(in crate::ai) use compress::value_to_string;
#[allow(unused_imports)]
pub(in crate::ai) use compress::{
    ContextCompressionOutcome, ContextCompressionStatus, compress_messages_for_context,
    compress_messages_for_context_with_outcome,
};
#[allow(unused_imports)]
pub(in crate::ai) use compress::{
    is_summary_note_text, message_billable_chars, messages_total_chars_pub, mid_turn_compress,
    mid_turn_llm_summarize, truncate_last_real_user_message_to_fit,
};
#[allow(unused_imports)]
pub(in crate::ai) use markdown::{messages_to_markdown, messages_to_markdown_capped};
pub(in crate::ai) use sessions::generate_session_summary;
#[allow(unused_imports)]
pub(in crate::ai) use sessions::strip_think_tags;
#[allow(unused_imports)]
pub(in crate::ai) use sessions::{
    PruneSessionDeleteResult, SessionInfo, SessionProxyTarget, SessionServeConfig,
    SessionServeProxy, SessionStore, SessionTitle, SessionTitleOrigin,
    with_sessions_lifecycle_lock,
};
pub(in crate::ai) use sessions::{
    extract_first_sentence, is_question_session_title, is_session_locator_only,
    legacy_session_summary, strip_session_title_image_placeholders, summarize_first_prompt,
};
pub(in crate::ai) use sessions::{is_command_only_user_text, is_slash_command_text};
#[allow(unused_imports)]
pub(in crate::ai) use sqlite::MarkMessageUpdate;
#[allow(unused_imports)]
pub(in crate::ai) use sqlite::fork_history_for_subagent;
pub(in crate::ai) use sqlite::read_previous_turn_messages_sqlite;
pub(in crate::ai) use sqlite::{
    CodexTaskLaunch, read_codex_task_launch, read_traecli_task_sandbox, write_codex_task_launch,
    write_traecli_task_sandbox,
};
#[allow(unused_imports)]
pub(in crate::ai) use sqlite::{
    read_all_messages_sqlite, read_all_messages_sqlite_read_only, read_stored_messages_tail_sqlite,
};
pub(in crate::ai) use sqlite::{
    append_proxy_input_sqlite as append_proxy_input, append_proxy_reply_sqlite as append_proxy_reply,
    begin_proxy_delivery_attempt, clear_proxy_delivery_attempt, commit_proxy_steer, read_proxy_delivery_attempt,
    read_proxy_delivery_reply, save_proxy_delivery_reply, settle_proxy_delivery_reply,
    read_rewind_ledger_messages_sqlite, with_rewind_user_messages_sqlite,
};
#[cfg(feature = "serve")]
pub(in crate::ai) use sqlite::{read_proxy_delivery_prefix_id, read_stored_messages_by_ids_sqlite};

/// Prepare an independent history file for a sub-agent. First dispatch forks
/// the parent history on demand; resume only reuses the existing child file
/// and must never overwrite the evidence the sub-agent has already produced
/// with a fresh parent snapshot.
pub(in crate::ai) fn prepare_subagent_history(
    parent: &Path,
    child: &Path,
    inherit_history: bool,
    initialize: bool,
) -> io::Result<()> {
    if initialize {
        let parent_is_sqlite = is_sqlite_path(parent);
        let child_is_sqlite = is_sqlite_path(child);
        if parent_is_sqlite != child_is_sqlite {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "父子代理历史后端不一致：{} -> {}",
                    parent.display(),
                    child.display()
                ),
            ));
        }
        return match (parent_is_sqlite, inherit_history) {
            (true, true) => fork_history_for_subagent(parent, child),
            (true, false) => sqlite::reset_history_for_subagent(child),
            (false, _) => publish_text_subagent_history(parent, child, inherit_history),
        };
    }
    if child.is_file() {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("子代理历史文件不存在，无法 resume：{}", child.display()),
        ))
    }
}

/// The text history backend cannot use SQLite Online Backup. Write a
/// temporary file in the same directory and then rename it, so the sub-agent
/// never observes a partially staged copy; when the parent file does not
/// exist yet, inheritance is equivalent to an empty history.
fn publish_text_subagent_history(
    parent: &Path,
    child: &Path,
    inherit_history: bool,
) -> io::Result<()> {
    if let Some(dir) = child.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let file_name = child
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("history.txt");
    let temporary = child.with_file_name(format!(
        ".{file_name}.prepare-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let result = (|| {
        if inherit_history && parent.is_file() {
            std::fs::copy(parent, &temporary)?;
        } else {
            std::fs::write(&temporary, b"")?;
        }
        std::fs::rename(&temporary, child)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// A synced sub-agent's history exists only for the duration of its task.
/// After the task stops, remove the main file, SQLite sidecars, the
/// cross-process state-lock file, and the in-process state-lock map entry;
/// the text backend reuses the same cleanup entry point without extra side
/// effects.
///
/// Also clean up the sub-agent's assets directory using the same stem rule
/// (`<stem>.assets`, derived the same way as
/// `driver::side_note::assets_dir_for_history`): plan_state / side_note /
/// working-checkpoint all live under the sub-agent's own assets and become
/// orphan residue once the task ends. The preserved path
/// ([`preserve_subagent_history`]) does not go through here, so sub-agent
/// assets referenced by a preserved history are never deleted by mistake.
pub(in crate::ai) fn delete_subagent_history(path: &Path) -> io::Result<()> {
    let history_result = blob::delete_history_artifacts(path);
    let lock_result = sqlite::delete_session_state_lock(path);
    // Reclaim the in-process per-path lock entry so sub-agent paths (unique
    // by pid/task_id) cannot accumulate and let the SESSION_STATE_LOCKS map
    // grow unboundedly. Runs after the disk cleanup and does not affect its
    // error propagation.
    sqlite::remove_session_state_lock_entry(path);
    let assets_result = delete_subagent_assets_dir(path);
    history_result.and(lock_result).and(assets_result)
}

/// Delete the assets directory derived from a sub-agent history file:
/// `<parent>/<stem>.assets` (stem without the `.sqlite`-style extension),
/// following the same rule as `driver::side_note::assets_dir_for_history`.
/// Only runs when the file name carries a `.subagent-` / `.proc-` derived
/// marker, so passing a main-session path cannot wipe the main session's
/// assets directory; a missing directory counts as success (idempotent).
fn delete_subagent_assets_dir(path: &Path) -> io::Result<()> {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    if !(file_name.contains(".subagent-") || file_name.contains(".proc-")) {
        return Ok(());
    }
    let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
        return Ok(());
    };
    if stem.is_empty() {
        return Ok(());
    }
    let assets_dir = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{stem}.assets"));
    match std::fs::remove_dir_all(&assets_dir) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// The new path of a sub-agent history file in the timeout-preservation
/// scenario (`<original path>.timeout-preserved`).
pub(in crate::ai) fn preserved_subagent_history_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.timeout-preserved", path.display()))
}

/// After a hard pre-timeout, preserve the sub-agent's written history: rename
/// (rather than delete) the main history file so the parent can extract work
/// produced before the timeout; also clean up the original path's SQLite
/// sidecars and state lock to avoid lock residue. Returns the preserved path,
/// or `None` when the history file does not exist (the caller then cleans up
/// as usual).
pub(in crate::ai) fn preserve_subagent_history(path: &Path) -> Option<PathBuf> {
    if !path.exists() {
        return None;
    }
    let preserved = preserved_subagent_history_path(path);
    if is_sqlite_path(path) {
        // WAL-mode SQLite: the sub-agent's cached read connection
        // (history/sqlite/connection.rs `CACHED_READ_CONNS`) stays open past the abort, so the
        // last-connection-close checkpoint never runs and recent committed messages still live in
        // the -wal file. Renaming only the main file would drop them and corrupt the preserved
        // snapshot (SQLITE_IOERR_SHMOPEN on re-open). Use the SQLite Online Backup API, which
        // copies main DB + WAL from one consistent snapshot, then remove the original DB.
        if sqlite::backup_sqlite(path, &preserved).is_err() {
            // Backup unavailable (locked/corrupt): fall back to the plain rename so the
            // pre-timeout artifact is still retained best-effort.
            if std::fs::rename(path, &preserved).is_err()
                && std::fs::copy(path, &preserved).is_err()
            {
                return None;
            }
        }
    } else if std::fs::rename(path, &preserved).is_err() && std::fs::copy(path, &preserved).is_err()
    {
        // Text backend: rename (with copy fallback for cross-device/permission failures).
        return None;
    }
    // `preserved` now supersedes the original path. The backup path keeps the original main file
    // in place, so remove it (plus any SQLite sidecars) to restore the "original path is gone"
    // contract the caller and the recovery reader rely on.
    if let Err(error) = std::fs::remove_file(path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        // A successful rename makes NotFound expected; backup and copy leave removal to this
        // step. Any other failure leaves a stale, uncheckpointed DB at the original
        // path that the sidecar cleanup below no longer protects. Surface it instead of silently
        // discarding it; the preserved main file already exists at this point.
        eprintln!(
            "[Warning] preserved subagent history at {} but failed to remove the original {}: {error}",
            preserved.display(),
            path.display()
        );
    }
    let base = path.to_string_lossy().to_string();
    for suffix in ["-wal", "-shm", "-journal"] {
        let _ = std::fs::remove_file(Path::new(&format!("{base}{suffix}")));
    }
    let _ = sqlite::delete_session_state_lock(path);
    sqlite::remove_session_state_lock_entry(path);
    sqlite::remove_history_revision_cache_entry(path);
    sqlite::remove_history_revision_cache_entry(&preserved);
    Some(preserved)
}

/// Clean up a sub-agent's private memory files: the jsonl body plus the
/// derived `.db` index (together with its WAL/SHM sidecars). Shares the
/// lifecycle of [`delete_subagent_history`]; only called when the task truly
/// ends (not on resume preservation).
pub(in crate::ai) fn delete_subagent_memory(memory_path: &Path) -> io::Result<()> {
    let jsonl_result = blob::delete_history_artifacts(memory_path);
    let db_result = match memory_path.file_stem().and_then(|stem| stem.to_str()) {
        Some(stem) => {
            let db_path = memory_path.with_file_name(format!("{stem}.db"));
            blob::delete_history_artifacts(&db_path)
        }
        None => Ok(()),
    };
    crate::ai::tools::storage::memory_store::remove_knowledge_dedup_cache_entry(memory_path);
    // Drop the derived SQLite index as well: each retained index holds an open
    // connection to the database this function just deleted.
    crate::ai::tools::storage::memory_store::remove_memory_index_entry(memory_path);
    jsonl_result.and(db_result)
}

#[cfg(test)]
pub(in crate::ai) use sqlite::read_context_history_sqlite;
#[allow(unused_imports)]
pub(in crate::ai) use sqlite::read_recent_turn_window_sqlite;
pub(in crate::ai) use sqlite::{
    ENCRYPTED_REASONING_REPLAY_REJECTIONS_MAX_ENTRIES,
    read_encrypted_reasoning_replay_rejections_sqlite,
    write_encrypted_reasoning_replay_rejections_sqlite,
};
#[allow(unused_imports)]
pub(in crate::ai) use sqlite::{
    append_interrupted_stream_diagnostic_sqlite, append_skill_activation_event_sqlite,
    proxy_side_note_message_id,
    append_tool_execution_outcomes_sqlite, read_llm_prune_marks_sqlite,
    read_recent_messages_sqlite, read_session_origin_sqlite, read_skill_activation_events_sqlite,
    read_stale_patch_targets_sqlite, read_tool_execution_outcomes_cached,
    read_tool_execution_outcomes_sqlite, read_existing_tool_message_ids_sqlite,
    write_llm_prune_marks_sqlite, write_stale_patch_targets_sqlite,
};
pub(in crate::ai) use sqlite::{read_image_digest_sqlite, upsert_image_digest_sqlite};
pub(in crate::ai) use sqlite::{read_prompt_residency_sqlite, write_prompt_residency_sqlite};
#[allow(unused_imports)]
pub(in crate::ai) use suspended::{
    SuspendedSessionEntry, SuspendedSessionStore, current_terminal_key,
    format_suspended_timestamp_label, physical_terminal_key,
};
#[allow(unused_imports)]
pub(in crate::ai) use task_evidence::record_published_task_evidence;
#[cfg(test)]
pub(in crate::ai) use task_evidence::render_unintegrated_task_evidence;
pub(in crate::ai) use task_evidence::{
    DeliveredTaskEvidence, integrate_task_evidence, integrate_task_evidence_batch,
    read_available_task_evidence_status_payload, read_integrated_task_ids,
    read_pending_task_verification_counts, read_task_collection_report, read_task_evidence_report,
    read_task_evidence_status_payload, read_task_spawn_audit, read_unintegrated_task_evidence,
    record_delivered_task_evidence, record_delivered_task_evidence_with_report,
    record_published_task_evidence_with_report, record_task_collection,
    record_task_publication_warning, record_task_spawn_audit,
    record_uncollected_task_terminal_status, render_unintegrated_task_evidence_resilient,
    task_evidence_exists,
};
#[cfg(any(feature = "serve", test))]
pub(in crate::ai) use types::proxy_input_images;
#[allow(unused_imports)]
pub(in crate::ai) use types::{
    CODE_INSPECTION_MEMORY_PREFIX, COLON, CURRENT_USER_INPUT_CLOSE, CURRENT_USER_INPUT_OPEN,
    MAX_HISTORY_TURNS, Message, NEWLINE, ProxyDeliveryAttempt, ProxyInputImage, ProxyReplyMetadata,
    SkillActivationEvent, StoredMessage,
    ToolExecutionOutcome, attach_request_reminder, clear_runtime_message_metadata,
    escape_embedded_message_markers, escape_projected_source_markers, has_runtime_message_metadata,
    is_code_inspection_memory_text, is_proxy_transcript_message, is_query_memory_index_note,
    is_request_checkpoint_marker, is_retired_change_set_metadata,
    is_runtime_derived_assistant_message, is_runtime_synthetic_user_message, is_side_note_message,
    is_user_input_message, last_real_user_index, prepend_request_reminder, proxy_side_note_author,
    proxy_side_note_delivery_message, proxy_side_note_message, proxy_transcript_message,
    redact_inline_image_data, request_error_detail, request_error_message, request_reminder,
    rewrite_request_reminder, rewrite_scheduler_notice_reminder, runtime_derived_assistant_message,
    runtime_synthetic_user_message, user_input_turn_count, wrap_current_user_input,
};

pub(in crate::ai) const ROLE_SYSTEM: &str = types::ROLE_SYSTEM;
pub(in crate::ai) use compress::archive_messages_to_overflow;
pub(in crate::ai) const ROLE_INTERNAL_NOTE: &str = types::ROLE_INTERNAL_NOTE;

const CONTEXT_SNAPSHOT_WRITE_DEADLINE: Duration = Duration::from_secs(1);
const CONTEXT_SNAPSHOT_BUSY_TIMEOUT: Duration = Duration::from_millis(100);
const CONTEXT_SNAPSHOT_MAX_RETRIES: usize = 4;
const CONTEXT_SNAPSHOT_RETRY_BASE_DELAY: Duration = Duration::from_millis(25);

fn context_snapshot_busy_timeout(remaining: Duration) -> Option<Duration> {
    (!remaining.is_zero()).then(|| remaining.min(CONTEXT_SNAPSHOT_BUSY_TIMEOUT))
}

fn context_snapshot_retry_delay(retry_index: usize) -> Duration {
    CONTEXT_SNAPSHOT_RETRY_BASE_DELAY.saturating_mul(1_u32 << retry_index.min(31))
}

async fn write_context_snapshot_with_retry(
    mut write_snapshot: impl FnMut(Duration) -> io::Result<bool>,
) -> io::Result<bool> {
    let started = Instant::now();
    let mut retries = 0;
    let mut first_error = None::<String>;

    loop {
        let remaining = CONTEXT_SNAPSHOT_WRITE_DEADLINE.saturating_sub(started.elapsed());
        let Some(busy_timeout) = context_snapshot_busy_timeout(remaining) else {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "context snapshot write deadline exceeded; first_error={}",
                    first_error
                        .as_deref()
                        .unwrap_or("unknown SQLite busy error")
                ),
            ));
        };

        match write_snapshot(busy_timeout) {
            Ok(written) => return Ok(written),
            Err(error) if error.kind() != io::ErrorKind::WouldBlock => return Err(error),
            Err(error) => {
                let first_error = first_error.get_or_insert_with(|| error.to_string());
                if retries >= CONTEXT_SNAPSHOT_MAX_RETRIES {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        format!(
                            "context snapshot write retries exhausted; first_error={first_error}; retry_error={error}"
                        ),
                    ));
                }

                let remaining = CONTEXT_SNAPSHOT_WRITE_DEADLINE.saturating_sub(started.elapsed());
                let delay = context_snapshot_retry_delay(retries);
                if remaining <= delay {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        format!(
                            "context snapshot write deadline exceeded; first_error={first_error}; retry_error={error}"
                        ),
                    ));
                }
                tokio::time::sleep(delay).await;
                retries += 1;
            }
        }
    }
}

pub(in crate::ai) fn normalize_generated_session_title(title: &str) -> String {
    sessions::normalize_generated_session_title(title)
}

pub(in crate::ai) fn is_low_quality_session_title(title: &str) -> bool {
    sessions::is_low_quality_session_title(title)
}

pub(in crate::ai) fn strip_terminal_prompt_echo(text: &str) -> String {
    sessions::strip_terminal_prompt_echo(text)
}

/// Read the derived context snapshot, retrying transient SQLite I/O failures
/// (e.g. `SQLITE_IOERR_FSTAT` while a sibling sub-agent DB is first opening
/// WAL) on the async caller's timeline. The underlying `open_history_db` is
/// synchronous and never sleeps, so the non-blocking wait lives here via
/// `tokio::time::sleep` — mirroring `write_context_snapshot_with_retry`.
async fn read_context_history_sqlite_with_retry(
    path: &Path,
    projection_fingerprint: &str,
) -> io::Result<sqlite::ContextHistory> {
    let mut retries = 0;
    loop {
        match sqlite::read_context_history_sqlite(path, projection_fingerprint) {
            Ok(context) => return Ok(context),
            Err(error) if error.kind() != io::ErrorKind::WouldBlock => return Err(error),
            Err(error) => {
                if retries >= CONTEXT_SNAPSHOT_MAX_RETRIES {
                    return Err(error);
                }
                tokio::time::sleep(context_snapshot_retry_delay(retries)).await;
                retries += 1;
            }
        }
    }
}

const CONTEXT_HISTORY_CACHE_LIMIT: usize = 8;

static CONTEXT_HISTORY_CACHE: LazyLock<Mutex<Vec<ContextHistoryCacheEntry>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

#[derive(Clone, PartialEq, Eq)]
struct ContextHistoryCacheKey {
    history_file: PathBuf,
    history_count: usize,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<PathBuf>,
    file_len: Option<u64>,
    modified_unix_ms: Option<u128>,
    /// The write version of the history DB (`meta.history_revision`),
    /// advanced by canonical history and context-projection changes. In WAL mode the main
    /// file's len/mtime can stay unchanged for a long time, so relying on
    /// file metadata alone would let the cache wrongly hit deleted or
    /// rewritten history. This revision is a strong invalidation signal
    /// visible across connections, replacing the unreliable `PRAGMA
    /// data_version` (which is connection-local: a new connection's initial
    /// value does not track external writes). An unknown SQLite revision
    /// disables cache reads and writes; legacy blobs still use file metadata.
    history_revision: Option<i64>,
}

impl ContextHistoryCacheKey {
    fn is_cacheable(&self) -> bool {
        !is_sqlite_path(&self.history_file) || self.history_revision.is_some()
    }
}

struct ContextHistoryCacheEntry {
    key: ContextHistoryCacheKey,
    value: Arc<ContextCompressionOutcome>,
    snapshot_basis: Option<ContextSnapshotBasis>,
}

/// Immutable SQLite snapshot coordinates for the context projection returned
/// by [`build_context_history_with_snapshot_basis`]. A later snapshot write may
/// cover this watermark while canonical messages appended after it remain raw
/// tail on the next read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::ai) struct ContextSnapshotBasis {
    pub(in crate::ai) source_message_id: i64,
    pub(in crate::ai) canonical_generation: i64,
    pub(in crate::ai) snapshot_revision: i64,
    pub(in crate::ai) projection_fingerprint: String,
    compression_policy: Option<compress::PrefixCertificatePolicy>,
}

impl ContextSnapshotBasis {
    fn from_context(
        context: &sqlite::ContextHistory,
        projection_fingerprint: String,
        compression_policy: Option<compress::PrefixCertificatePolicy>,
    ) -> Self {
        Self {
            source_message_id: context.source_message_id,
            // Fence against the physical singleton even when its policy was
            // rejected and the request rebuilt from canonical messages.
            canonical_generation: context.snapshot_stamp.canonical_generation,
            snapshot_revision: context.snapshot_stamp.snapshot_revision,
            projection_fingerprint,
            compression_policy,
        }
    }
}

pub(in crate::ai) fn is_internal_note_role(role: &str) -> bool {
    types::is_internal_note_role(role)
}

pub(in crate::ai) fn is_system_like_role(role: &str) -> bool {
    types::is_system_like_role(role)
}

/// Canonical messages with the `source_model` recorded for their write batch,
/// for display paths that show model provenance. SQLite carries this side
/// metadata; legacy blob history has none.
pub(in crate::ai) fn build_message_arr_with_models(
    history_file: &Path,
) -> Result<Vec<(Message, Option<String>)>, Box<dyn std::error::Error>> {
    if is_sqlite_path(history_file) {
        sqlite::read_all_messages_with_models_sqlite(history_file)
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)
    } else {
        Ok(build_message_arr(usize::MAX, history_file)?
            .into_iter()
            .map(|message| (message, None))
            .collect())
    }
}

/// The `/history` manual-view entry point must show the full session, not
/// just the inline messages left in the main history store after compression.
/// Archives are expanded only for viewing; they never enter the model context
/// and never participate in rewind write-back.
///
/// Each message is returned alongside its persisted `source_model` provenance
/// so the view can label content by its recorded model. Messages expanded
/// from overflow archives carry `None`: the archives do not persist a
/// per-message model, so their provenance is unknown rather than inherited
/// from the stub (see `archive::expand_overflow_archives`).
pub(in crate::ai) fn build_message_arr_for_history_view(
    history_file: &Path,
) -> Result<Vec<(Message, Option<String>)>, Box<dyn std::error::Error>> {
    Ok(archive::expand_overflow_archives(
        build_message_arr_with_models(history_file)?,
    ))
}

pub(in crate::ai) fn build_context_history(
    history_count: usize,
    history_file: &Path,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<&Path>,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    build_context_history_with_outcome(
        history_count,
        history_file,
        history_max_chars,
        history_keep_last,
        history_summary_max_chars,
        overflow_dir,
        cwd,
    )
    .map(ContextCompressionOutcome::into_messages)
}

pub(in crate::ai) fn build_context_history_with_outcome(
    history_count: usize,
    history_file: &Path,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<&Path>,
) -> Result<ContextCompressionOutcome, Box<dyn std::error::Error>> {
    Ok(build_context_history_with_snapshot_basis(
        history_count,
        history_file,
        history_max_chars,
        history_keep_last,
        history_summary_max_chars,
        overflow_dir,
        cwd,
    )?
    .0)
}

/// A zero `history_count` uses the configured compression policy; when compression
/// is disabled, it keeps the full projection instead of selecting an empty tail.
pub(in crate::ai) fn build_context_history_with_snapshot_basis(
    history_count: usize,
    history_file: &Path,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<&Path>,
) -> Result<(ContextCompressionOutcome, Option<ContextSnapshotBasis>), Box<dyn std::error::Error>> {
    let projection_fingerprint = context_projection_fingerprint(
        history_count,
        history_max_chars,
        history_keep_last,
        history_summary_max_chars,
        overflow_dir.as_deref(),
        cwd,
    );
    let cache_key = context_history_cache_key(
        history_file,
        history_count,
        history_max_chars,
        history_keep_last,
        history_summary_max_chars,
        overflow_dir.as_deref(),
        cwd,
    );
    if let Some(cached) = try_get_cached_context_history_with_basis(&cache_key) {
        return Ok(cached);
    }

    // SQLite sessions store canonical history and a replaceable context
    // snapshot in layers. Requests read the snapshot plus the raw increments
    // after the watermark; manual history always reads the canonical table.
    let keep_last = if history_count == 0 {
        history_keep_last
    } else {
        history_count
    };
    let compression_policy = compress::PrefixCertificatePolicy::new(
        history_max_chars,
        keep_last,
        history_summary_max_chars,
        overflow_dir.as_deref(),
        cwd,
    );
    let (mut history, snapshot_basis, snapshot_meta) = if is_sqlite_path(history_file) {
        let context = sqlite::read_context_history_sqlite(history_file, &projection_fingerprint)?;
        let basis = ContextSnapshotBasis::from_context(
            &context,
            projection_fingerprint.clone(),
            compression_policy.clone(),
        );
        (context.messages, Some(basis), context.snapshot_meta)
    } else {
        (build_message_arr(usize::MAX, history_file)?, None, None)
    };
    // The canonical layer deliberately keeps raw tool results; the request
    // layer must re-apply the same physical cap so the SQLite tail after the
    // snapshot watermark cannot bypass the current-turn projection.
    let before_chars = messages_total_chars_pub(&history);
    compress::cap_raw_tool_results_for_context(&mut history, overflow_dir.as_deref(), cwd);
    let mut out = if history_max_chars == 0 {
        let messages = if history_count == 0 || history_count >= history.len() {
            history
        } else {
            history[history.len() - history_count..].to_vec()
        };
        ContextCompressionOutcome::new(
            messages,
            before_chars,
            history_max_chars,
            ContextCompressionStatus::Disabled,
        )
    } else if let Some(reused) = try_reuse_context_snapshot_prefix(
        &history,
        snapshot_meta.as_ref(),
        compression_policy.as_ref(),
    ) {
        reused
    } else {
        compress_messages_for_context_with_outcome(
            history,
            history_max_chars,
            keep_last,
            history_summary_max_chars,
            overflow_dir,
            cwd,
        )
    };
    out.before_chars = before_chars;
    // A failed archive must be retried after its directory becomes writable,
    // even when the canonical history and its cache key have not changed.
    if matches!(
        out.status,
        ContextCompressionStatus::Complete | ContextCompressionStatus::Disabled
    ) {
        store_cached_context_history(cache_key, out.clone(), snapshot_basis.clone());
    }
    Ok((out, snapshot_basis))
}

fn try_reuse_context_snapshot_prefix(
    messages: &[Message],
    snapshot_meta: Option<&sqlite::SnapshotReadMeta>,
    policy: Option<&compress::PrefixCertificatePolicy>,
) -> Option<ContextCompressionOutcome> {
    let meta = snapshot_meta.filter(|meta| meta.guidance_unchanged)?;
    let prefix = messages.get(..meta.message_count)?;
    let tail = messages.get(meta.message_count..)?;
    compress::try_reuse_certificate_json(meta.compression_state.as_deref()?, prefix, tail, policy?)
}

fn write_context_snapshot_from_basis(
    history_file: &Path,
    messages: &[Message],
    basis: &ContextSnapshotBasis,
    busy_timeout: Duration,
) -> io::Result<bool> {
    // The cache must certify these exact rows, not the earlier request outcome
    // or an unchanged subset. SQLite also clears the proof if guidance filtering
    // changes the inserted rows inside its write transaction.
    let compression_state = basis
        .compression_policy
        .as_ref()
        .and_then(|policy| compress::prefix_certificate_json_from_cache(messages, policy));
    sqlite::write_context_snapshot_sqlite_if_stamp(
        history_file,
        messages,
        basis.source_message_id,
        &basis.projection_fingerprint,
        sqlite::SnapshotStamp {
            canonical_generation: basis.canonical_generation,
            snapshot_revision: basis.snapshot_revision,
        },
        compression_state.as_deref(),
        busy_timeout,
    )
    .map(|stamp| stamp.is_some())
}

pub(in crate::ai) fn persist_context_snapshot_from_basis(
    history_file: &Path,
    messages: &[Message],
    basis: &ContextSnapshotBasis,
) -> Result<bool, Box<dyn std::error::Error>> {
    if !is_sqlite_path(history_file) {
        return Ok(false);
    }
    let written = write_context_snapshot_from_basis(
        history_file,
        messages,
        basis,
        CONTEXT_SNAPSHOT_WRITE_DEADLINE,
    )?;
    if written {
        invalidate_context_history_cache_for(history_file);
    }
    Ok(written)
}

/// A snapshot is only valid for the projection strategy that produced it.
/// When the strategy configuration changes, fall back to rebuilding from
/// canonical messages so lossy context produced by an old budget or old
/// compression algorithm is not reused.
fn context_projection_fingerprint(
    history_count: usize,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> String {
    // Snapshots persist the materialized projection, so any strategy change that
    // alters generated projections requires a version bump: mismatched fingerprints
    // force a rebuild from canonical messages instead of silently keeping stale
    // context. v2: group folding gained a minimum protected-tail byte floor, and
    // byte-identical dedup stubs embed a capped content excerpt. v3: folded tool
    // groups now carry archive-first guidance (lossy groups point at
    // `archive_file_path`; no-archive folds state the evidence lines are the only
    // record) and the archive header/scope labels describe request-projection
    // copies. v4: summaries are source-bound, assistant-derived increments; older
    // summaries are excluded from new summarizer input rather than summarized again.
    // v5: blocked compaction is not a completed snapshot; rebuild v4 snapshots
    // that may have retained raw dialogue after an unreported archive failure.
    // v6: source-bound memory increments are capped inline; older records are
    // archived verbatim behind a single back-reference instead of accumulating one
    // per compression round.
    // v7: summary increments carry prerequisite reuse guards; partial drafts
    // require source recovery before their judgments can be used as premises.
    // v8: the resident incremental-summary window shrank from ~16K to ~8K chars;
    // older records are archived behind the same single back-reference.
    // v9: folded tool evidence carries complete, content-bound prune provenance.
    // v10: eligible old tool evidence is reclaimed automatically; model prune
    // protocols and marks no longer control the request projection.
    // v11: overflow archive pointers use an English, versioned wire format while
    // readers remain compatible with legacy Chinese pointers.
    // v12: hard-budget compaction gained a minimal archive-pointer projection.
    // v13: user/image archive pointers use English v2 formats while readers
    // remain compatible with legacy Chinese pointers.
    // v14: snapshots omit stale and identical plain tool guidance; canonical
    // messages remain intact, so older snapshots can be rebuilt safely.
    // v15: compressed tool archives use typed session-asset references instead
    // of ambiguous cwd-relative bare file names.
    // v16: recall-anchor previews tag diff lines as `[+]`/`[-]`/`[ctx]` and label
    // prefix-less lines as `#<idx>`, so a preview cannot present unchanged context
    // as part of the change or an index as a line address.
    // v17: the archived internal-note recovery prompt now recommends a narrow
    // `scope=tool_outputs` search with a directory-level `file_pattern` instead
    // of a full `scope=all` scan; old projection snapshots keep serving the stale
    // broad guidance, so they must be invalidated and rebuilt.
    // v18: execute_command archive reuse requires the archived bytes to equal
    // the result text (a transformed/multi-input command no longer reuses one
    // input file as its full output), and persisted summary drafts reserve
    // budget for the newest correction/pending tasks before older history.
    // Snapshots built under v17 may carry a mislabeled archive pointer or a
    // draft that dropped the latest intent, so they must be rebuilt.
    // v19: automatic tool-result folding has a shared size floor; task stubs
    // retain task IDs, status, bounded conclusions, and evidence recovery locators.
    // v20: group folds preserve short results inline, archive assistant replay
    // and arguments, and require a net reduction including provenance. Window
    // selection accounts for capped evidence before reducing recent groups.
    // v21: persisted budget compaction reuses the LLM summary fallback when
    // mechanical compression still cannot reclaim old replay-heavy tool pairs.
    // v22: side-notes receive the same compression protection as user input and
    // remain verbatim across summaries and mechanical trimming, preserving
    // their author identity and existing turn boundaries.
    // v23: incremental model summaries consume bounded chronological segments,
    // retain original source ranges, and abort when any segment fails.
    // v24: archived tool arguments expose recovery metadata without payload previews.
    // v25: persisted snapshots keep image content in canonical reference form
    // instead of materialized inline images, so cross-turn digest fingerprints
    // still match on snapshot-covered loads. Snapshots built under v24 (or
    // earlier) may carry baked base64 image data and must be rebuilt.
    // Rebuild snapshots whose summaries consumed flattened file or reply bodies.
    // v30: disabled compression with a zero history count keeps the full
    // projection; rebuild older snapshots that may have dropped every message.
    // v31: preserve encrypted continuation markers on plain assistant answers.
    // v32: archived successful writes become evidence notes instead of callable
    // argument pointers; rebuild projections that could teach models to copy stubs.
    // v34: retired change-set metadata is filtered from request projections;
    // verification now refers to the existing mutation log on demand.
    // v35: full task evidence recovery explicitly selects the raw view; rebuild
    // older snapshots from canonical evidence after the default became summary.
    // v36: compression markers distinguish excerpts, summaries and pointers;
    // historical recovery is read-only and retains original source locators.
    // v37: archive pointers are not authored user quotations; inherited quotes
    // require the checked inline origin and cannot cross a newer archived input.
    // v38: historical read_file evidence is recovered from saved snapshots,
    // while original source reads are reserved for current content.
    // v39: recent verbatim dialogue has an independent budget, so rebuild
    // projections that may have traded user corrections for tool traffic.
    // v40: restore derived-assistant provenance from canonical history when
    // older projections discarded it as hidden model reasoning.
    // v41: image payload locators are typed references; rebuild old text
    // pointers rather than trying to distinguish them from user-authored text.
    // v42: incremental summary entries carry source coverage and read-back locators.
    // v43: retained cross-session evidence uses bounded source locators.
    // v44: cross-session source locators require a verified tool-call binding.
    // v45: reclaimed session snapshots retain source locators and summaries
    // count those locators when reporting budget omissions.
    // v46: source-tagged answer reasoning is billed at request replay.
    // v47: recent-answer protection excludes deferred reasoning replay.
    // v48: unmatched assistant tool calls no longer turn visible answers into tool state.
    // v49: any Chat Completions model declaring exact replay keeps source-tagged
    // answer reasoning (DashScope/Volcano/GLM included), not just DeepSeek dialect routes.
    // v50: plaintext reasoning requires a recorded upstream model and endpoint.
    // v51: restore legacy official DeepSeek tool reasoning after SQLite upgrades.
    // v52: discard inferred DeepSeek routes and rebuild eligible tool reasoning.
    // v53: keep recorded routes independent of registry policy and defer tool reasoning billing.
    // v54: history-budget compression and preservation exclude persisted reasoning replay.
    // v55: folded projections use clearer no-archive recovery wording and source-bound summary metadata.
    // v56: keep proxy transcripts out of the native context projection.
    // v57: exclude proxy inputs with captured upload bindings.
    const PROJECTION_VERSION: u8 = 57;
    projection_policy_cache_key(
        PROJECTION_VERSION,
        history_count,
        history_max_chars,
        history_keep_last,
        history_summary_max_chars,
        overflow_dir,
        cwd,
    )
}

/// Cache key of a persisted projection snapshot. The version number is part of
/// the key: any strategy change that alters generated projections (see the `vN`
/// notes in `context_projection_fingerprint`) must bump `PROJECTION_VERSION` so
/// older snapshots fail the fingerprint lookup instead of being reused.
fn projection_policy_cache_key(
    version: u8,
    history_count: usize,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> String {
    let keep_last = if history_count == 0 {
        history_keep_last
    } else {
        history_count
    };
    let overflow_dir = projection_policy_path_key(overflow_dir);
    let cwd = projection_policy_path_key(cwd);
    format!(
        "v{version}|count={history_count}|max={history_max_chars}|keep={keep_last}|summary={history_summary_max_chars}|assets={overflow_dir}|cwd={cwd}"
    )
}

/// Encode optional paths without lossy UTF-8 conversion or delimiter ambiguity.
fn projection_policy_path_key(path: Option<&Path>) -> String {
    let Some(path) = path else {
        return "none".to_string();
    };
    let bytes = path.as_os_str().as_encoded_bytes();
    let mut encoded = format!("some:{}:", bytes.len());
    use std::fmt::Write as _;
    for byte in bytes {
        write!(encoded, "{byte:02x}").expect("writing to a String cannot fail");
    }
    encoded
}

/// Historical key format used by version-pin and old-snapshot rebuild tests.
#[cfg(test)]
fn projection_cache_key(
    version: u8,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<&Path>,
) -> String {
    let overflow_dir = overflow_dir
        .map(|path| path.to_string_lossy())
        .unwrap_or_default();
    format!(
        "v{version}|max={history_max_chars}|keep={history_keep_last}|summary={history_summary_max_chars}|assets={overflow_dir}"
    )
}

fn context_history_cache_key(
    history_file: &Path,
    history_count: usize,
    history_max_chars: usize,
    history_keep_last: usize,
    history_summary_max_chars: usize,
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> ContextHistoryCacheKey {
    let metadata = std::fs::metadata(history_file).ok();
    let file_len = metadata.as_ref().map(|m| m.len());
    let modified_unix_ms = metadata
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(system_time_millis);
    let history_revision = if is_sqlite_path(history_file) {
        sqlite::read_history_revision(history_file)
    } else {
        None
    };
    ContextHistoryCacheKey {
        history_file: history_file.to_path_buf(),
        history_count,
        history_max_chars,
        history_keep_last,
        history_summary_max_chars,
        overflow_dir: overflow_dir.map(Path::to_path_buf),
        cwd: cwd.map(Path::to_path_buf),
        file_len,
        modified_unix_ms,
        history_revision,
    }
}

fn system_time_millis(value: SystemTime) -> Option<u128> {
    value
        .duration_since(SystemTime::UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_millis())
}

fn try_get_cached_context_history(
    key: &ContextHistoryCacheKey,
) -> Option<ContextCompressionOutcome> {
    try_get_cached_context_history_with_basis(key).map(|(outcome, _)| outcome)
}

fn try_get_cached_context_history_with_basis(
    key: &ContextHistoryCacheKey,
) -> Option<(ContextCompressionOutcome, Option<ContextSnapshotBasis>)> {
    if !key.is_cacheable() {
        return None;
    }
    let cache = CONTEXT_HISTORY_CACHE.lock().ok()?;
    cache
        .iter()
        .find(|entry| &entry.key == key)
        .map(|entry| ((*entry.value).clone(), entry.snapshot_basis.clone()))
}

fn store_cached_context_history(
    key: ContextHistoryCacheKey,
    value: ContextCompressionOutcome,
    snapshot_basis: Option<ContextSnapshotBasis>,
) {
    if !key.is_cacheable() {
        return;
    }
    let Ok(mut cache) = CONTEXT_HISTORY_CACHE.lock() else {
        return;
    };
    cache.retain(|entry| entry.key != key);
    cache.insert(
        0,
        ContextHistoryCacheEntry {
            key,
            value: Arc::new(value),
            snapshot_basis,
        },
    );
    if cache.len() > CONTEXT_HISTORY_CACHE_LIMIT {
        cache.truncate(CONTEXT_HISTORY_CACHE_LIMIT);
    }
}

/// Remove all context cache entries for the given history_file.
/// Called on session switch / clear-history / delete so the next turn cannot
/// hit old history that has been deleted or replaced.
pub(in crate::ai) fn invalidate_context_history_cache_for(history_file: &std::path::Path) {
    let Ok(mut cache) = CONTEXT_HISTORY_CACHE.lock() else {
        return;
    };
    cache.retain(|entry| entry.key.history_file != history_file);
}

#[allow(dead_code)]
pub(in crate::ai) fn clear_context_history_cache() {
    if let Ok(mut cache) = CONTEXT_HISTORY_CACHE.lock() {
        cache.clear();
    }
}

/// Atomically reserve the session's next global turn index.
///
/// The session store is uniformly SQLite today; reject the legacy text path
/// so it cannot silently fall back to an in-process counter that would
/// renumber turns across restarts or multiple processes.
pub(in crate::ai) fn reserve_turn_index(history_file: &Path) -> io::Result<usize> {
    if !is_sqlite_path(history_file) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "persistent turn sequence requires a SQLite session",
        ));
    }
    sqlite::reserve_turn_index_sqlite(history_file)
}

/// Result of a manual projection-only compaction. An unchanged result means no
/// smaller safely archived projection was available, not that history was erased.
#[derive(Debug)]
pub(crate) struct ManualCompactionOutcome {
    pub before_chars: usize,
    pub after_chars: usize,
    pub summary_inserted: bool,
    pub persisted: bool,
}

/// Explicit compaction ignores automatic size/turn-count triggers and a current
/// snapshot, but retains the existing summarizer's archive and protected-content
/// safeguards. It never changes the selected model or writes canonical history.
pub(crate) async fn compact_session_history_manually_with_app(
    app: &App,
    cwd: Option<&Path>,
) -> Result<ManualCompactionOutcome, Box<dyn std::error::Error>> {
    compact_session_history_manually_with(app, cwd, |messages| async move {
        // Manual compaction summarizes older dialogue, without forcing the hard
        // budget backstop to shrink protected content just to meet a made-up cap.
        let target = messages_total_chars_pub(&messages);
        let (messages, _, _, _, summary_inserted) = compress::mid_turn_llm_summarize(
            app,
            messages,
            1,
            app.config.history_summary_max_chars,
            target,
            cwd,
        )
        .await;
        (messages, summary_inserted)
    })
    .await
}

async fn compact_session_history_manually_with<F, Fut>(
    app: &App,
    cwd: Option<&Path>,
    compressor: F,
) -> Result<ManualCompactionOutcome, Box<dyn std::error::Error>>
where
    F: FnOnce(Vec<Message>) -> Fut,
    Fut: std::future::Future<Output = (Vec<Message>, bool)>,
{
    let history_file = &app.session_history_file;
    // Legacy blobs have no separate projection table. Refuse rather than use
    // their destructive write-back path for an explicitly projection-only command.
    if !is_sqlite_path(history_file) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "manual compaction requires a SQLite session; canonical history was not changed",
        )
        .into());
    }
    let overflow_dir =
        SessionStore::new(app.config.history_file.as_path()).session_assets_dir(&app.session_id);
    let fingerprint = context_projection_fingerprint(
        0,
        app.config.history_max_chars,
        app.config.history_keep_last,
        app.config.history_summary_max_chars,
        Some(&overflow_dir),
        cwd,
    );
    let context = read_context_history_sqlite_with_retry(history_file, &fingerprint).await?;
    let before_chars = messages_total_chars_pub(&context.messages);
    let unchanged = ManualCompactionOutcome {
        before_chars,
        after_chars: before_chars,
        summary_inserted: false,
        persisted: false,
    };
    if context.messages.is_empty() {
        return Ok(unchanged);
    }
    let _hooks = crate::ai::driver::hooks::CompressionHookGuard::new();
    let (messages, summary_inserted) = compressor(context.messages).await;
    let after_chars = messages_total_chars_pub(&messages);
    if after_chars >= before_chars {
        return Ok(unchanged);
    }
    let written = write_context_snapshot_with_retry(|busy_timeout| {
        sqlite::write_context_snapshot_sqlite_if_revision(
            history_file,
            &messages,
            context.source_message_id,
            context.canonical_generation,
            &fingerprint,
            context.snapshot_revision,
            busy_timeout,
        )
    })
    .await?;
    if !written {
        return Err(io::Error::new(
            io::ErrorKind::WouldBlock,
            "session changed during compaction; stale projection was not saved, retry /compact",
        )
        .into());
    }
    invalidate_context_history_cache_for(history_file);
    Ok(ManualCompactionOutcome {
        before_chars,
        after_chars,
        summary_inserted,
        persisted: true,
    })
}

pub(in crate::ai) async fn compact_session_history_with_app(
    app: &App,
    cwd: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    compact_session_history_with_app_inner(app, cwd).await
}

/// Run the same deterministic persisted-projection maintenance at a task
/// boundary. Model-backed compression is reserved for the measured
/// pre-request hard-context gate.
pub(in crate::ai) async fn compact_session_history_at_boundary_with_app(
    app: &App,
    cwd: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    compact_session_history_with_app_inner(app, cwd).await
}

async fn compact_session_history_with_app_inner(
    app: &App,
    cwd: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let history_file = &app.session_history_file;
    let store = SessionStore::new(app.config.history_file.as_path());
    let overflow_dir = store.session_assets_dir(&app.session_id);
    let projection_fingerprint = context_projection_fingerprint(
        0,
        app.config.history_max_chars,
        app.config.history_keep_last,
        app.config.history_summary_max_chars,
        Some(&overflow_dir),
        cwd,
    );
    let compression_policy = compress::PrefixCertificatePolicy::new(
        app.config.history_max_chars,
        app.config.history_keep_last,
        app.config.history_summary_max_chars,
        Some(&overflow_dir),
        cwd,
    );
    let (messages, sqlite_source) = if is_sqlite_path(history_file) {
        // The exact path below decodes, sanitizes, and filters every projected
        // message. A conservative SQL-only upper bound can prove that both
        // mechanical compaction triggers are inactive without changing either
        // canonical history or the derived projection.
        if sqlite::context_projection_within_compaction_limits_sqlite(
            history_file.as_path(),
            &projection_fingerprint,
            app.config.history_max_chars,
            usize::MAX,
            compress::compressed_tool_evidence_inline_chars_limit(),
        )
        .unwrap_or(false)
        {
            return Ok(());
        }
        let context =
            read_context_history_sqlite_with_retry(history_file.as_path(), &projection_fingerprint)
                .await?;
        if context.snapshot_is_current {
            return Ok(());
        }
        let source = Some(ContextSnapshotBasis::from_context(
            &context,
            projection_fingerprint.clone(),
            compression_policy,
        ));
        (context.messages, source)
    } else {
        let history = match std::fs::read_to_string(history_file) {
            Ok(history) => history,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err.into()),
        };
        (blob::parse_history_blob(&history), None)
    };
    if messages.is_empty() {
        return Ok(());
    }

    let original_chars = messages_total_chars_pub(&messages);
    let exceeds_context_budget = app.config.history_max_chars > 0
        && messages_history_budget_chars_pub(&messages) > app.config.history_max_chars;
    let exceeds_tool_evidence_budget =
        compress::compressed_tool_evidence_exceeds_inline_budget(&messages);
    if !exceeds_context_budget && !exceeds_tool_evidence_budget {
        return Ok(());
    }
    let _hooks = crate::ai::driver::hooks::CompressionHookGuard::new();
    // Use exactly the same mechanical compression strategy as the next
    // `build_context_history` call and write the result back into the context
    // snapshot for SQLite, leaving canonical messages intact. The legacy text
    // backend replaces its file because it has no separate projection store.
    let outcome = compress::compress_messages_for_context_with_outcome(
        messages.clone(),
        app.config.history_max_chars,
        app.config.history_keep_last,
        app.config.history_summary_max_chars,
        Some(overflow_dir),
        cwd,
    );
    // Keep the previous snapshot when recovery evidence could not be archived:
    // the removed span has no archive to point at, so the next
    // boundary must read canonical history again and retry. An unmet budget is
    // not a failure (`Complete` never promises that protected messages fit
    // inside `history_max_chars`, and `Disabled` keeps every message as is),
    // and discarding such a projection would rebuild it from the whole
    // unwritten span on every turn boundary.
    if matches!(
        outcome.status,
        ContextCompressionStatus::MissingArchiveSink
            | ContextCompressionStatus::ArchiveCommitFailed
    ) {
        outcome.report();
        return Ok(());
    }
    outcome.report();
    let compacted = outcome.messages;

    if let Some(basis) = sqlite_source {
        let written = write_context_snapshot_with_retry(|busy_timeout| {
            write_context_snapshot_from_basis(
                history_file.as_path(),
                &compacted,
                &basis,
                busy_timeout,
            )
        })
        .await?;
        if !written {
            return Ok(());
        }
        invalidate_context_history_cache_for(history_file);
    } else if compacted != messages {
        blob::atomic_write_history(
            history_file,
            blob::serialize_history_messages_for_storage(&compacted).as_bytes(),
        )?;
    } else {
        return Ok(());
    }
    let reason = if exceeds_context_budget {
        "context-budget"
    } else {
        "tool-evidence-budget"
    };
    // Background compaction can finish while the interactive multiline textarea
    // already owns the terminal in raw mode. This eprintln goes to the same TTY:
    // it overwrites the help/status line, and with ONLCR disabled in raw mode the
    // trailing newline shifts the parked hardware cursor by one row, permanently
    // misaligning the caret from the edited line. Background callers run inside a
    // terminal-output-suppressed scope; only the foreground caller (textarea not
    // open) may print this diagnostic.
    if crate::ai::driver::runtime_ctx::terminal_output_enabled() {
        eprintln!(
            "[history] persisted {reason} compaction: {original_chars} -> {} chars",
            messages_total_chars_pub(&compacted)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_encrypted_reasoning_rebuilds_old_projection_and_preserves_canonical_tail() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model = crate::ai::model_names::all()
            .iter()
            .find(|entry| entry.reasoning_encrypted_replay)
            .expect("registry must contain an encrypted replay model")
            .key
            .clone();
        let dir =
            std::env::temp_dir().join(format!("plain-replay-context-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let plain_answer = |id: &str, empty_calls: bool| Message {
            role: "assistant".to_string(),
            content: serde_json::json!("same final answer"),
            tool_calls: empty_calls.then(Vec::new),
            tool_call_id: None,
            reasoning_content: Some(compress::encode_encrypted_reasoning_replay_state(
                &model,
                None,
                &[
                    serde_json::json!({"type":"reasoning", "id":id, "encrypted_content":"x".repeat(4_000)}),
                ],
            )),
        };
        let user = |text: &str| Message {
            role: "user".to_string(),
            content: serde_json::json!(text),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        let original = vec![
            user("first question"),
            plain_answer("rs_context_first", false),
        ];
        append_history_messages_for_model(&history_file, &original, &model).unwrap();
        let old_fingerprint = projection_cache_key(30, 100_000, 8, 2_000, None);
        let context = sqlite::read_context_history_sqlite(&history_file, &old_fingerprint).unwrap();
        let mut old_projection = original.clone();
        old_projection[1].reasoning_content = None;
        assert!(
            sqlite::write_context_snapshot_sqlite(
                &history_file,
                &old_projection,
                context.source_message_id,
                context.canonical_generation,
                &old_fingerprint
            )
            .unwrap()
        );
        let rebuilt = build_context_history_with_outcome(
            usize::MAX,
            &history_file,
            100_000,
            8,
            2_000,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            rebuilt.messages, original,
            "the new fingerprint must rebuild a v30 projection that dropped the marker"
        );
        let fingerprint = context_projection_fingerprint(0, 100_000, 8, 2_000, None, None);
        let current = sqlite::read_context_history_sqlite(&history_file, &fingerprint).unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite(
                &history_file,
                &rebuilt.messages,
                current.source_message_id,
                current.canonical_generation,
                &fingerprint
            )
            .unwrap()
        );

        let tail = vec![
            user("second question"),
            plain_answer("rs_context_tail", true),
        ];
        append_history_messages_for_model(&history_file, &tail, &model).unwrap();
        let expected = [original, tail].concat();
        let reloaded = sqlite::read_context_history_sqlite(&history_file, &fingerprint).unwrap();
        assert_eq!(
            reloaded.messages, expected,
            "canonical tail sanitization must preserve empty-call markers"
        );
        assert_eq!(
            build_message_arr(usize::MAX, &history_file).unwrap(),
            expected,
            "projection rebuild must leave canonical marker bytes unchanged"
        );
        invalidate_context_history_cache_for(&history_file);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn context_history_disabled_compression_keeps_all_messages_for_zero_count() {
        let _guard = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let dir =
            std::env::temp_dir().join(format!("context-disabled-zero-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let messages: Vec<Message> = [
            ("user", "first question"),
            ("assistant", "first answer"),
            ("user", "second question"),
            ("assistant", "second answer"),
        ]
        .into_iter()
        .map(|(role, content)| Message {
            role: role.into(),
            content: serde_json::json!(content),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        })
        .collect();

        for extension in ["txt", "sqlite"] {
            let history_file = dir.join(format!("history.{extension}"));
            append_history_messages(&history_file, &messages).unwrap();
            if extension == "sqlite" {
                // Reproduce the persisted empty projection produced by v29.
                let old_fingerprint = projection_cache_key(29, 0, 1, 2_000, None);
                let context =
                    sqlite::read_context_history_sqlite(&history_file, &old_fingerprint).unwrap();
                assert!(
                    sqlite::write_context_snapshot_sqlite(
                        &history_file,
                        &[],
                        context.source_message_id,
                        context.canonical_generation,
                        &old_fingerprint,
                    )
                    .unwrap()
                );
                assert!(
                    sqlite::read_context_history_sqlite(&history_file, &old_fingerprint)
                        .unwrap()
                        .messages
                        .is_empty()
                );
            }

            for (history_count, expected) in [
                (0, messages.as_slice()),
                (1, &messages[3..]),
                (2, &messages[2..]),
                (messages.len(), messages.as_slice()),
                (messages.len() + 1, messages.as_slice()),
                (usize::MAX, messages.as_slice()),
            ] {
                let outcome = build_context_history_with_outcome(
                    history_count,
                    &history_file,
                    0,
                    1,
                    2_000,
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(outcome.status, ContextCompressionStatus::Disabled);
                assert_eq!(outcome.messages, expected);
            }

            let cached =
                build_context_history_with_outcome(0, &history_file, 0, 1, 2_000, None, None)
                    .unwrap();
            assert_eq!(cached.status, ContextCompressionStatus::Disabled);
            assert_eq!(cached.messages, messages);
            assert_eq!(
                build_message_arr(usize::MAX, &history_file).unwrap(),
                messages,
                "disabled compression must not mutate canonical history"
            );
            invalidate_context_history_cache_for(&history_file);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn context_history_cache_skips_unknown_sqlite_revision() {
        let _guard = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let history_file = std::env::temp_dir()
            .join(format!("context-unknown-revision-{}", uuid::Uuid::new_v4()))
            .join("history.sqlite");
        // The missing parent makes the revision unavailable without injecting
        // a SQL error. No unknown revision may enter either cache.
        let key = context_history_cache_key(&history_file, 1, 0, 1, 0, None, None);
        assert_eq!(key.history_revision, None);
        assert!(!sqlite::history_revision_cache_contains(&history_file));
        let outcome =
            ContextCompressionOutcome::new(Vec::new(), 0, 0, ContextCompressionStatus::Disabled);

        // Seed an entry from the previous behavior to prove lookup rejects it
        // even when all key fields match, including the unknown revision.
        CONTEXT_HISTORY_CACHE
            .lock()
            .unwrap()
            .push(ContextHistoryCacheEntry {
                key: key.clone(),
                value: Arc::new(outcome.clone()),
                snapshot_basis: None,
            });
        assert!(try_get_cached_context_history_with_basis(&key).is_none());
        assert!(try_get_cached_context_history(&key).is_none());
        invalidate_context_history_cache_for(&history_file);

        store_cached_context_history(key, outcome, None);
        assert!(
            CONTEXT_HISTORY_CACHE
                .lock()
                .unwrap()
                .iter()
                .all(|entry| entry.key.history_file != history_file)
        );
    }

    #[test]
    fn context_history_cache_allows_missing_revision_for_blob_history() {
        let _guard = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let history_file = std::env::temp_dir().join(format!(
            "context-blob-revision-{}.blob",
            uuid::Uuid::new_v4()
        ));
        let key = context_history_cache_key(&history_file, 1, 0, 1, 0, None, None);
        assert_eq!(key.history_revision, None);
        let outcome =
            ContextCompressionOutcome::new(Vec::new(), 0, 0, ContextCompressionStatus::Disabled);
        store_cached_context_history(key.clone(), outcome.clone(), None);
        let cached = try_get_cached_context_history(&key).expect("blob history remains cacheable");
        assert_eq!(cached.status, outcome.status);
        assert_eq!(cached.messages, outcome.messages);
        invalidate_context_history_cache_for(&history_file);
    }

    #[test]
    fn llm_context_snapshot_replays_canonical_tail_without_rewriting_history() {
        let dir =
            std::env::temp_dir().join(format!("llm-context-snapshot-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let original = vec![
            Message {
                role: "user".into(),
                content: serde_json::json!("old question"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: serde_json::json!("old answer"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        append_history_messages(&history_file, &original).unwrap();
        let (_, basis) = build_context_history_with_snapshot_basis(
            usize::MAX,
            &history_file,
            100_000,
            8,
            20_000,
            None,
            None,
        )
        .unwrap();
        let basis = basis.expect("SQLite history returns snapshot coordinates");
        let summary = Message {
            role: ROLE_INTERNAL_NOTE.into(),
            content: serde_json::json!("[Incremental history summary]\nold exchange summarized"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        assert!(
            persist_context_snapshot_from_basis(
                &history_file,
                std::slice::from_ref(&summary),
                &basis,
            )
            .unwrap()
        );
        assert!(
            !persist_context_snapshot_from_basis(&history_file, &original, &basis).unwrap(),
            "a stale writer must not replace the accepted LLM snapshot"
        );

        let tail = Message {
            role: "user".into(),
            content: serde_json::json!("next turn"),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_messages(&history_file, std::slice::from_ref(&tail)).unwrap();
        let replay = build_context_history_with_outcome(
            usize::MAX,
            &history_file,
            100_000,
            8,
            20_000,
            None,
            None,
        )
        .unwrap();
        assert_eq!(replay.messages, vec![summary, tail.clone()]);
        let mut expected_canonical = original;
        expected_canonical.push(tail);
        assert_eq!(
            build_message_arr(usize::MAX, &history_file).unwrap(),
            expected_canonical,
            "context snapshots must not mutate canonical history"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn context_snapshot_retry_backoff_and_busy_timeout_are_bounded() {
        assert_eq!(context_snapshot_retry_delay(0), Duration::from_millis(25));
        assert_eq!(context_snapshot_retry_delay(3), Duration::from_millis(200));
        assert_eq!(context_snapshot_busy_timeout(Duration::ZERO), None);
        assert_eq!(
            context_snapshot_busy_timeout(Duration::from_millis(40)),
            Some(Duration::from_millis(40))
        );
        assert_eq!(
            context_snapshot_busy_timeout(Duration::from_secs(5)),
            Some(CONTEXT_SNAPSHOT_BUSY_TIMEOUT)
        );
        assert!(
            (0..CONTEXT_SNAPSHOT_MAX_RETRIES)
                .map(context_snapshot_retry_delay)
                .sum::<Duration>()
                < CONTEXT_SNAPSHOT_WRITE_DEADLINE
        );
    }

    #[test]
    fn projection_cache_key_is_versioned_and_never_reuses_older_snapshots() {
        let params = (
            8_000usize,
            2usize,
            4_000usize,
            Some(Path::new("/sessions/example/archives")),
        );
        let v17_key = projection_cache_key(17, params.0, params.1, params.2, params.3);
        let v18_key = projection_cache_key(18, params.0, params.1, params.2, params.3);
        let v19_key = projection_cache_key(19, params.0, params.1, params.2, params.3);
        let v20_key = projection_cache_key(20, params.0, params.1, params.2, params.3);
        let v21_key = projection_cache_key(21, params.0, params.1, params.2, params.3);
        let v22_key = projection_cache_key(22, params.0, params.1, params.2, params.3);
        let v23_key = projection_cache_key(23, params.0, params.1, params.2, params.3);
        let v24_key = projection_cache_key(24, params.0, params.1, params.2, params.3);
        let v29_key = projection_cache_key(29, params.0, params.1, params.2, params.3);
        let v31_key = projection_cache_key(31, params.0, params.1, params.2, params.3);
        let v32_key = projection_cache_key(32, params.0, params.1, params.2, params.3);
        let v34_key = projection_cache_key(34, params.0, params.1, params.2, params.3);
        assert_ne!(
            v17_key, v18_key,
            "identical projection parameters must not collide across projection versions"
        );
        assert!(v17_key.starts_with("v17|"));
        assert!(v18_key.starts_with("v18|"));
        assert!(v19_key.starts_with("v19|"));
        let v42_key = projection_cache_key(42, params.0, params.1, params.2, params.3);
        let v43_key = projection_cache_key(43, params.0, params.1, params.2, params.3);
        let v44_key = projection_cache_key(44, params.0, params.1, params.2, params.3);
        let v45_key = projection_cache_key(45, params.0, params.1, params.2, params.3);
        let v46_key = projection_cache_key(46, params.0, params.1, params.2, params.3);
        let v47_key = projection_cache_key(47, params.0, params.1, params.2, params.3);
        // Pin the live version so projection strategy changes invalidate older snapshots.
        let live = context_projection_fingerprint(0, params.0, params.1, params.2, params.3, None);
        assert_eq!(
            live,
            projection_policy_cache_key(55, 0, params.0, params.1, params.2, params.3, None)
        );
        assert_ne!(
            live,
            projection_cache_key(54, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(53, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(52, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(51, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(50, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(49, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(48, params.0, params.1, params.2, params.3)
        );
        assert_ne!(live, v47_key);
        assert_ne!(live, v46_key);
        assert_ne!(live, v45_key);
        assert_ne!(live, v42_key);
        assert_ne!(live, v43_key);
        assert_ne!(live, v44_key);
        assert_ne!(live, v17_key);
        assert_ne!(live, v18_key);
        assert_ne!(live, v19_key);
        assert_ne!(live, v20_key);
        assert_ne!(live, v21_key);
        assert_ne!(live, v22_key);
        assert_ne!(live, v23_key);
        assert_ne!(live, v24_key);
        assert_ne!(live, v29_key);
        assert_ne!(live, v31_key);
        assert_ne!(live, v32_key);
        assert_ne!(live, v34_key);
        assert_ne!(
            live,
            projection_cache_key(35, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(33, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(36, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(37, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(38, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(39, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(40, params.0, params.1, params.2, params.3)
        );
        assert_ne!(
            live,
            projection_cache_key(41, params.0, params.1, params.2, params.3)
        );
    }

    #[test]
    fn projection_fingerprint_binds_history_count_effective_keep_last_and_cwd() {
        let assets = Path::new("/sessions/example/archives");
        let cwd = Path::new("/work/one");
        let base = context_projection_fingerprint(0, 8_000, 3, 4_000, Some(assets), Some(cwd));
        let explicit_count =
            context_projection_fingerprint(3, 8_000, 2, 4_000, Some(assets), Some(cwd));
        assert_ne!(
            base, explicit_count,
            "the raw count matters even when both policies have effective keep_last = 3"
        );
        assert_ne!(
            base,
            context_projection_fingerprint(0, 8_000, 4, 4_000, Some(assets), Some(cwd)),
            "effective keep_last must be part of snapshot freshness"
        );
        assert_ne!(
            base,
            context_projection_fingerprint(
                0,
                8_000,
                3,
                4_000,
                Some(assets),
                Some(Path::new("/work/two")),
            ),
            "cwd-dependent projection steps must not reuse another directory's snapshot"
        );
        assert_eq!(
            explicit_count,
            context_projection_fingerprint(3, 8_000, 99, 4_000, Some(assets), Some(cwd)),
            "an explicit count overrides the configured keep_last value"
        );
    }

    #[test]
    fn projection_policy_cache_key_separates_path_delimiters_and_empty_options() {
        let key = |assets: Option<&Path>, cwd: Option<&Path>| {
            projection_policy_cache_key(54, 0, 8_000, 3, 4_000, assets, cwd)
        };
        assert_ne!(
            key(Some(Path::new("/a")), Some(Path::new("/b|cwd=/c"))),
            key(Some(Path::new("/a|cwd=/b")), Some(Path::new("/c"))),
            "path delimiters must not change the meaning of the surrounding fields"
        );
        assert_ne!(
            key(None, Some(Path::new("/work"))),
            key(Some(Path::new("")), Some(Path::new("/work"))),
            "an absent assets path must differ from an empty assets path"
        );
        assert_ne!(
            key(Some(Path::new("/assets")), None),
            key(Some(Path::new("/assets")), Some(Path::new(""))),
            "an absent cwd must differ from an empty cwd"
        );
    }

    #[cfg(unix)]
    #[test]
    fn projection_policy_cache_key_preserves_non_utf8_path_bytes() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let first = PathBuf::from(OsStr::from_bytes(b"/tmp/projection-\xff"));
        let second = PathBuf::from(OsStr::from_bytes(b"/tmp/projection-\xfe"));
        assert_eq!(first.to_string_lossy(), second.to_string_lossy());
        let key = |assets: Option<&Path>, cwd: Option<&Path>| {
            projection_policy_cache_key(54, 0, 8_000, 3, 4_000, assets, cwd)
        };
        assert_ne!(
            key(Some(&first), None),
            key(Some(&second), None),
            "distinct assets bytes must not collapse through lossy UTF-8 conversion"
        );
        assert_ne!(
            key(None, Some(&first)),
            key(None, Some(&second)),
            "distinct cwd bytes must not collapse through lossy UTF-8 conversion"
        );
    }

    #[test]
    fn persisted_v45_projection_rebuilds_deepseek_answer_reasoning() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model = &crate::ai::model_names::all()
            .iter()
            .find(|entry| crate::ai::models::supports_answer_reasoning_replay(&entry.key))
            .expect("registry must contain an answer replay model")
            .key;
        let dir = std::env::temp_dir().join(format!("v45-context-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let (max_chars, keep_last, summary_chars) = (1_000, 8, 0);
        let messages = [
            Message::text("user", "Question"),
            Message::text("assistant", "Visible answer"),
        ];
        let mut canonical = messages.clone();
        let reasoning = "Exact answer reasoning.\n".repeat(1_000);
        canonical[1].reasoning_content = Some(reasoning.clone());
        append_history_with_reasoning_source_for_test(&history_file, &canonical, model).unwrap();

        let v45 = projection_cache_key(45, max_chars, keep_last, summary_chars, None);
        let initial = sqlite::read_context_history_sqlite(&history_file, &v45).unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite(
                &history_file,
                &messages,
                initial.source_message_id,
                initial.canonical_generation,
                &v45,
            )
            .unwrap()
        );
        let stale = sqlite::read_context_history_sqlite(&history_file, &v45).unwrap();
        assert!(stale.snapshot_is_current);
        assert_eq!(stale.messages, messages);

        let fingerprint =
            context_projection_fingerprint(0, max_chars, keep_last, summary_chars, None, None);
        let preflight_fits = || {
            sqlite::context_projection_within_compaction_limits_sqlite(
                &history_file,
                &fingerprint,
                max_chars,
                keep_last,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap()
        };
        assert!(
            preflight_fits(),
            "the canonical answer fits the shared budget"
        );
        let (rebuilt, basis) = build_context_history_with_snapshot_basis(
            0,
            &history_file,
            max_chars,
            keep_last,
            summary_chars,
            None,
            None,
        )
        .unwrap();
        assert!(rebuilt.budget_met());
        let marker = rebuilt.messages[1].reasoning_content.as_deref().unwrap();
        assert_eq!(
            compress::decode_reasoning_replay_for_model(model, marker).as_deref(),
            Some(reasoning.as_str())
        );
        assert!(
            persist_context_snapshot_from_basis(&history_file, &rebuilt.messages, &basis.unwrap())
                .unwrap()
        );
        assert!(preflight_fits(), "the saved marker fits the shared budget");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn persisted_v47_projection_rebuilds_unmatched_deepseek_calls_as_answers() {
        use crate::ai::types::{FunctionCall, ToolCall};

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let model = &crate::ai::model_names::all()
            .iter()
            .find(|entry| crate::ai::models::supports_answer_reasoning_replay(&entry.key))
            .expect("registry must contain an answer replay model")
            .key;
        let dir = std::env::temp_dir().join(format!("v47-context-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let (max_chars, keep_last, summary_chars) = (64_000, 8, 0);
        let answer = "Visible explanation. ".repeat(90);
        let reasoning = "Exact hidden reasoning.\n".repeat(360);
        let mut unrelated = Message::text("tool", "An unmatched result remains as evidence.");
        unrelated.tool_call_id = Some("unrelated".into());
        let mut canonical = vec![
            Message::text("system", "p".repeat(61_000)),
            Message::text("user", "Question"),
            Message::text("assistant", &answer),
            unrelated,
            Message::text("user", "Follow-up"),
        ];
        let baseline = compress_messages_for_context_with_outcome(
            canonical.clone(),
            max_chars,
            keep_last,
            summary_chars,
            None,
            None,
        );
        canonical[2].tool_calls = Some(vec![ToolCall {
            id: "missing".into(),
            tool_type: "function".into(),
            function: FunctionCall {
                name: "read_file".into(),
                arguments: "{}".into(),
            },
        }]);
        canonical[2].reasoning_content = Some(reasoning.clone());
        append_history_with_reasoning_source_for_test(&history_file, &canonical, model).unwrap();

        let stale_fingerprint = projection_cache_key(47, max_chars, keep_last, summary_chars, None);
        let initial =
            sqlite::read_context_history_sqlite(&history_file, &stale_fingerprint).unwrap();
        let mut stale_messages = canonical.clone();
        stale_messages[2].reasoning_content =
            Some(compress::encode_reasoning_replay_state(model, &reasoning));
        assert!(
            sqlite::write_context_snapshot_sqlite(
                &history_file,
                &stale_messages,
                initial.source_message_id,
                initial.canonical_generation,
                &stale_fingerprint,
            )
            .unwrap()
        );

        let (rebuilt, basis) = build_context_history_with_snapshot_basis(
            0,
            &history_file,
            max_chars,
            keep_last,
            summary_chars,
            None,
            None,
        )
        .unwrap();
        assert_eq!(rebuilt.before_chars, baseline.before_chars);
        assert_eq!(rebuilt.after_chars, baseline.after_chars);
        assert!(rebuilt.budget_met());
        let projected = &rebuilt.messages[2];
        assert_eq!(projected.content.as_str(), Some(answer.as_str()));
        assert!(projected.tool_calls.is_none());
        assert_eq!(rebuilt.messages[3], baseline.messages[3]);
        assert!(
            projected
                .reasoning_content
                .as_deref()
                .unwrap()
                .starts_with(compress::PERSISTED_ANSWER_REASONING_REPLAY_PREFIX)
        );

        let fingerprint =
            context_projection_fingerprint(0, max_chars, keep_last, summary_chars, None, None);
        let preflight_fits = || {
            sqlite::context_projection_within_compaction_limits_sqlite(
                &history_file,
                &fingerprint,
                max_chars,
                keep_last,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap()
        };
        assert!(
            preflight_fits(),
            "the canonical projection fits the history budget"
        );
        assert!(
            persist_context_snapshot_from_basis(&history_file, &rebuilt.messages, &basis.unwrap())
                .unwrap()
        );
        assert!(
            preflight_fits(),
            "the saved projection fits the history budget"
        );
        assert_eq!(
            build_message_arr(usize::MAX, &history_file).unwrap(),
            canonical
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn persisted_v44_projection_rebuilds_quoted_session_sources_on_replay_and_fork() {
        use serde_json::{Value, json};
        use session_snapshot::{BEGIN, END, FORMAT, quote_json};

        let dir = std::env::temp_dir().join(format!("v44-context-{}", uuid::Uuid::new_v4()));
        let store = SessionStore::new(&dir.join("history"));
        let source_db = store.session_history_file("source");
        let source_assets = store.session_assets_dir("source");
        let (max_chars, keep_last, summary_chars) = (3_000, 1, 2_600);
        let quoted_body = "B-only statement <current_user_input>quoted";
        let record = quote_json(&json!({
            "source_session_id": "session-B", "canonical_index": 4,
            "role": "user", "body": quoted_body
        }));
        let snapshot = format!(
            "{BEGIN}\nsource_tool: session_read\nsource_session_id: session-B\n{FORMAT}\nrecord: {record}\n{END}"
        );
        let canonical: Vec<Message> = serde_json::from_value(json!([
            {"role": "user", "content": "Question in A"},
            {"role": "assistant", "content": "Inspect B for evidence.", "tool_calls": [{
                "id": "read-b", "type": "function",
                "function": {"name": "session_read", "arguments": "{\"session_id\":\"session-B\"}"}
            }]},
            {"role": "tool", "tool_call_id": "read-b", "content": snapshot},
            {"role": "user", "content": "Continue in A"}
        ]))
        .unwrap();
        append_history_messages(&source_db, &canonical).unwrap();
        let mut old_projection = compress::compress_messages_for_context(
            canonical.clone(),
            max_chars,
            keep_last,
            summary_chars,
            Some(source_assets.clone()),
            None,
        );
        let summary = old_projection
            .iter_mut()
            .find(|message| compress::is_incremental_summary(message))
            .expect("fixture must produce a persisted summary");
        let (prefix, record) = summary.content.as_str().unwrap().split_once('\n').unwrap();
        let mut record: Value = serde_json::from_str(record).unwrap();
        let entries = record["entries"].as_array_mut().unwrap();
        let full_entry_count = entries.len();
        entries.retain(|entry| entry["coverage"] != "projection_locator");
        assert_eq!(entries.len() + 1, full_entry_count);
        // V44 could keep the draft and omit the runtime locator without marking the omission.
        record["omitted_entries"] = false.into();
        record["reuse_guard"] = "check_prerequisites_before_using_judgments".into();
        summary.content = format!("{prefix}\n{record}").into();
        let v44 = projection_cache_key(
            44,
            max_chars,
            keep_last,
            summary_chars,
            Some(&source_assets),
        );
        let initial = sqlite::read_context_history_sqlite(&source_db, &v44).unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite(
                &source_db,
                &old_projection,
                initial.source_message_id,
                initial.canonical_generation,
                &v44,
            )
            .unwrap()
        );
        let stale = sqlite::read_context_history_sqlite(&source_db, &v44).unwrap();
        assert!(stale.snapshot_is_current);
        assert_eq!(stale.messages, old_projection);

        // Fork while the parent still has the saved v44 projection.
        store.fork_session("source", "fork").unwrap();
        let fork_db = store.session_history_file("fork");
        let fork_assets = store.session_assets_dir("fork");
        let fork = sqlite::read_context_history_sqlite(&fork_db, &v44).unwrap();
        assert!(fork.snapshot_meta.is_none());
        assert_eq!(fork.messages, canonical);

        for (db, assets) in [(source_db, source_assets), (fork_db, fork_assets)] {
            let read = || {
                build_context_history_with_snapshot_basis(
                    0,
                    &db,
                    max_chars,
                    keep_last,
                    summary_chars,
                    Some(assets.clone()),
                    None,
                )
                .unwrap()
            };
            let (rebuilt, basis) = read();
            let increment = rebuilt
                .messages
                .iter()
                .find(|message| compress::is_incremental_summary(message))
                .unwrap();
            let (_, record) = increment
                .content
                .as_str()
                .unwrap()
                .split_once('\n')
                .unwrap();
            let record: Value = serde_json::from_str(record).unwrap();
            assert!(
                record["entries"].as_array().unwrap().iter().any(|entry| {
                    entry["coverage"] == "projection_locator"
                        && entry["text"].as_str().is_some_and(|text| {
                            text.contains(r#""source_session_id":"session-B""#)
                                && text.contains(r#""canonical_index":4"#)
                        })
                }),
                "rebuild must restore the quoted B locator"
            );
            assert!(
                persist_context_snapshot_from_basis(&db, &rebuilt.messages, &basis.unwrap())
                    .unwrap()
            );
            let fingerprint = context_projection_fingerprint(
                0,
                max_chars,
                keep_last,
                summary_chars,
                Some(&assets),
                None,
            );
            let stored = sqlite::read_context_history_sqlite(&db, &fingerprint).unwrap();
            assert!(stored.snapshot_is_current);
            assert_eq!(stored.messages, rebuilt.messages);
            let replayed = read().0.messages;
            assert_eq!(replayed, stored.messages);
            let normalized = crate::ai::request::normalize_messages_for_request_for_test(&replayed);
            assert!(normalized.iter().any(|message| {
                message.role == "assistant"
                    && value_to_string(&message.content).contains("session-B")
            }));
            assert!(normalized.iter().all(|message| {
                let content = value_to_string(&message.content);
                !content.contains("B-only statement")
                    && (message.role == "assistant" || !content.contains("session-B"))
            }));
            assert_eq!(build_message_arr(usize::MAX, &db).unwrap(), canonical);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn v35_sqlite_context_rebuilds_v34_evidence_snapshot_without_rewriting_canonical() {
        use crate::ai::tools::task_tools::assert_full_evidence_recovery_hints;
        use crate::ai::types::{FunctionCall, ToolCall};

        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir =
            std::env::temp_dir().join(format!("v35-evidence-context-{}", uuid::Uuid::new_v4()));
        let task_id = "task_Original-ID_77";
        for source in ["delivered", "progress"] {
            let session_dir = dir.join(source);
            std::fs::create_dir_all(&session_dir).unwrap();
            let history_file = session_dir.join("history.sqlite");
            let overflow_dir = session_dir.join("archives");
            let arguments = serde_json::json!({"task_id": task_id, "source": source});
            let raw_evidence = serde_json::json!({
                "task_id": task_id,
                "source": source,
                "status": "completed",
                "payload": "Conclusion: preserve complete original evidence.\n".repeat(2_000),
            })
            .to_string();
            assert!(raw_evidence.chars().count() > compress::TOOL_RESULT_RAW_HARD_CAP_CHARS);
            let canonical = vec![
                Message {
                    role: "assistant".into(),
                    content: serde_json::json!(""),
                    tool_calls: Some(vec![ToolCall {
                        id: "original-evidence-call".into(),
                        tool_type: "function".into(),
                        function: FunctionCall {
                            name: "task_evidence_read".into(),
                            arguments: arguments.to_string(),
                        },
                    }]),
                    tool_call_id: None,
                    reasoning_content: None,
                },
                Message {
                    role: "tool".into(),
                    content: serde_json::json!(raw_evidence),
                    tool_calls: None,
                    tool_call_id: Some("original-evidence-call".into()),
                    reasoning_content: None,
                },
            ];
            append_history_messages(&history_file, &canonical).unwrap();
            // Seed an actual saved projection with the pre-summary-default hint.
            // Only canonical raw evidence is rebuilt; no old stub is migrated.
            let old_stub = format!(
                "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]\n\
                 Output preserved for tool `task_evidence_read`.\n\
                 - recovery: canonical history; locate the full result using the retained task ids.\n\
                 - task_evidence: task_id={task_id}; task_evidence_read({arguments}); use this exact task_id, omitting fields/max_chars/cursor"
            );
            assert!(!old_stub.contains("\"view\""));
            let mut old_projection = canonical.clone();
            old_projection[1].content = serde_json::json!(old_stub);
            let old_fingerprint = projection_cache_key(34, 0, 8, 2_000, Some(&overflow_dir));
            let initial =
                sqlite::read_context_history_sqlite(&history_file, &old_fingerprint).unwrap();
            assert!(
                sqlite::write_context_snapshot_sqlite(
                    &history_file,
                    &old_projection,
                    initial.source_message_id,
                    initial.canonical_generation,
                    &old_fingerprint,
                )
                .unwrap()
            );
            let old = sqlite::read_context_history_sqlite(&history_file, &old_fingerprint).unwrap();
            assert!(old.snapshot_is_current);
            assert_eq!(old.messages, old_projection);

            let fingerprint =
                context_projection_fingerprint(0, 0, 8, 2_000, Some(&overflow_dir), None);
            assert_ne!(fingerprint, old_fingerprint);
            let rejected =
                sqlite::read_context_history_sqlite(&history_file, &fingerprint).unwrap();
            assert!(!rejected.snapshot_is_current);
            assert!(rejected.snapshot_meta.is_none());
            assert_eq!(rejected.messages, canonical);
            assert_eq!(rejected.snapshot_stamp, old.snapshot_stamp);
            let (rebuilt, basis) = build_context_history_with_snapshot_basis(
                usize::MAX,
                &history_file,
                0,
                8,
                2_000,
                Some(overflow_dir),
                None,
            )
            .unwrap();
            let rebuilt_stub = rebuilt.messages[1].content.as_str().unwrap();
            assert!(rebuilt_stub.starts_with("[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]"));
            assert_ne!(rebuilt_stub, old_stub);
            assert_full_evidence_recovery_hints(rebuilt_stub);
            for call in rebuilt_stub
                .lines()
                .filter_map(|line| line.split_once("task_evidence_read(").map(|(_, call)| call))
            {
                let recovered_arguments = serde_json::Deserializer::from_str(call)
                    .into_iter::<serde_json::Value>()
                    .next()
                    .unwrap()
                    .unwrap();
                assert_eq!(recovered_arguments["view"], "raw");
                assert_eq!(recovered_arguments["task_id"], task_id);
                assert_eq!(recovered_arguments["source"], source);
            }
            let basis = basis.expect("SQLite rebuild retains snapshot coordinates");
            assert!(
                persist_context_snapshot_from_basis(&history_file, &rebuilt.messages, &basis)
                    .unwrap()
            );
            let current = sqlite::read_context_history_sqlite(&history_file, &fingerprint).unwrap();
            assert!(current.snapshot_is_current);
            assert_eq!(current.messages, rebuilt.messages);
            assert_eq!(
                build_message_arr(usize::MAX, &history_file).unwrap(),
                canonical,
                "rebuilding and saving the projection must leave canonical raw evidence intact"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn context_history_outcome_retries_archive_failure_without_history_change() {
        let _guard = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("context-outcome-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let blocker = dir.join("blocked");
        std::fs::write(&blocker, "not a directory").unwrap();
        let sink = blocker.join("archives");
        let messages = vec![
            Message {
                role: "user".into(),
                content: serde_json::json!("archived source detail ".repeat(500)),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: serde_json::json!("old response"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "user".into(),
                content: serde_json::json!("current question"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        append_history_messages(&history_file, &messages).unwrap();
        let build = || {
            build_context_history_with_outcome(
                1,
                &history_file,
                2_000,
                1,
                0,
                Some(sink.clone()),
                None,
            )
            .unwrap()
        };
        let failed = build();
        assert_eq!(failed.status, ContextCompressionStatus::ArchiveCommitFailed);
        assert!(!failed.budget_met());
        assert_eq!(
            serde_json::to_value(&failed.messages).unwrap(),
            serde_json::to_value(&messages).unwrap()
        );
        let key = context_history_cache_key(&history_file, 1, 2_000, 1, 0, Some(&sink), None);
        assert!(try_get_cached_context_history(&key).is_none());
        assert_eq!(
            build().status,
            ContextCompressionStatus::ArchiveCommitFailed
        );

        // Repair only the sink: the unchanged history key must not retain the
        // failed result or prevent a fresh archive attempt.
        std::fs::rename(&blocker, dir.join("former-blocker")).unwrap();
        std::fs::create_dir_all(&sink).unwrap();
        let recovered = build();
        assert_eq!(recovered.status, ContextCompressionStatus::Complete);
        assert!(recovered.budget_met());
        assert!(recovered.after_chars < recovered.before_chars);
        let cached = try_get_cached_context_history(&key).expect("completed result is cached");
        assert_eq!(cached.status, recovered.status);
        assert_eq!(cached.after_chars, recovered.after_chars);
        assert_eq!(
            serde_json::to_value(&build().messages).unwrap(),
            serde_json::to_value(&recovered.messages).unwrap()
        );
        assert_eq!(
            serde_json::to_value(build_message_arr(usize::MAX, &history_file).unwrap()).unwrap(),
            serde_json::to_value(&messages).unwrap()
        );
        invalidate_context_history_cache_for(&history_file);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn context_history_outcome_cache_preserves_unmet_budget_feedback() {
        let _guard = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let dir =
            std::env::temp_dir().join(format!("context-outcome-cache-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let sink = dir.join("archives");
        let message = Message {
            role: "user".into(),
            content: serde_json::json!("protected current question ".repeat(100)),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        // Compact eligible old dialogue successfully while the protected current
        // question still exceeds the budget. Cache hits must preserve both facts.
        let messages = vec![
            Message {
                content: serde_json::json!("old prompt"),
                ..message.clone()
            },
            Message {
                role: "assistant".into(),
                content: serde_json::json!("old response"),
                ..message.clone()
            },
            message,
        ];
        append_history_messages(&history_file, &messages).unwrap();
        let build = || {
            build_context_history_with_outcome(
                256,
                &history_file,
                1,
                256,
                0,
                Some(sink.clone()),
                None,
            )
            .unwrap()
        };
        let first = build();
        assert_eq!(first.status, ContextCompressionStatus::Complete);
        assert!(!first.budget_met());
        assert!(first.diagnostic().is_some());
        let key = context_history_cache_key(&history_file, 256, 1, 256, 0, Some(&sink), None);
        let cached =
            try_get_cached_context_history(&key).expect("completed protected-tail pass is cached");
        assert_eq!(cached.status, first.status);
        assert_eq!(cached.diagnostic(), first.diagnostic());
        assert!(!cached.budget_met());
        let second = build();
        assert_eq!(second.diagnostic(), first.diagnostic());
        invalidate_context_history_cache_for(&history_file);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Fixture for the boundary-compaction tests: a SQLite session whose old span
    /// is compactable while the protected tail alone exceeds `history_max_chars`,
    /// so the compaction succeeds without ever satisfying the budget. Returns the
    /// app, the canonical messages, and the session assets directory that holds
    /// the recovery archives.
    fn boundary_compaction_fixture(dir_name: &str) -> (App, Vec<Message>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("{dir_name}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut app = crate::ai::tests::test_app_with_cancel_stream(Default::default());
        app.config.history_file = dir.join("history.jsonl");
        app.session_id = "boundary".to_string();
        let store = SessionStore::new(&app.config.history_file);
        app.session_history_file = store.session_history_file(&app.session_id);
        app.config.history_max_chars = 1;
        app.config.history_keep_last = 1;
        app.config.history_summary_max_chars = 4_000;
        let messages = vec![
            Message {
                role: "user".into(),
                content: serde_json::json!("task statement"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: serde_json::json!("old response"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "tool".into(),
                content: serde_json::json!("raw tool detail ".repeat(3_000)),
                tool_calls: None,
                tool_call_id: Some("call-1".to_string()),
                reasoning_content: None,
            },
            Message {
                role: "user".into(),
                content: serde_json::json!("current question"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
        append_history_messages(&app.session_history_file, &messages).unwrap();
        let overflow_dir = store.session_assets_dir(&app.session_id);
        (app, messages, overflow_dir)
    }

    #[tokio::test]
    async fn automatic_compaction_ignores_turn_count_when_mechanical_budgets_fit() {
        let dir = std::env::temp_dir().join(format!(
            "turn-count-does-not-summarize-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut app = crate::ai::tests::test_app_with_cancel_stream(Default::default());
        app.config.history_file = dir.join("history.jsonl");
        app.session_id = "turn-count-does-not-summarize".to_string();
        app.config.history_max_chars = 0;
        let store = SessionStore::new(&app.config.history_file);
        app.session_history_file = store.session_history_file(&app.session_id);
        let messages = (0..=MAX_HISTORY_TURNS)
            .map(|index| Message {
                role: "user".to_string(),
                content: serde_json::json!(format!("short request {index}")),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            })
            .collect::<Vec<_>>();
        append_history_messages(&app.session_history_file, &messages).unwrap();

        compact_session_history_with_app(&app, None).await.unwrap();
        compact_session_history_at_boundary_with_app(&app, None)
            .await
            .unwrap();

        assert_eq!(
            build_message_arr(usize::MAX, &app.session_history_file).unwrap(),
            messages
        );
        assert!(
            !store
                .session_assets_dir(&app.session_id)
                .join("summary-sources")
                .exists(),
            "turn count alone must not invoke model-backed persisted compaction"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn compact_session_history_sqlite_preflight_preserves_noop_projection() {
        let (mut app, messages, overflow_dir) = boundary_compaction_fixture("context-preflight");
        app.config.history_max_chars = 0;
        let fingerprint = context_projection_fingerprint(
            0,
            app.config.history_max_chars,
            app.config.history_keep_last,
            app.config.history_summary_max_chars,
            Some(&overflow_dir),
            None,
        );
        let initial =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite_with_busy_timeout(
                &app.session_history_file,
                &messages,
                initial.source_message_id,
                initial.canonical_generation,
                &fingerprint,
                Duration::from_secs(1),
            )
            .unwrap()
        );
        let folded_evidence = Message {
            role: ROLE_INTERNAL_NOTE.to_string(),
            content: serde_json::json!(format!(
                "{}\nsmall retained evidence",
                compress::COMPRESSED_TOOL_EVIDENCE_MARKER
            )),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_messages(
            &app.session_history_file,
            std::slice::from_ref(&folded_evidence),
        )
        .unwrap();

        assert!(
            sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                0,
                MAX_HISTORY_TURNS,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap()
        );
        assert!(
            !sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                1,
                MAX_HISTORY_TURNS,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap(),
            "stored chars above the configured context budget require the exact path"
        );
        assert!(
            !sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                0,
                1,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap(),
            "SQL user rows are a conservative upper bound for the real-user threshold"
        );
        assert!(
            !sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                0,
                MAX_HISTORY_TURNS,
                0,
            )
            .unwrap(),
            "folded evidence above its inline budget requires the exact path"
        );

        let before =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(!before.snapshot_is_current);
        compact_session_history_with_app(&app, None).await.unwrap();
        let after = read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
            .await
            .unwrap();
        assert!(!after.snapshot_is_current);
        assert_eq!(after.messages, before.messages);
        let mut canonical = messages;
        canonical.push(folded_evidence);
        assert_eq!(
            build_message_arr(usize::MAX, &app.session_history_file).unwrap(),
            canonical
        );
        let image_message = Message {
            role: "assistant".to_string(),
            content: serde_json::json!([{
                "type": "image_url",
                "image_url": { "url": "https://example.invalid/i.png" }
            }]),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_messages(
            &app.session_history_file,
            std::slice::from_ref(&image_message),
        )
        .unwrap();
        assert!(
            !sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                0,
                MAX_HISTORY_TURNS,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap(),
            "nominal image billing must fall back to the exact decoded path"
        );
        let _ = std::fs::remove_dir_all(app.config.history_file.parent().unwrap());
    }

    #[tokio::test]
    async fn sqlite_preflight_defers_recorded_tool_reasoning_in_canonical_tail() {
        let (mut app, messages, overflow_dir) = boundary_compaction_fixture("replay-preflight");
        app.config.history_max_chars = 0;
        let fingerprint = context_projection_fingerprint(
            0,
            app.config.history_max_chars,
            app.config.history_keep_last,
            app.config.history_summary_max_chars,
            Some(&overflow_dir),
            None,
        );
        let initial =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite_with_busy_timeout(
                &app.session_history_file,
                &messages,
                initial.source_message_id,
                initial.canonical_generation,
                &fingerprint,
                Duration::from_secs(1),
            )
            .unwrap()
        );

        let replay_model = crate::ai::model_names::all()
            .into_iter()
            .find(|definition| crate::ai::models::reasoning_content_replay_enabled(&definition.key))
            .expect("model registry must contain an exact-replay model")
            .key
            .clone();
        let replay_message = Message {
            role: "assistant".to_string(),
            content: serde_json::json!(""),
            tool_calls: Some(vec![crate::ai::types::ToolCall {
                id: "call-replay".to_string(),
                tool_type: "function".to_string(),
                function: crate::ai::types::FunctionCall {
                    name: "read_file".to_string(),
                    arguments: "{}".to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: Some("inspect the file before editing".to_string()),
        };
        let mut result = Message::text("tool", "File contents");
        result.tool_call_id = Some("call-replay".into());
        let canonical_tail = [replay_message, result];
        append_history_with_reasoning_source_for_test(
            &app.session_history_file,
            &canonical_tail,
            &replay_model,
        )
        .unwrap();

        let exact = read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
            .await
            .unwrap();
        assert!(!exact.snapshot_is_current);
        let stored_field_chars = |message: &Message| {
            serde_json::to_string(&message.content)
                .unwrap()
                .chars()
                .count()
                + message
                    .tool_calls
                    .as_ref()
                    .map(|calls| serde_json::to_string(calls).unwrap().chars().count())
                    .unwrap_or_default()
                + message
                    .reasoning_content
                    .as_deref()
                    .map(|reasoning| reasoning.chars().count())
                    .unwrap_or_default()
        };
        let mut tool_call_without_reasoning = canonical_tail[0].clone();
        tool_call_without_reasoning.reasoning_content = None;
        let visible_stored_chars = messages.iter().map(stored_field_chars).sum::<usize>()
            + stored_field_chars(&tool_call_without_reasoning)
            + stored_field_chars(&canonical_tail[1]);
        assert!(
            messages_total_chars_pub(&exact.messages) <= visible_stored_chars,
            "stored tool reasoning is only billed after destination replay"
        );
        assert!(
            sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                visible_stored_chars,
                MAX_HISTORY_TURNS,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap(),
            "the SQL preflight must defer tool reasoning even when stored text crosses the budget"
        );
        assert!(
            sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                usize::MAX,
                MAX_HISTORY_TURNS,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap(),
            "replay accounting must stay eligible for the no-op fast path when limits allow it"
        );
        let _ = std::fs::remove_dir_all(app.config.history_file.parent().unwrap());
    }

    #[tokio::test]
    async fn manual_compaction_persists_current_projection_and_preserves_canonical_tail() {
        let _guard = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let (mut app, messages, overflow_dir) = boundary_compaction_fixture("manual-compact");
        app.config.history_max_chars = usize::MAX;
        let fingerprint =
            context_projection_fingerprint(0, usize::MAX, 1, 4_000, Some(&overflow_dir), None);
        let before =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        let mut snapshot = messages.clone();
        snapshot[1].content = serde_json::json!("persisted snapshot response");
        assert!(
            sqlite::write_context_snapshot_sqlite_with_busy_timeout(
                &app.session_history_file,
                &snapshot,
                before.source_message_id,
                before.canonical_generation,
                &fingerprint,
                Duration::from_secs(1),
            )
            .unwrap()
        );
        assert!(
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap()
                .snapshot_is_current
        );
        // Request projection still caps raw tool results under an unlimited
        // context budget, so its cached value is not the stored snapshot.
        let cached = build_context_history(
            0,
            &app.session_history_file,
            usize::MAX,
            1,
            4_000,
            Some(overflow_dir.clone()),
            None,
        )
        .unwrap();
        assert_ne!(cached, snapshot);
        let cache_key = context_history_cache_key(
            &app.session_history_file,
            0,
            usize::MAX,
            1,
            4_000,
            Some(&overflow_dir),
            None,
        );
        assert_eq!(
            try_get_cached_context_history(&cache_key)
                .expect("request projection is cached")
                .messages,
            cached
        );
        let mut appended = messages.last().unwrap().clone();
        appended.content = serde_json::json!("appended during manual compaction");
        let result = compact_session_history_manually_with(&app, None, |input| async {
            // Manual compaction must read the persisted snapshot, not canonical
            // messages or the already-transformed request cache.
            assert_eq!(input, snapshot);
            let outcome = compress::compress_messages_for_context_with_outcome(
                input,
                1,
                1,
                4_000,
                Some(overflow_dir.clone()),
                None,
            );
            assert!(outcome.after_chars < outcome.before_chars);
            assert!(!matches!(
                outcome.status,
                ContextCompressionStatus::MissingArchiveSink
                    | ContextCompressionStatus::ArchiveCommitFailed
            ));
            append_history_messages(&app.session_history_file, &[appended.clone()]).unwrap();
            (outcome.messages, false)
        })
        .await
        .unwrap();
        assert!(result.persisted);
        assert!(result.after_chars < result.before_chars);
        assert_eq!(result.before_chars, messages_total_chars_pub(&snapshot));
        // Check the original key directly: the append and snapshot write also
        // change its revision, which could otherwise mask missing invalidation.
        assert!(try_get_cached_context_history(&cache_key).is_none());
        let mut canonical = messages;
        canonical.push(appended.clone());
        assert_eq!(
            build_message_arr(usize::MAX, &app.session_history_file).unwrap(),
            canonical
        );
        let projected = build_context_history(
            0,
            &app.session_history_file,
            usize::MAX,
            1,
            4_000,
            Some(overflow_dir),
            None,
        )
        .unwrap();
        assert_eq!(projected.last(), Some(&appended));
        assert!(messages_total_chars_pub(&projected) < messages_total_chars_pub(&canonical));
        assert!(projected.iter().any(compress::is_incremental_summary));
        let _ = std::fs::remove_dir_all(app.config.history_file.parent().unwrap());
    }

    #[tokio::test]
    async fn manual_compaction_archive_failure_preserves_projection_and_canonical_history() {
        let _guard = crate::ai::test_support::ENV_LOCK.lock().unwrap();
        let (app, messages, overflow_dir) = boundary_compaction_fixture("manual-archive-fail");
        std::fs::create_dir_all(overflow_dir.parent().unwrap()).unwrap();
        std::fs::write(&overflow_dir, "not a directory").unwrap();
        let result = compact_session_history_manually_with(&app, None, |input| async {
            let outcome = compress::compress_messages_for_context_with_outcome(
                input,
                1,
                1,
                4_000,
                Some(overflow_dir.clone()),
                None,
            );
            assert_eq!(
                outcome.status,
                ContextCompressionStatus::ArchiveCommitFailed
            );
            assert_eq!(outcome.messages, messages);
            (outcome.messages, false)
        })
        .await
        .unwrap();
        assert!(!result.persisted);
        assert_eq!(result.before_chars, result.after_chars);
        assert_eq!(
            build_message_arr(usize::MAX, &app.session_history_file).unwrap(),
            messages
        );
        let fingerprint = context_projection_fingerprint(0, 1, 1, 4_000, Some(&overflow_dir), None);
        let context =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(!context.snapshot_is_current);
        assert_eq!(context.messages, messages);
        let _ = std::fs::remove_dir_all(app.config.history_file.parent().unwrap());
    }

    /// An unmet budget is not a compaction failure: the projection that dropped
    /// and archived the old span must be persisted, otherwise every turn boundary
    /// reads the whole unwritten canonical history and rebuilds it.
    #[tokio::test]
    async fn compact_session_history_persists_projection_with_unmet_budget() {
        let (app, messages, overflow_dir) = boundary_compaction_fixture("context-boundary-unmet");
        let fingerprint = context_projection_fingerprint(0, 1, 1, 4_000, Some(&overflow_dir), None);
        let before =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(!before.snapshot_is_current);
        let scenario = compress::compress_messages_for_context_with_outcome(
            messages.clone(),
            1,
            1,
            4_000,
            Some(overflow_dir.clone()),
            None,
        );
        assert!(
            !scenario.budget_met(),
            "scenario needs a budget no compacted projection can satisfy"
        );
        assert!(
            !matches!(
                scenario.status,
                ContextCompressionStatus::MissingArchiveSink
                    | ContextCompressionStatus::ArchiveCommitFailed
            ),
            "scenario needs an adoptable projection, so only the budget/status gate blocks it"
        );
        assert!(
            scenario.after_chars < messages_total_chars_pub(&messages),
            "scenario needs a projection that really drops or trims the old span"
        );

        compact_session_history_with_app(&app, None).await.unwrap();

        let after = read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
            .await
            .unwrap();
        assert!(
            after.snapshot_is_current,
            "the compacted projection must be persisted even when the budget is unmet"
        );
        assert!(
            messages_total_chars_pub(&after.messages) < messages_total_chars_pub(&messages),
            "the persisted projection should carry the summary instead of the archived span"
        );
        assert_eq!(
            serde_json::to_value(build_message_arr(usize::MAX, &app.session_history_file).unwrap())
                .unwrap(),
            serde_json::to_value(&messages).unwrap(),
            "canonical history keeps every raw message"
        );
        let _ = std::fs::remove_dir_all(app.config.history_file.parent().unwrap());
    }

    /// Recovery storage failure must not replace the
    /// snapshot, and repairing it must let the unchanged history persist on the
    /// next attempt.
    #[tokio::test]
    async fn recent_dialogue_survives_snapshot_rebuild_and_normalized_followup() {
        let dir = std::env::temp_dir().join(format!("recent-dialogue-{}", uuid::Uuid::new_v4()));
        let mut app = crate::ai::tests::test_app_with_cancel_stream(Default::default());
        app.config.history_file = dir.join("history.jsonl");
        app.session_id = "dialogue".into();
        app.config.history_max_chars = 12_000;
        app.config.history_keep_last = compress::PERSISTED_HISTORY_KEEP_RECENT_TURNS;
        app.config.history_summary_max_chars = 0;
        let store = SessionStore::new(&app.config.history_file);
        app.session_history_file = store.session_history_file(&app.session_id);
        let assets = store.session_assets_dir(&app.session_id);
        let message = |role: &str, content: &str| Message {
            role: role.into(),
            content: serde_json::json!(content),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        let correction = message("user", "我在说的是本地 checkout，不是远端仓库。");
        let intermediate = message("user", "查了哪些位置？");
        let answer = message("assistant", "本地结果分两类：工作区是 A，缓存是 B。");
        let derived =
            runtime_derived_assistant_message(serde_json::json!("Unverified review advice."));
        let mut old_derived = derived.clone();
        old_derived.reasoning_content = None;
        let current = message("user", "第二类怎么确认？");
        let mut call = message("assistant", "");
        call.tool_calls = Some(vec![crate::ai::types::ToolCall {
            id: "local-check".into(),
            tool_type: "function".into(),
            function: crate::ai::types::FunctionCall {
                name: "read_file".into(),
                arguments: r#"{"path":"notes.txt"}"#.into(),
            },
        }]);
        let mut result = message("tool", &"raw local evidence\n".repeat(2_000));
        result.tool_call_id = Some("local-check".into());
        let old_prose = message("assistant", &"old investigation details\n".repeat(1_000));
        let canonical = vec![
            message("user", "查远端的结果"),
            message("assistant", "这是远端的旧结论。"),
            correction.clone(),
            old_prose.clone(),
            intermediate.clone(),
            call,
            result.clone(),
            answer.clone(),
            derived.clone(),
            current.clone(),
        ];
        append_history_messages(&app.session_history_file, &canonical).unwrap();
        let keep_last = app.config.history_keep_last;
        let old_fingerprint = projection_cache_key(39, 12_000, keep_last, 0, Some(&assets));
        let basis =
            sqlite::read_context_history_sqlite(&app.session_history_file, &old_fingerprint)
                .unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite_with_busy_timeout(
                &app.session_history_file,
                &[old_derived.clone(), current.clone()],
                basis.source_message_id,
                basis.canonical_generation,
                &old_fingerprint,
                Duration::from_secs(1),
            )
            .unwrap()
        );

        compact_session_history_with_app(&app, None).await.unwrap();
        let fingerprint =
            context_projection_fingerprint(0, 12_000, keep_last, 0, Some(&assets), None);
        let stored =
            sqlite::read_context_history_sqlite(&app.session_history_file, &fingerprint).unwrap();
        assert!(stored.snapshot_is_current);
        assert!(stored.messages.contains(&derived));
        assert!(!stored.messages.contains(&result));
        assert!(!stored.messages.contains(&old_prose));
        assert!(!stored.messages.iter().any(compress::is_incremental_summary));
        assert_eq!(
            build_message_arr(usize::MAX, &app.session_history_file).unwrap(),
            canonical
        );

        let reloaded = build_context_history(
            0,
            &app.session_history_file,
            12_000,
            keep_last,
            0,
            Some(assets),
            None,
        )
        .unwrap();
        assert!(reloaded.contains(&derived));
        let request = crate::ai::request::normalize_messages_for_request_for_test(&reloaded);
        assert!(request.contains(&old_derived));
        assert!(!request.contains(&derived));
        let mut request_messages = request.iter();
        // Every real user turn carries the projection-only envelope.
        let enveloped = |message: &Message| {
            let mut enveloped = message.clone();
            enveloped.content =
                crate::ai::history::wrap_current_user_input(enveloped.content.clone());
            enveloped
        };
        for expected in [
            &enveloped(&correction),
            &enveloped(&intermediate),
            &answer,
            &enveloped(&current),
        ] {
            assert!(
                request_messages.any(|message| message == expected),
                "request lost exact dialogue or changed its order: {expected:?}"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn compact_session_history_keeps_snapshot_when_archive_write_fails() {
        let (app, messages, overflow_dir) =
            boundary_compaction_fixture("context-boundary-archive-fail");
        // A regular file where the session assets directory belongs makes every
        // archive write fail (`create_dir_all` under a file).
        std::fs::create_dir_all(overflow_dir.parent().unwrap()).unwrap();
        std::fs::write(&overflow_dir, "not a directory").unwrap();
        let fingerprint = context_projection_fingerprint(0, 1, 1, 4_000, Some(&overflow_dir), None);

        compact_session_history_with_app(&app, None).await.unwrap();

        let failed =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(
            !failed.snapshot_is_current,
            "a failed archive must keep the previous snapshot so the next boundary retries"
        );
        assert_eq!(failed.messages.len(), messages.len());

        std::fs::remove_file(&overflow_dir).unwrap();
        compact_session_history_with_app(&app, None).await.unwrap();
        let recovered =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(
            recovered.snapshot_is_current,
            "the retry persists the projection once recovery storage is writable"
        );
        let _ = std::fs::remove_dir_all(app.config.history_file.parent().unwrap());
    }

    #[test]
    fn preserve_subagent_history_renames_instead_of_deleting() {
        let dir = std::env::temp_dir().join(format!(
            "preserve_subagent_history_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let history = dir.join("subagent-1-2.jsonl");
        std::fs::write(&history, "{\"role\":\"user\",\"content\":\"hello\"}\n").unwrap();

        // Preservation: the main file is renamed to
        // `<path>.timeout-preserved`; the original path no longer exists.
        let preserved = preserve_subagent_history(&history).expect("preserve should succeed");
        assert_eq!(preserved, preserved_subagent_history_path(&history));
        assert!(!history.exists(), "original history must be renamed away");
        assert!(preserved.exists(), "preserved copy must exist");
        assert!(
            preserved.to_string_lossy().ends_with(".timeout-preserved"),
            "preserved path should carry the .timeout-preserved suffix"
        );

        // Idempotent: calling again (the original path no longer exists)
        // returns None without error.
        assert!(preserve_subagent_history(&history).is_none());

        assert!(preserve_subagent_history(&dir.join("missing.jsonl")).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_subagent_history_removes_revision_cache_entry() {
        let dir = std::env::temp_dir().join(format!(
            "delete_subagent_history_revision_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let history = dir.join("subagent-1-2.sqlite");
        std::fs::File::create(&history).unwrap();

        assert_eq!(sqlite::read_history_revision(&history), Some(0));
        assert!(sqlite::history_revision_cache_contains(&history));

        delete_subagent_history(&history).unwrap();
        assert!(!sqlite::history_revision_cache_contains(&history));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_subagent_history_removes_derived_assets_dir() {
        let dir = std::env::temp_dir().join(format!(
            "delete_subagent_history_assets_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Sync-task naming: `<parent>.subagent-<task_id>.sqlite`; its derived assets
        // dir holds plan_state / side_note / working-checkpoint.
        let history = dir.join("session.subagent-task_x.sqlite");
        std::fs::File::create(&history).unwrap();
        let assets = dir.join("session.subagent-task_x.assets");
        std::fs::create_dir_all(assets.join("side_notes")).unwrap();
        std::fs::write(assets.join("plan-state.json"), "{}").unwrap();
        std::fs::write(assets.join("side_notes").join("foreground.jsonl"), "{}").unwrap();

        delete_subagent_history(&history).unwrap();
        assert!(!history.exists(), "history must be removed");
        assert!(
            !assets.exists(),
            "derived subagent assets dir must be removed"
        );

        // Idempotent: a second call (assets already gone) must not error.
        delete_subagent_history(&history).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_subagent_history_removes_proc_assets_and_spares_main_session_assets() {
        let dir = std::env::temp_dir().join(format!(
            "delete_subagent_history_proc_assets_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Background-process naming: `<parent>.proc-<pid>.sqlite`.
        let proc_history = dir.join("session.proc-4242.sqlite");
        std::fs::File::create(&proc_history).unwrap();
        let proc_assets = dir.join("session.proc-4242.assets");
        std::fs::create_dir_all(&proc_assets).unwrap();
        std::fs::write(proc_assets.join("plan-state.json"), "{}").unwrap();
        delete_subagent_history(&proc_history).unwrap();
        assert!(
            !proc_assets.exists(),
            "proc-derived assets dir must be removed"
        );

        // Defensive guard: a main-session history path (no `.subagent-` / `.proc-`
        // marker) must never delete the main session's assets dir.
        let main_history = dir.join("session.sqlite");
        std::fs::File::create(&main_history).unwrap();
        let main_assets = dir.join("session.assets");
        std::fs::create_dir_all(&main_assets).unwrap();
        std::fs::write(main_assets.join("plan-state.json"), "{}").unwrap();
        delete_subagent_history(&main_history).unwrap();
        assert!(
            main_assets.exists(),
            "main-session assets must survive delete_subagent_history"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preserve_subagent_history_keeps_wal_committed_messages() {
        let dir = std::env::temp_dir().join(format!(
            "preserve_subagent_history_wal_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let history = dir.join("subagent-1-2.sqlite");

        // First write: creates the schema and the first committed message.
        append_history_messages(
            &history,
            &[Message {
                role: "assistant".into(),
                content: serde_json::Value::String("first message".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();

        // Simulate the running sub-agent's cached read connection: the process-wide read pool
        // keeps this connection open past the child's abort, which prevents the
        // last-connection-close WAL checkpoint (history/sqlite/connection.rs `CACHED_READ_CONNS`).
        read_context_history_sqlite(&history, "test-fingerprint").unwrap();

        // A later write is committed to the -wal file and is not yet checkpointed into the main
        // DB (wal_autocheckpoint defaults to 1000 pages).
        append_history_messages(
            &history,
            &[Message {
                role: "assistant".into(),
                content: serde_json::Value::String("second message".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
        )
        .unwrap();
        let wal_path = PathBuf::from(format!("{}-wal", history.display()));
        assert!(
            wal_path.exists(),
            "WAL must hold the second committed message"
        );

        let preserved = preserve_subagent_history(&history).unwrap();
        let messages = build_message_arr(10, &preserved).unwrap();
        let contents: Vec<String> = messages
            .iter()
            .filter_map(|m| m.content.as_str().map(str::to_string))
            .collect();
        assert!(
            contents.iter().any(|c| c == "first message"),
            "preserved snapshot must keep the first message, got {contents:?}"
        );
        assert!(
            contents.iter().any(|c| c == "second message"),
            "preserved snapshot must keep the WAL-committed second message, got {contents:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn persist_preflight_snapshot(
        history_file: &Path,
        overflow_dir: &Path,
        messages: &[Message],
    ) -> String {
        append_history_messages(history_file, messages).unwrap();
        let fingerprint = context_projection_fingerprint(0, 0, 0, 0, Some(overflow_dir), None);
        let initial = sqlite::read_context_history_sqlite(history_file, &fingerprint).unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite(
                history_file,
                messages,
                initial.source_message_id,
                initial.canonical_generation,
                &fingerprint,
            )
            .unwrap()
        );
        fingerprint
    }

    fn sqlite_preflight_fits(history_file: &Path, fingerprint: &str, max_chars: usize) -> bool {
        sqlite::context_projection_within_compaction_limits_sqlite(
            history_file,
            fingerprint,
            max_chars,
            MAX_HISTORY_TURNS,
            compress::compressed_tool_evidence_inline_chars_limit(),
        )
        .unwrap()
    }

    #[test]
    fn sqlite_preflight_excludes_runtime_metadata_and_bills_replayed_reminder() {
        let dir =
            std::env::temp_dir().join(format!("sqlite-metadata-budget-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let overflow_dir = dir.join("assets");
        let mut folded = Message::text(ROLE_INTERNAL_NOTE, "folded evidence");
        folded.reasoning_content = Some(format!(
            "{}{}",
            types::FOLDED_TOOL_ORIGIN,
            "provenance".repeat(1_000)
        ));
        let mut user = Message::text("user", "question");
        attach_request_reminder(&mut user, "replayed reminder");
        let messages = vec![folded, user];
        let fingerprint = persist_preflight_snapshot(&history_file, &overflow_dir, &messages);
        let exact = messages_history_budget_chars_pub(&messages);

        assert!(
            sqlite_preflight_fits(&history_file, &fingerprint, exact),
            "runtime provenance must not inflate the SQL history budget"
        );
        assert!(
            !sqlite_preflight_fits(&history_file, &fingerprint, exact - 1),
            "the replayed reminder and visible content must remain billed"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn sqlite_preflight_counts_incremental_summary_source_chars() {
        let dir =
            std::env::temp_dir().join(format!("sqlite-summary-budget-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let history_file = dir.join("history.sqlite");
        let overflow_dir = dir.join("assets");
        let entries = (0..4)
            .map(|index| serde_json::json!({"text": format!("claim {index}"), "coverage": "unlocated"}))
            .collect::<Vec<_>>();
        let body = format!(
            "{}{}",
            compress::INCREMENTAL_SUMMARY_PREFIX,
            serde_json::json!({"entries": entries})
        );
        let summary = Message::text(ROLE_INTERNAL_NOTE, body);
        let messages = vec![summary];
        let fingerprint = persist_preflight_snapshot(&history_file, &overflow_dir, &messages);
        let exact = messages_history_budget_chars_pub(&messages);
        let legacy_sql_chars = serde_json::to_string(&messages[0].content)
            .unwrap()
            .chars()
            .count();
        let sources =
            compress::render_incremental_summary_sources(messages[0].content.as_str().unwrap())
                .unwrap();
        assert_eq!(
            exact,
            messages[0].content.as_str().unwrap().chars().count() + sources.chars().count()
        );
        assert!(
            exact > legacy_sql_chars,
            "fixture must separate the legacy SQL bound from the exact request-visible charge"
        );

        assert!(
            !sqlite_preflight_fits(&history_file, &fingerprint, legacy_sql_chars),
            "SQL must not skip compaction by omitting rendered summary sources"
        );
        assert!(sqlite_preflight_fits(&history_file, &fingerprint, exact));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn sqlite_preflight_budget_excludes_persisted_reasoning_replay() {
        let dir =
            std::env::temp_dir().join(format!("sqlite-replay-budget-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut app = crate::ai::tests::test_app_with_cancel_stream(Default::default());
        app.config.history_file = dir.join("history.jsonl");
        app.session_id = "sqlite-replay-budget".to_string();
        let store = SessionStore::new(&app.config.history_file);
        app.session_history_file = store.session_history_file(&app.session_id);

        let marker = compress::encode_encrypted_reasoning_replay_state(
            "fixture-model",
            None,
            &[serde_json::json!({
                "type": "reasoning",
                "id": "rs_sql_budget",
                "encrypted_content": "x".repeat(8_000),
            })],
        );
        let messages = vec![
            Message {
                role: "user".into(),
                content: serde_json::json!("question"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: serde_json::json!("answer"),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: Some(marker),
            },
        ];
        append_history_messages(&app.session_history_file, &messages).unwrap();
        let overflow_dir = store.session_assets_dir(&app.session_id);
        let fingerprint = context_projection_fingerprint(0, 0, 0, 0, Some(&overflow_dir), None);
        let initial =
            read_context_history_sqlite_with_retry(&app.session_history_file, &fingerprint)
                .await
                .unwrap();
        assert!(
            sqlite::write_context_snapshot_sqlite_with_busy_timeout(
                &app.session_history_file,
                &messages,
                initial.source_message_id,
                initial.canonical_generation,
                &fingerprint,
                Duration::from_secs(1),
            )
            .unwrap()
        );
        assert!(messages_total_chars_pub(&messages) > 5_000);
        assert!(messages_history_budget_chars_pub(&messages) < 1_000);
        assert!(
            sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                1_000,
                MAX_HISTORY_TURNS,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap(),
            "encrypted replay must not count against the history size budget"
        );
        assert!(
            !sqlite::context_projection_within_compaction_limits_sqlite(
                &app.session_history_file,
                &fingerprint,
                1,
                MAX_HISTORY_TURNS,
                compress::compressed_tool_evidence_inline_chars_limit(),
            )
            .unwrap(),
            "editable history still has a positive budget cost"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
