use std::{
    io,
    path::{Path, PathBuf},
};

use rusqlite::{OptionalExtension, params, params_from_iter};
use serde_json::Value;

use super::super::types::{
    PROXY_INPUT_IMAGES_ORIGIN, PROXY_SIDE_NOTE_ORIGIN, PROXY_TRANSCRIPT_ORIGIN, ROLE_INTERNAL_NOTE,
};
use super::connection::open_history_db;
use super::metadata::invalidate_serve_proxy_thread;
use super::migrations::init_history_schema;
use super::outcomes::{
    clear_llm_prune_marks_meta, clear_prompt_residency_meta,
    drop_ambiguous_tool_execution_outcomes, prune_orphan_tool_execution_outcomes,
};
use super::revision::{
    bump_history_revision, invalidate_context_snapshot,
    invalidate_context_snapshot_unless_covered_by,
};
use super::store::decode_message_content;
use super::{
    SESSION_CWD_META_KEY, SESSION_DEFAULT_SKILLS_META_KEY, SESSION_SERVE_AGENT_META_KEY,
    SESSION_SERVE_EFFORT_META_KEY, SESSION_SERVE_MODEL_META_KEY, SESSION_SUBAGENT_BACKEND_META_KEY,
    SESSION_SUBAGENT_KERNEL_MODEL_META_KEY, SESSION_SUBAGENT_MODEL_META_KEY,
    SESSION_SUBAGENT_WORKER_MODELS_META_KEY, SESSION_WRITE_ROOTS_META_KEY,
};
use aios_kernel::flock::with_session_state_lock;

/// Relocate the asset paths recorded in the history to a new session.
/// On fork, the source assets directory is passed in for an exact prefix replacement; on archive import the source path is unknown, so only
/// controlled relative tails are accepted, avoiding rewrites of arbitrary text or absolute paths.
/// Covers checkpoint markers, archive pointers, incremental-summary sources and fold provenance (see `compress::asset_remap`).
/// The derived context snapshot is always discarded: it is a rebuildable projection of canonical messages and may embed
/// source-session paths even when no canonical row needed a rewrite. Rebuild on next use regenerates target-local
/// pointers through the normal cold-start path.
pub(in crate::ai) fn remap_session_asset_paths_sqlite(
    history_file: &Path,
    source_assets: Option<&Path>,
    target_assets: &Path,
) -> io::Result<usize> {
    with_session_state_lock(history_file, || {
        remap_session_asset_paths_sqlite_unlocked(history_file, source_assets, target_assets)
    })
}

fn remap_session_asset_paths_sqlite_unlocked(
    history_file: &Path,
    source_assets: Option<&Path>,
    target_assets: &Path,
) -> io::Result<usize> {
    let mut conn = open_history_db(history_file)?;
    init_history_schema(&conn)?;
    let tx = conn
        .transaction()
        .map_err(|e| io::Error::other(e.to_string()))?;
    let rows = {
        let mut stmt = tx
            .prepare(
                "SELECT id, content, reasoning_content
                 FROM messages
                 WHERE role = ?1
                   AND (instr(content, '[context_checkpoint path=') > 0
                     OR instr(content, 'archive_file_path') > 0
                     OR instr(content, 'archive_directory_path') > 0
                     OR instr(content, 'source_projection_archive') > 0
                     OR instr(content, '归档文件') > 0
                     OR instr(content, '归档目录') > 0
                     OR instr(content, '[[PRESERVED_CONTENT_STUB_V1]]') > 0
                     OR instr(reasoning_content, 'archive_file_path') > 0)",
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        let rows = stmt
            .query_map([ROLE_INTERNAL_NOTE], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })
            .map_err(|e| io::Error::other(e.to_string()))?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| io::Error::other(e.to_string()))?
    };

    let mut remapped = 0usize;
    for (id, encoded_content, reasoning_content) in rows {
        let content = decode_message_content(&encoded_content);
        let Some(text) = content.as_str() else {
            continue;
        };
        let (after_checkpoint, checkpoint_changed) =
            match remap_context_checkpoint_marker(text, source_assets, target_assets) {
                Some(remapped) => (remapped, true),
                None => (text.to_string(), false),
            };
        let (new_content, new_reasoning) = super::super::compress::remap_message_for_session_move(
            &after_checkpoint,
            reasoning_content.as_deref(),
            checkpoint_changed,
            text,
            source_assets,
            target_assets,
        );
        if !checkpoint_changed && new_content.is_none() && new_reasoning.is_none() {
            continue;
        }
        let content_changed = checkpoint_changed || new_content.is_some();
        let final_content = new_content.unwrap_or(after_checkpoint);
        // Re-encode exactly like the writer: content is a JSON string value,
        // reasoning_content is stored raw (see `store.rs` message insert).
        if content_changed {
            let encoded = serde_json::to_string(&Value::String(final_content))
                .map_err(|e| io::Error::other(e.to_string()))?;
            tx.execute(
                "UPDATE messages SET content = ?1 WHERE id = ?2",
                params![encoded, id],
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        }
        if let Some(reasoning) = new_reasoning {
            tx.execute(
                "UPDATE messages SET reasoning_content = ?1 WHERE id = ?2",
                params![reasoning, id],
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        }
        remapped += 1;
    }
    // A moved session is a new epoch: derived snapshots must be rebuilt even
    // when no canonical row changed.
    invalidate_context_snapshot(&tx)?;
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))?;
    Ok(remapped)
}

fn remap_context_checkpoint_marker(
    text: &str,
    source_assets: Option<&Path>,
    target_assets: &Path,
) -> Option<String> {
    const PREFIX: &str = "[context_checkpoint path=";
    let leading_len = text.len().checked_sub(text.trim_start().len())?;
    let (leading, trimmed) = text.split_at(leading_len);
    let rest = trimmed.strip_prefix(PREFIX)?;
    let closing = rest.find(']')?;
    let recorded = Path::new(&rest[..closing]);
    let relative = source_assets
        .and_then(|source| recorded.strip_prefix(source).ok())
        .and_then(checked_context_checkpoint_relative)
        .or_else(|| checked_context_checkpoint_relative(recorded))?;
    let remapped = target_assets.join(relative);
    Some(format!(
        "{leading}{PREFIX}{}{}",
        remapped.display(),
        &rest[closing..]
    ))
}

fn checked_context_checkpoint_relative(path: &Path) -> Option<PathBuf> {
    let mut found_checkpoint_dir = false;
    let mut relative = PathBuf::new();
    let mut has_file = false;
    for component in path.components() {
        if !found_checkpoint_dir {
            if let std::path::Component::Normal(part) = component
                && part == "context-checkpoints"
            {
                relative.push(part);
                found_checkpoint_dir = true;
            }
            continue;
        };
        match component {
            std::path::Component::Normal(part) => {
                relative.push(part);
                has_file = true;
            }
            _ => return None,
        }
    }
    (found_checkpoint_dir && has_file).then_some(relative)
}

pub(in crate::ai) fn clear_session_history_sqlite(path: &Path) -> io::Result<()> {
    with_session_state_lock(path, || clear_session_history_sqlite_unlocked(path))
}

fn clear_session_history_sqlite_unlocked(path: &Path) -> io::Result<()> {
    let mut conn = match open_history_db(path) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    init_history_schema(&conn)?;
    // Transaction wrapper: DELETE messages / DELETE meta / bump revision must commit atomically,
    // otherwise a crash in the middle leaves the inconsistent state “messages cleared but revision unchanged”,
    // which would make the context cache misjudge that nothing changed and keep serving the old history.
    let tx = conn
        .transaction()
        .map_err(|e| io::Error::other(e.to_string()))?;
    tx.execute("DELETE FROM messages", [])
        .map_err(|e| io::Error::other(e.to_string()))?;
    invalidate_context_snapshot(&tx)?;
    tx.execute("DELETE FROM tool_execution_outcomes", [])
        .map_err(|e| io::Error::other(e.to_string()))?;
    tx.execute("DELETE FROM interrupted_stream_diagnostics", [])
        .map_err(|e| io::Error::other(e.to_string()))?;
    tx.execute("DELETE FROM skill_activation_events", [])
        .map_err(|e| io::Error::other(e.to_string()))?;
    // Keep the history_revision row: it is the cache-invalidation counter and must stay **monotonically increasing** across clears.
    // history_generation is the fencing token for concurrent snapshot writes and must also increase monotonically after a clear;
    // turn_seq is likewise session-scoped identity; clearing the context must not let old numbers be reused.
    // If they were deleted along with the rest, the bump would restart at 1; after the version regresses it could collide with
    // the revision of early cache entries, and already-invalidated old history would be wrongly hit.
    // Session runtime defaults must also survive clears so reopened sessions retain their config.
    let preserved_meta_keys = [
        "history_revision",
        "history_generation",
        "turn_seq",
        SESSION_SERVE_MODEL_META_KEY,
        SESSION_SERVE_AGENT_META_KEY,
        SESSION_SERVE_EFFORT_META_KEY,
        SESSION_SUBAGENT_BACKEND_META_KEY,
        SESSION_SUBAGENT_KERNEL_MODEL_META_KEY,
        SESSION_SUBAGENT_MODEL_META_KEY,
        SESSION_SUBAGENT_WORKER_MODELS_META_KEY,
        SESSION_DEFAULT_SKILLS_META_KEY,
        SESSION_WRITE_ROOTS_META_KEY,
        SESSION_CWD_META_KEY,
    ];
    let placeholders = std::iter::repeat_n("?", preserved_meta_keys.len())
        .collect::<Vec<_>>()
        .join(", ");
    tx.execute(
        &format!("DELETE FROM meta WHERE key NOT IN ({placeholders})"),
        params_from_iter(preserved_meta_keys),
    )
    .map_err(|e| io::Error::other(e.to_string()))?;
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))
}

/// Keep only the first `keep` rows of the messages table (ascending by id). Used for session branching:
/// copy the full SQLite file, then roll back to the given message count. `keep == 0` clears messages
/// and projections while retaining other session metadata, unlike clear-history.
pub(in crate::ai) fn truncate_messages_sqlite(path: &Path, keep: usize) -> io::Result<()> {
    with_session_state_lock(path, || truncate_messages_sqlite_unlocked(path, keep))
}

fn invalidate_truncated_proxy_thread(
    tx: &rusqlite::Transaction<'_>,
    cutoff: i64,
) -> io::Result<()> {
    let removes_proxy = tx
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM messages WHERE id > ?1 AND (
                reasoning_content = ?2 OR
                (role = 'user' AND (substr(reasoning_content, 1, length(?3)) = ?3
                    OR substr(reasoning_content, 1, length(?4)) = ?4))))",
            params![cutoff, PROXY_TRANSCRIPT_ORIGIN, PROXY_SIDE_NOTE_ORIGIN, PROXY_INPUT_IMAGES_ORIGIN],
            |row| row.get::<_, bool>(0),
        )
        .map_err(io::Error::other)?;
    if removes_proxy {
        // The remote thread may still contain the deleted text. Invalidate
        // its resume id in the same transaction as the history truncation.
        invalidate_serve_proxy_thread(tx, true)?;
    }
    Ok(())
}

fn truncate_messages_sqlite_unlocked(path: &Path, keep: usize) -> io::Result<()> {
    let mut conn = match open_history_db(path) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    init_history_schema(&conn)?;
    // Deletes and revision changes commit atomically, so cached context cannot
    // remain valid after its canonical rows are removed.
    let tx = conn
        .transaction()
        .map_err(|e| io::Error::other(e.to_string()))?;
    drop_ambiguous_tool_execution_outcomes(&tx)?;
    if keep == 0 {
        invalidate_serve_proxy_thread(&tx, true)?;
        tx.execute("DELETE FROM messages", [])
            .map_err(|e| io::Error::other(e.to_string()))?;
        invalidate_context_snapshot(&tx)?;
        tx.execute("DELETE FROM tool_execution_outcomes", [])
            .map_err(|e| io::Error::other(e.to_string()))?;
        tx.execute("DELETE FROM interrupted_stream_diagnostics", [])
            .map_err(|e| io::Error::other(e.to_string()))?;
        tx.execute("DELETE FROM skill_activation_events", [])
            .map_err(|e| io::Error::other(e.to_string()))?;
        clear_llm_prune_marks_meta(&tx)?;
        clear_prompt_residency_meta(&tx)?;
        bump_history_revision(&tx)?;
        return tx.commit().map_err(|e| io::Error::other(e.to_string()));
    }
    // Take the largest id among the first `keep` rows and delete every row after it.
    let cutoff: Option<i64> = tx
        .query_row(
            "SELECT id FROM messages ORDER BY id ASC LIMIT 1 OFFSET ?1",
            params![(keep as i64) - 1],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| io::Error::other(e.to_string()))?;
    if let Some(cutoff_id) = cutoff {
        invalidate_truncated_proxy_thread(&tx, cutoff_id)?;
        let removed = tx
            .execute("DELETE FROM messages WHERE id > ?1", params![cutoff_id])
            .map_err(|e| io::Error::other(e.to_string()))?;
        if removed > 0 {
            invalidate_context_snapshot_unless_covered_by(&tx, cutoff_id)?;
        }
        clear_llm_prune_marks_meta(&tx)?;
        if removed > 0 {
            clear_prompt_residency_meta(&tx)?;
        }
    }
    prune_orphan_tool_execution_outcomes(&tx)?;
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))
}

/// Keep the first `keep_turns` intervals bounded by persisted `role='user'` rows.
///
/// Runtime-synthetic user messages also count as boundaries here.
pub(in crate::ai) fn truncate_messages_to_user_turns_sqlite(
    path: &Path,
    keep_turns: usize,
) -> io::Result<()> {
    if keep_turns == 0 {
        return truncate_messages_sqlite(path, 0);
    }

    with_session_state_lock(path, || {
        truncate_messages_to_user_turns_sqlite_unlocked(path, keep_turns)
    })
}

fn truncate_messages_to_user_turns_sqlite_unlocked(
    path: &Path,
    keep_turns: usize,
) -> io::Result<()> {
    let mut conn = match open_history_db(path) {
        Ok(connection) => connection,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    init_history_schema(&conn)?;
    let tx = conn
        .transaction()
        .map_err(|error| io::Error::other(error.to_string()))?;
    drop_ambiguous_tool_execution_outcomes(&tx)?;
    let next_turn_start: Option<i64> = tx
        .query_row(
            "SELECT id FROM messages WHERE role = 'user' ORDER BY id ASC LIMIT 1 OFFSET ?1",
            params![keep_turns as i64],
            |row| row.get(0),
        )
        .optional()
        .map_err(|error| io::Error::other(error.to_string()))?;
    if let Some(next_turn_start) = next_turn_start {
        invalidate_truncated_proxy_thread(&tx, next_turn_start.saturating_sub(1))?;
        tx.execute(
            "DELETE FROM messages WHERE id >= ?1",
            params![next_turn_start],
        )
        .map_err(|error| io::Error::other(error.to_string()))?;
        invalidate_context_snapshot_unless_covered_by(&tx, next_turn_start.saturating_sub(1))?;
        clear_llm_prune_marks_meta(&tx)?;
        clear_prompt_residency_meta(&tx)?;
    }
    prune_orphan_tool_execution_outcomes(&tx)?;
    bump_history_revision(&tx)?;
    tx.commit()
        .map_err(|error| io::Error::other(error.to_string()))
}
