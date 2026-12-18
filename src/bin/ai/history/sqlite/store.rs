use std::{
    io,
    path::{Path, PathBuf},
};

use serde_json::Value;

use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use crate::ai::types::ToolCall;

use super::super::compress::value_to_string;
use super::super::types::{
    Message, ROLE_INTERNAL_NOTE, StoredMessage, WAKE_NOTE_DEDUP_SCAN,
    parse_still_waiting_wake_identity,
};
use super::{
    connection::open_history_db,
    migrations::init_history_schema,
    outcomes::{drop_ambiguous_tool_execution_outcomes, prune_orphan_tool_execution_outcomes},
    revision::{bump_history_revision, invalidate_context_snapshot, touch_session_activity},
};
use aios_kernel::flock::with_session_state_lock;

/// The canonical lineage and physical snapshot epoch used to fence writes.
/// Ordinary canonical appends leave both counters unchanged.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::ai) struct SnapshotStamp {
    pub(in crate::ai) canonical_generation: i64,
    pub(in crate::ai) snapshot_revision: i64,
}

/// Metadata for the stored prefix accepted by the current projection policy.
/// Its message count and watermark describe the snapshot before merging the
/// canonical tail and applying turn-scoped guidance filtering.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::ai) struct SnapshotReadMeta {
    pub(in crate::ai) source_message_id: i64,
    pub(in crate::ai) message_count: usize,
    pub(in crate::ai) projection_fingerprint: String,
    pub(in crate::ai) compression_state: Option<String>,
    pub(in crate::ai) guidance_unchanged: bool,
}

/// The rebuildable context consumed by the model's actual request. Canonical
/// `messages` rows are the durable truth; this projection combines a compatible
/// snapshot with the canonical tail. `source_message_id` is the latest canonical
/// watermark. The write stamp remains available even when policy filtering
/// rejects the stored prefix.
pub(in crate::ai) struct ContextHistory {
    pub(in crate::ai) messages: Vec<Message>,
    pub(in crate::ai) source_message_id: i64,
    pub(in crate::ai) canonical_generation: i64,
    pub(in crate::ai) snapshot_revision: i64,
    pub(in crate::ai) snapshot_stamp: SnapshotStamp,
    pub(in crate::ai) snapshot_meta: Option<SnapshotReadMeta>,
    pub(in crate::ai) snapshot_is_current: bool,
}

pub(in crate::ai) struct RecentTurnWindow {
    pub(in crate::ai) messages: Vec<Message>,
    // Live from `main` in non-test builds; `main` is not rooted under the test harness.
    #[cfg_attr(test, allow(dead_code))]
    pub(in crate::ai) start_message_id: Option<i64>,
    pub(in crate::ai) has_older_messages: bool,
}

/// Lightweight metadata needed for the `/ss` list display.
pub(in crate::ai) struct SessionListMetadata {
    pub(in crate::ai) first_user_prompt: Option<String>,
    pub(in crate::ai) session_title: Option<String>,
    pub(in crate::ai) last_activity_unix_ms: Option<i64>,
    pub(in crate::ai) history_revision: i64,
    /// The terminal process's last working directory, if one was recorded.
    pub(in crate::ai) cwd: Option<PathBuf>,
    /// Whether the user marked this session as important via `/mark`.
    pub(in crate::ai) marked: bool,
    /// Whether the user formally archived this session via `/archive`.
    /// Archived sessions stay readable but are hidden from the default
    /// `/ss` list, refused by `/ss use`, and skipped by prune.
    pub(in crate::ai) archived: bool,
}
/// Atomically reserves a session-global turn sequence number.
///
/// The number is stored in SQLite metadata rather than process memory, so restarts
/// and multiple processes recovering the same session never produce duplicates.
/// For an existing session the first allocation continues from the persisted
/// user-turn count, matching the earlier `turn_index` semantics.
pub(in crate::ai) fn reserve_turn_index_sqlite(path: &Path) -> io::Result<usize> {
    with_session_state_lock(path, || reserve_turn_index_sqlite_unlocked(path))
}

fn reserve_turn_index_sqlite_unlocked(path: &Path) -> io::Result<usize> {
    let mut conn = open_history_db(path)?;
    init_history_schema(&conn)?;
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|e| io::Error::other(e.to_string()))?;

    let current = tx
        .query_row("SELECT value FROM meta WHERE key = 'turn_seq'", [], |row| {
            row.get::<_, String>(0)
        })
        .optional()
        .map_err(|e| io::Error::other(e.to_string()))?
        .and_then(|value| value.parse::<i64>().ok())
        .unwrap_or_else(|| {
            tx.query_row(
                "SELECT COUNT(*) FROM messages WHERE role = 'user'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0)
        })
        .max(0);
    let next = current
        .checked_add(1)
        .ok_or_else(|| io::Error::other("turn sequence overflow"))?;
    tx.execute(
        "INSERT INTO meta(key, value) VALUES('turn_seq', ?1)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![next.to_string()],
    )
    .map_err(|e| io::Error::other(e.to_string()))?;
    touch_session_activity(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))?;
    usize::try_from(current).map_err(io::Error::other)
}
/// Count persisted `role='user'` rows without decoding message bodies. This
/// includes runtime-synthetic users; `user_input_turn_count` counts real turns.
pub(in crate::ai) fn count_user_turns_sqlite(path: &Path) -> io::Result<usize> {
    if !path.exists() {
        return Ok(0);
    }
    let conn = open_history_db(path)?;
    // The schema may not exist yet (brand-new session); return 0 directly when the messages table is missing.
    let table_exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='messages'",
            [],
            |_| Ok(true),
        )
        .optional()
        .map_err(|e| io::Error::other(e.to_string()))?
        .unwrap_or(false);
    if !table_exists {
        return Ok(0);
    }
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(1) FROM messages WHERE role = 'user'",
            [],
            |row| row.get(0),
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(count.max(0) as usize)
}

pub(in crate::ai) fn append_history_sqlite(path: &Path, entries: Vec<Message>) -> io::Result<()> {
    append_history_sqlite_for_model(path, entries, None)
}

/// Only append raw messages to canonical history. The model origin is kept as side metadata and never rewrites
/// `Message` itself; provider-specific projections are only produced later when building a rebuildable context view.
pub(in crate::ai) fn append_history_sqlite_for_model(
    path: &Path,
    entries: Vec<Message>,
    source_model: Option<&str>,
) -> io::Result<()> {
    with_session_state_lock(path, || {
        append_history_sqlite_for_model_unlocked(path, entries, source_model)
    })
}

fn append_history_sqlite_for_model_unlocked(
    path: &Path,
    entries: Vec<Message>,
    source_model: Option<&str>,
) -> io::Result<()> {
    let mut conn = open_history_db(path)?;
    init_history_schema(&conn)?;
    if entries.is_empty() {
        return Ok(());
    }
    let first_user_in_blob = entries
        .iter()
        .find(|message| message.role == "user")
        .map(|message| value_to_string(&message.content));
    let tx = conn
        .transaction()
        .map_err(|e| io::Error::other(e.to_string()))?;
    {
        let existing_first: Option<String> = tx
            .query_row(
                "SELECT value FROM meta WHERE key='first_user_prompt' LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()
            .unwrap_or(None);
        if existing_first.is_none() {
            let first_existing_user: Option<String> = tx
                .query_row(
                    "SELECT content FROM messages WHERE role='user' ORDER BY id ASC LIMIT 1",
                    [],
                    |row| row.get(0),
                )
                .optional()
                .unwrap_or(None);
            let first_user_prompt = first_existing_user.or(first_user_in_blob.clone());
            if let Some(v) = first_user_prompt.as_deref() {
                let _ = tx.execute(
                    "INSERT OR IGNORE INTO meta (key, value) VALUES ('first_user_prompt', ?1)",
                    params![v],
                );
            }
        }
        insert_messages(&tx, entries, source_model)?;
    }
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))
}

pub(in crate::ai) fn replace_all_messages_sqlite(
    path: &Path,
    messages: &[Message],
) -> io::Result<()> {
    with_session_state_lock(path, || {
        replace_all_messages_sqlite_unlocked(path, messages)
    })
}

/// For the same process and set of task_ids, remove earlier TASK_WAIT_TIMEOUT
/// “still waiting” notes from the scanned tail before the caller appends the latest note:
/// it deletes all old waiting notes within the last `WAKE_NOTE_DEDUP_SCAN` messages whose identity matches the note about to be appended
/// (the caller then appends the latest one at the tail); returns `Ok(false)` for non-“still waiting” wake notes or when nothing matches.
pub(in crate::ai) fn coalesce_repeated_wait_wake_notes_sqlite(
    path: &Path,
    note: &Message,
) -> io::Result<bool> {
    with_session_state_lock(path, || {
        coalesce_repeated_wait_wake_notes_sqlite_unlocked(path, note)
    })
}

fn coalesce_repeated_wait_wake_notes_sqlite_unlocked(
    path: &Path,
    note: &Message,
) -> io::Result<bool> {
    // Skip database queries for notes that are not “still waiting”.
    if note.role != ROLE_INTERNAL_NOTE {
        return Ok(false);
    }
    let Some(text) = note.content.as_str() else {
        return Ok(false);
    };
    let Some(identity) = parse_still_waiting_wake_identity(text) else {
        return Ok(false);
    };

    let mut conn = open_history_db(path)?;
    init_history_schema(&conn)?;
    let mut stmt = conn
        .prepare(
            // Consistent with the blob backend: the window is the last WAKE_NOTE_DEDUP_SCAN messages of the history (any role),
            // then identity matching runs over the internal_note rows inside it — LIMIT applies before the role filter.
            "SELECT id, content
             FROM (SELECT id, content, role FROM messages ORDER BY id DESC LIMIT ?1)
             WHERE role = ?2
             ORDER BY id ASC",
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    let rows = stmt
        .query_map(
            params![WAKE_NOTE_DEDUP_SCAN as i64, ROLE_INTERNAL_NOTE],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut to_delete = Vec::<i64>::new();
    for row in rows {
        let (id, content_json) = row.map_err(|e| io::Error::other(e.to_string()))?;
        let content = decode_message_content(&content_json);
        let Some(content_text) = content.as_str() else {
            continue;
        };
        if parse_still_waiting_wake_identity(content_text).as_ref() == Some(&identity) {
            to_delete.push(id);
        }
    }
    if to_delete.is_empty() {
        return Ok(false);
    }

    drop(stmt);
    let tx = conn
        .transaction()
        .map_err(|e| io::Error::other(e.to_string()))?;
    for id in &to_delete {
        tx.execute("DELETE FROM messages WHERE id=?1", params![id])
            .map_err(|e| io::Error::other(e.to_string()))?;
    }
    // Deleting canonical rows punches an interior hole that a snapshot covering
    // them cannot represent, so the derived projection (and every ring entry)
    // must go before the deletion becomes visible.
    invalidate_context_snapshot(&tx)?;
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))?;
    Ok(true)
}

fn replace_all_messages_sqlite_unlocked(path: &Path, messages: &[Message]) -> io::Result<()> {
    let mut conn = open_history_db(path)?;
    init_history_schema(&conn)?;
    let tx = conn
        .transaction()
        .map_err(|e| io::Error::other(e.to_string()))?;
    drop_ambiguous_tool_execution_outcomes(&tx)?;
    tx.execute("DELETE FROM messages", [])
        .map_err(|e| io::Error::other(e.to_string()))?;
    invalidate_context_snapshot(&tx)?;
    tx.execute("DELETE FROM meta WHERE key='first_user_prompt'", [])
        .map_err(|e| io::Error::other(e.to_string()))?;
    insert_messages(&tx, messages.to_vec(), None)?;
    prune_orphan_tool_execution_outcomes(&tx)?;
    refresh_first_user_prompt_meta(&tx, messages)?;
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))
}

fn insert_messages(
    conn: &Connection,
    messages: Vec<Message>,
    source_model: Option<&str>,
) -> io::Result<()> {
    let mut stmt = conn
        .prepare(
            "INSERT INTO messages
                (role, content, tool_calls, tool_call_id, reasoning_content, source_model,
                 reasoning_source_route)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    for message in messages {
        let reasoning = message.reasoning_content.as_deref();
        let recorded = if message.role == "assistant" && source_model.is_some() {
            reasoning.and_then(super::super::compress::decode_recorded_plaintext_reasoning)
        } else {
            None
        };
        let (reasoning, source_model, source_route) = match recorded.as_ref() {
            Some(recorded) => (
                Some(recorded.reasoning.as_str()),
                Some(recorded.model.as_str()),
                Some(recorded.route.as_str()),
            ),
            None => (reasoning, source_model, None),
        };
        let content =
            serde_json::to_string(&message.content).map_err(|e| io::Error::other(e.to_string()))?;
        let tool_calls = message
            .tool_calls
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|e| io::Error::other(e.to_string()))?;
        stmt.execute(params![
            message.role,
            content,
            tool_calls,
            message.tool_call_id,
            reasoning,
            source_model,
            source_route,
        ])
        .map_err(|e| io::Error::other(e.to_string()))?;
    }
    Ok(())
}

fn refresh_first_user_prompt_meta(conn: &Connection, messages: &[Message]) -> io::Result<()> {
    let Some(first_user_prompt) = messages
        .iter()
        .find(|message| message.role == "user")
        .map(|message| value_to_string(&message.content))
    else {
        return Ok(());
    };
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('first_user_prompt', ?1)",
        params![first_user_prompt],
    )
    .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(())
}

pub(super) fn read_messages_with_sql(
    conn: &Connection,
    sql: &str,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map([], |row| {
        let role: String = row.get(0)?;
        let content: String = row.get(1)?;
        let tool_calls: Option<String> = row.get(2)?;
        let tool_call_id: Option<String> = row.get(3)?;
        let reasoning_content: Option<String> = row.get(4)?;
        Ok((role, content, tool_calls, tool_call_id, reasoning_content))
    })?;
    let mut messages = Vec::new();
    for row in rows {
        let (role, content, tool_calls, tool_call_id, reasoning_content) = row?;
        messages.push(Message {
            role,
            content: decode_message_content(&content),
            tool_calls: decode_tool_calls(tool_calls.as_deref()),
            tool_call_id,
            reasoning_content,
        });
    }
    Ok(messages)
}
pub(super) fn decode_message_content(content: &str) -> Value {
    serde_json::from_str(content).unwrap_or_else(|_| Value::String(content.to_string()))
}

pub(super) fn decode_tool_calls(tool_calls: Option<&str>) -> Option<Vec<ToolCall>> {
    tool_calls.and_then(|raw| serde_json::from_str(raw).ok())
}

fn decode_stored_tool_calls(
    raw: Option<&str>,
    message_id: i64,
) -> rusqlite::Result<Option<Vec<ToolCall>>> {
    raw.map(|raw| {
        serde_json::from_str(raw).map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                2,
                rusqlite::types::Type::Text,
                Box::new(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Reply reference m{message_id} has invalid tool_calls JSON: {error}"),
                )),
            )
        })
    })
    .transpose()
}

pub(in crate::ai) fn read_all_messages_sqlite(path: &Path) -> io::Result<Vec<Message>> {
    let conn = open_history_db(path)?;
    read_canonical_messages(&conn)
}

/// Read canonical content and display metadata in one query, ordered by message ID.
/// The watermark excludes prior turns without relying on timestamps or row counts.
pub(in crate::ai) fn read_stored_messages_sqlite(
    path: &Path,
    after_message_id: i64,
) -> io::Result<Vec<StoredMessage>> {
    let conn = super::connection::open_history_db_read_only(path)?;
    read_stored_where(&conn, "id > ?1", &[after_message_id], false)
}

pub(in crate::ai) struct CanonicalHistoryReader<'conn> {
    conn: &'conn Connection,
    pub(in crate::ai) total: usize,
    pub(in crate::ai) generation: Option<i64>,
    pub(in crate::ai) watermark: i64,
}

pub(in crate::ai) fn with_canonical_history_sqlite<R>(
    path: &Path,
    read: impl FnOnce(CanonicalHistoryReader<'_>) -> R,
) -> io::Result<R> {
    let mut conn = super::connection::open_history_db_read_only(path)?;
    let tx = conn.transaction().map_err(io::Error::other)?;
    let total: i64 = tx
        .query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))
        .map_err(io::Error::other)?;
    let watermark = tx
        .query_row("SELECT COALESCE(MAX(id), 0) FROM messages", [], |row| {
            row.get(0)
        })
        .map_err(io::Error::other)?;
    let generation = super::revision::history_generation(&tx).ok();
    Ok(read(CanonicalHistoryReader {
        conn: &tx,
        total: usize::try_from(total).map_err(io::Error::other)?,
        generation,
        watermark,
    }))
}

impl CanonicalHistoryReader<'_> {
    fn id_at(&self, index: usize) -> io::Result<Option<i64>> {
        if index >= self.total {
            return Ok(None);
        }
        self.conn
            .query_row(
                "SELECT id FROM messages ORDER BY id LIMIT 1 OFFSET ?1",
                [i64::try_from(index).unwrap_or(i64::MAX)],
                |row| row.get(0),
            )
            .optional()
            .map_err(io::Error::other)
    }

    pub(in crate::ai) fn read_index(&self, index: usize) -> io::Result<Option<StoredMessage>> {
        let Some(id) = self.id_at(index)? else {
            return Ok(None);
        };
        read_stored_where(self.conn, "id = ?1", &[id], false).map(|mut rows| rows.pop())
    }

    pub(in crate::ai) fn read_ids(&self, ids: &[i64]) -> io::Result<Vec<StoredMessage>> {
        read_stored_ids(self.conn, ids)
    }

    pub(in crate::ai) fn visit_from(
        &self,
        from: usize,
        mut visit: impl FnMut(usize, &StoredMessage),
    ) -> io::Result<()> {
        let Some(first_id) = self.id_at(from)? else {
            return Ok(());
        };
        let mut index = from;
        visit_stored_where(self.conn, "id >= ?1", &[first_id], false, |stored| {
            visit(index, &stored);
            index += 1;
            false
        })
    }

    pub(in crate::ai) fn read_page(
        &self,
        from: Option<usize>,
        limit: usize,
        role: Option<&str>,
    ) -> io::Result<Vec<(usize, StoredMessage)>> {
        let (first_id, order) = if let Some(from) = from {
            let Some(id) = self.id_at(from)? else {
                return Ok(Vec::new());
            };
            (id, "ASC")
        } else {
            (i64::MIN, "DESC")
        };
        let mut selection = self
            .conn
            .prepare(&format!(
                "SELECT id FROM messages WHERE id >= ?1 AND (?2 IS NULL OR role = ?2)
             ORDER BY id {order} LIMIT ?3"
            ))
            .map_err(io::Error::other)?;
        let mut ids = selection
            .query_map(
                params![first_id, role, i64::try_from(limit).unwrap_or(i64::MAX)],
                |row| row.get::<_, i64>(0),
            )
            .map_err(io::Error::other)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(io::Error::other)?;
        if from.is_none() {
            ids.reverse();
        }
        let Some(&first_selected) = ids.first() else {
            return Ok(Vec::new());
        };
        let count_between = |lower, upper| -> io::Result<usize> {
            let count: i64 = self
                .conn
                .query_row(
                    "SELECT COUNT(*) FROM messages WHERE id >= ?1 AND id < ?2",
                    params![lower, upper],
                    |row| row.get(0),
                )
                .map_err(io::Error::other)?;
            usize::try_from(count).map_err(io::Error::other)
        };
        let mut index = match (from, role) {
            (Some(from), Some(_)) => from + count_between(first_id, first_selected)?,
            (Some(from), None) => from,
            (None, None) => self.total - ids.len(),
            (None, Some(_)) => {
                let suffix: i64 = self
                    .conn
                    .query_row(
                        "SELECT COUNT(*) FROM messages WHERE id >= ?1",
                        [first_selected],
                        |row| row.get(0),
                    )
                    .map_err(io::Error::other)?;
                self.total - usize::try_from(suffix).map_err(io::Error::other)?
            }
        };
        let rows = self.read_ids(&ids)?;
        let mut page = Vec::with_capacity(rows.len());
        for (position, row) in rows.into_iter().enumerate() {
            page.push((index, row));
            if let Some(&next_id) = ids.get(position + 1) {
                index += if role.is_some() {
                    count_between(ids[position], next_id)?
                } else {
                    1
                };
            }
        }
        Ok(page)
    }
}

/// Read the last `limit` canonical rows together with the full row count.
/// Equivalent to `read_stored_messages_sqlite(path, 0)` followed by a tail
/// `split_off`, without decoding the rows the caller would discard. A cut tail
/// is extended back to the latest real user prompt so a long tool-heavy turn
/// still exposes the question it answers; the returned rows remain a
/// contiguous suffix of canonical history.
pub(in crate::ai) fn read_stored_messages_tail_sqlite(
    path: &Path,
    limit: usize,
) -> io::Result<(usize, Vec<StoredMessage>)> {
    let mut conn = super::connection::open_history_db_read_only(path)?;
    // A deferred read transaction keeps the count and the tail on one snapshot,
    // as the single full-list query did.
    let tx = conn
        .transaction()
        .map_err(|e| io::Error::other(e.to_string()))?;
    let total: i64 = tx
        .query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))
        .map_err(|e| io::Error::other(e.to_string()))?;
    if limit == 0 {
        return Ok((total.max(0) as usize, Vec::new()));
    }
    // Walking back `limit - 1` rows from the newest lands on the first kept
    // row; no row there means the history is shorter than the limit, so every
    // row is kept.
    let offset = i64::try_from(limit - 1).unwrap_or(i64::MAX);
    let first_kept_id: Option<i64> = tx
        .query_row(
            "SELECT id FROM messages ORDER BY id DESC LIMIT 1 OFFSET ?1",
            params![offset],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut rows = match first_kept_id {
        Some(id) => read_stored_where(&tx, "id >= ?1", &[id], false)?,
        None => read_stored_where(&tx, "id > ?1", &[0], false)?,
    };
    let total = total.max(0) as usize;
    if !rows.is_empty()
        && rows.len() < total
        && !rows.iter().any(|stored| {
            stored.message.role == "user"
                && !super::super::is_runtime_synthetic_user_message(&stored.message)
        })
    {
        let boundary = read_stored_where_until(&tx, "role = 'user'", &[], true, |stored| {
            !super::super::is_runtime_synthetic_user_message(&stored.message)
        })?;
        if let Some(boundary) = boundary.first() {
            rows = read_stored_where(&tx, "id >= ?1", &[boundary.message_id], false)?;
        }
    }
    Ok((total, rows))
}

/// Read the latest real user turn from canonical history, excluding older turns.
/// Synthetic user handoffs remain inside the turn rather than becoming boundaries.
pub(in crate::ai) fn read_previous_turn_messages_sqlite(
    path: &Path,
) -> io::Result<Vec<StoredMessage>> {
    let conn = super::connection::open_history_db_read_only(path)?;
    let boundary = read_stored_where_until(&conn, "role = 'user'", &[], true, |stored| {
        !super::super::is_runtime_synthetic_user_message(&stored.message)
    })?;
    match boundary.first() {
        Some(boundary) => read_stored_where(&conn, "id >= ?1", &[boundary.message_id], false),
        None => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod audit_scope_tests {
    use super::*;

    #[test]
    fn audit_previous_turn_boundary_excludes_older_changes_and_keeps_synthetic_handoffs() {
        let temp = std::env::temp_dir().join(format!("audit-scope-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp).unwrap();
        let path = temp.join("history.sqlite");
        let message = |role: &str, text: &str| Message {
            role: role.into(),
            content: serde_json::Value::String(text.into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_sqlite(
            &path,
            vec![
                message("user", "old request"),
                message("assistant", "old.rs was changed"),
                message("user", "last request"),
                message("assistant", "new.rs was changed"),
                crate::ai::history::runtime_synthetic_user_message(serde_json::json!(
                    "delegated result"
                )),
                message("assistant", "last result"),
            ],
        )
        .unwrap();
        let records = read_previous_turn_messages_sqlite(&path).unwrap();
        assert_eq!(records.len(), 4);
        assert_eq!(records[0].message.content.as_str(), Some("last request"));
        assert!(crate::ai::history::is_runtime_synthetic_user_message(
            &records[2].message
        ));
        assert!(
            !records
                .iter()
                .any(|record| record.message.content.as_str() == Some("old.rs was changed"))
        );
        let _ = std::fs::remove_dir_all(temp);
    }
}

#[cfg(test)]
mod tail_read_tests {
    use super::*;

    #[test]
    fn tail_read_matches_full_read_split_off_across_id_gaps() {
        let temp = std::env::temp_dir().join(format!("tail-read-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp).unwrap();
        let path = temp.join("history.sqlite");
        let message = |role: &str, text: &str| Message {
            role: role.into(),
            content: serde_json::Value::String(text.into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_sqlite(
            &path,
            (0..7)
                .map(|i| {
                    message(
                        if i % 2 == 0 { "user" } else { "assistant" },
                        &format!("m{i}"),
                    )
                })
                .collect(),
        )
        .unwrap();
        // Punch interior holes so ids no longer line up with positions.
        let conn = open_history_db(&path).unwrap();
        conn.execute("DELETE FROM messages WHERE id IN (2, 5)", [])
            .unwrap();
        drop(conn);

        let full = read_stored_messages_sqlite(&path, 0).unwrap();
        assert_eq!(full.len(), 5);
        let shape = |stored: &StoredMessage| {
            (
                stored.message_id,
                stored.created_at,
                stored.message.role.clone(),
                stored.message.content.clone(),
            )
        };
        for limit in [0usize, 1, 2, 4, 5, 6, usize::MAX] {
            let (total, tail) = read_stored_messages_tail_sqlite(&path, limit).unwrap();
            assert_eq!(total, full.len(), "limit {limit}");
            let start = full.len().saturating_sub(limit);
            assert_eq!(tail.len(), full.len() - start, "limit {limit}");
            let expected: Vec<_> = full[start..].iter().map(shape).collect();
            let actual: Vec<_> = tail.iter().map(shape).collect();
            assert_eq!(actual, expected, "limit {limit}");
        }
        let _ = std::fs::remove_dir_all(temp);
    }

    #[test]
    fn tail_read_extends_cut_turn_to_latest_real_user_prompt() {
        let temp = std::env::temp_dir().join(format!("tail-prompt-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp).unwrap();
        let path = temp.join("history.sqlite");
        let message = |role: &str, text: &str| Message {
            role: role.into(),
            content: serde_json::Value::String(text.into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        append_history_sqlite(
            &path,
            vec![
                message("user", "real question"),
                message("assistant", "working"),
                message("tool", "step one"),
                crate::ai::history::runtime_synthetic_user_message(serde_json::json!(
                    "delegated result"
                )),
                message("assistant", "step two"),
                message("tool", "step three"),
            ],
        )
        .unwrap();

        let (total, tail) = read_stored_messages_tail_sqlite(&path, 2).unwrap();
        assert_eq!(total, 6);
        assert_eq!(tail.len(), 6);
        assert_eq!(tail[0].message.content.as_str(), Some("real question"));
        let (_, tail) = read_stored_messages_tail_sqlite(&path, 1).unwrap();
        assert_eq!(tail.len(), 6);

        append_history_sqlite(
            &path,
            vec![
                message("user", "newer question"),
                message("tool", "newer step"),
            ],
        )
        .unwrap();
        let (total, tail) = read_stored_messages_tail_sqlite(&path, 1).unwrap();
        assert_eq!(total, 8);
        assert_eq!(tail.len(), 2);
        assert_eq!(tail[0].message.content.as_str(), Some("newer question"));
        let _ = std::fs::remove_dir_all(temp);
    }
}

/// Look up stable canonical identities without scanning unrelated message bodies.
pub(in crate::ai) fn read_stored_messages_by_ids_sqlite(
    path: &Path,
    ids: &[i64],
) -> io::Result<Vec<StoredMessage>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let conn = super::connection::open_history_db_read_only(path)?;
    read_stored_ids(&conn, ids)
}

fn read_stored_ids(conn: &Connection, ids: &[i64]) -> io::Result<Vec<StoredMessage>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let placeholders = vec!["?"; ids.len()].join(",");
    read_stored_where(conn, &format!("id IN ({placeholders})"), ids, false)
}

/// Select conclusions within a real user turn, or count backwards through all
/// conclusions. Synthetic user messages never split a real user's interval.
pub(in crate::ai) fn read_assistant_reply_sqlite(
    path: &Path,
    user_ordinal: Option<usize>,
    nth_back: usize,
) -> io::Result<Option<StoredMessage>> {
    if nth_back == 0 || user_ordinal == Some(0) {
        return Ok(None);
    }
    let conn = super::connection::open_history_db_read_only(path)?;
    let mut bounds = Vec::new();
    let predicate = if let Some(ordinal) = user_ordinal {
        let offset = i64::try_from(ordinal)
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Reply reference user ordinal exceeds SQLite's signed 64-bit range",
                )
            })?
            .checked_sub(1)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Reply reference user ordinal must be positive",
                )
            })?;
        let mut stmt = conn
            .prepare(
                "SELECT id FROM messages WHERE role = 'user' AND
             COALESCE(reasoning_content, '') != ?1 ORDER BY id LIMIT 2 OFFSET ?2",
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        let ids = stmt
            .query_map(
                params![super::super::types::RUNTIME_SYNTHETIC_USER_ORIGIN, offset],
                |row| row.get::<_, i64>(0),
            )
            .map_err(|e| io::Error::other(e.to_string()))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| io::Error::other(e.to_string()))?;
        let Some(first) = ids.first() else {
            return Ok(None);
        };
        bounds.push(*first);
        bounds.push(ids.get(1).copied().unwrap_or(i64::MAX));
        "role = 'assistant' AND id > ?1 AND id < ?2"
    } else {
        "role = 'assistant'"
    };
    let mut seen = 0;
    // Iterate the query lazily; the latest conclusion usually needs one row.
    read_stored_where_until(&conn, predicate, &bounds, true, |stored| {
        if super::super::reply_reference::assistant_body(&stored.message).is_some() {
            seen += 1;
            seen == nth_back
        } else {
            false
        }
    })
    .map(|mut rows| rows.pop())
}

pub(in crate::ai) fn read_recent_reply_candidates_sqlite(
    path: &Path,
) -> io::Result<Vec<StoredMessage>> {
    let conn = super::connection::open_history_db_read_only(path)?;
    read_stored_where(
        &conn,
        "id IN (SELECT id FROM messages WHERE role = 'assistant' ORDER BY id DESC LIMIT 64)",
        &[],
        false,
    )
}

fn read_stored_where(
    conn: &Connection,
    predicate: &str,
    ids: &[i64],
    descending: bool,
) -> io::Result<Vec<StoredMessage>> {
    read_stored_where_until(conn, predicate, ids, descending, |_| false)
}

fn read_stored_where_until(
    conn: &Connection,
    predicate: &str,
    ids: &[i64],
    descending: bool,
    mut stop: impl FnMut(&StoredMessage) -> bool,
) -> io::Result<Vec<StoredMessage>> {
    let mut out = Vec::new();
    visit_stored_where(conn, predicate, ids, descending, |stored| {
        if stop(&stored) {
            out.clear();
            out.push(stored);
            true
        } else {
            if !descending {
                out.push(stored);
            }
            false
        }
    })?;
    Ok(out)
}

fn visit_stored_where(
    conn: &Connection,
    predicate: &str,
    ids: &[i64],
    descending: bool,
    mut stop: impl FnMut(StoredMessage) -> bool,
) -> io::Result<()> {
    let timestamp_column = if conn
        .prepare("SELECT * FROM messages LIMIT 0")
        .map_err(|e| io::Error::other(e.to_string()))?
        .column_names()
        .any(|name| name == "created_at")
    {
        "created_at"
    } else {
        "NULL"
    };
    let order = if descending { "DESC" } else { "ASC" };
    let mut stmt = conn
        .prepare(&format!(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content, id, {timestamp_column}
         FROM messages WHERE {predicate} ORDER BY id {order}"
    ))
        .map_err(|e| io::Error::other(e.to_string()))?;
    let rows = stmt
        .query_map(rusqlite::params_from_iter(ids), |row| {
            let content: String = row.get(1)?;
            let calls: Option<String> = row.get(2)?;
            Ok(StoredMessage {
                message: Message {
                    role: row.get(0)?,
                    content: decode_message_content(&content),
                    tool_calls: decode_stored_tool_calls(calls.as_deref(), row.get(5)?)?,
                    tool_call_id: row.get(3)?,
                    reasoning_content: row.get(4)?,
                },
                message_id: row.get(5)?,
                created_at: match row.get_ref(6)? {
                    rusqlite::types::ValueRef::Integer(value) => Some(value),
                    _ => None,
                },
            })
        })
        .map_err(|e| io::Error::other(e.to_string()))?;
    for row in rows {
        let stored = row.map_err(|e| io::Error::other(e.to_string()))?;
        if stop(stored) {
            break;
        }
    }
    Ok(())
}

pub(in crate::ai) fn read_message_watermark_sqlite(path: &Path) -> io::Result<i64> {
    if !path.exists() {
        return Ok(0);
    }
    let conn = super::connection::open_history_db_read_only(path)?;
    conn.query_row("SELECT COALESCE(MAX(id), 0) FROM messages", [], |row| {
        row.get(0)
    })
    .map_err(|e| io::Error::other(e.to_string()))
}

/// Read a source session without creating it, migrating it, or changing its journal mode.
pub(in crate::ai) fn read_all_messages_sqlite_read_only(path: &Path) -> io::Result<Vec<Message>> {
    let conn = super::connection::open_history_db_read_only(path)?;
    read_canonical_messages(&conn)
}

/// Return the canonical message count without
/// deserializing rows, so callers can skip full content comparison when
/// counts already differ (the common dirty-switch case).
pub(in crate::ai) fn message_count_sqlite_read_only(path: &Path) -> io::Result<usize> {
    use rusqlite::OptionalExtension;
    let conn = super::connection::open_history_db_read_only(path)?;
    let count: Option<i64> = conn
        .query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))
        .optional()
        .map_err(|e| io::Error::other(e.to_string()))?;
    Ok(count.unwrap_or(0).max(0) as usize)
}

fn read_canonical_messages(conn: &Connection) -> io::Result<Vec<Message>> {
    read_messages_with_sql(
        conn,
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content
         FROM messages
         ORDER BY id ASC",
    )
    .map_err(|e| io::Error::other(e.to_string()))
}

/// Read the full canonical message list together with each message's persisted
/// `source_model` provenance recorded for its write batch. Display-only
/// consumers (`/history` view, replay attribution) use this; the shared `Message`
/// type deliberately does not carry the model, so it travels as a parallel value.
pub(in crate::ai) fn read_all_messages_with_models_sqlite(
    path: &Path,
) -> io::Result<Vec<(Message, Option<String>)>> {
    let conn = match open_history_db(path) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    // Same self-healing as `build_message_arr_sqlite`: a fresh file has no
    // `messages` table yet and a pre-migration DB lacks the `source_model`
    // column, so ensure the schema (including the column migration) first.
    init_history_schema(&conn)?;
    read_history_with_ids(&conn).map(|rows| {
        rows.into_iter()
            .map(|(message, model, _)| (message, model))
            .collect()
    })
}

pub(in crate::ai) fn read_history_with_ids_sqlite(
    path: &Path,
) -> io::Result<Vec<(Message, Option<String>, Option<i64>)>> {
    let conn = super::connection::open_history_db_read_only(path)?;
    read_history_with_ids(&conn)
}

fn read_history_with_ids(
    conn: &Connection,
) -> io::Result<Vec<(Message, Option<String>, Option<i64>)>> {
    let source_model = if conn
        .prepare("SELECT * FROM messages LIMIT 0")
        .map_err(|e| io::Error::other(e.to_string()))?
        .column_names()
        .any(|name| name == "source_model")
    {
        "source_model"
    } else {
        "NULL"
    };
    let mut stmt = conn.prepare(&format!(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content, {source_model}, id FROM messages ORDER BY id"
    )).map_err(|e| io::Error::other(e.to_string()))?;
    stmt.query_map([], |row| {
        let content: String = row.get(1)?;
        let calls: Option<String> = row.get(2)?;
        Ok((
            Message {
                role: row.get(0)?,
                content: decode_message_content(&content),
                tool_calls: decode_stored_tool_calls(calls.as_deref(), row.get(6)?)?,
                tool_call_id: row.get(3)?,
                reasoning_content: row.get(4)?,
            },
            row.get(5)?,
            Some(row.get(6)?),
        ))
    })
    .map_err(|e| io::Error::other(e.to_string()))?
    .collect::<rusqlite::Result<Vec<_>>>()
    .map_err(|e| io::Error::other(e.to_string()))
}

pub(super) fn read_messages_since_id(
    conn: &Connection,
    start_message_id: i64,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let mut stmt = conn.prepare(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content
         FROM messages
         WHERE id >= ?1
         ORDER BY id ASC",
    )?;
    let rows = stmt.query_map(params![start_message_id], |row| {
        let role: String = row.get(0)?;
        let content: String = row.get(1)?;
        let tool_calls: Option<String> = row.get(2)?;
        let tool_call_id: Option<String> = row.get(3)?;
        let reasoning_content: Option<String> = row.get(4)?;
        Ok((role, content, tool_calls, tool_call_id, reasoning_content))
    })?;
    let mut messages = Vec::new();
    for row in rows {
        let (role, content, tool_calls, tool_call_id, reasoning_content) = row?;
        messages.push(Message {
            role,
            content: decode_message_content(&content),
            tool_calls: decode_tool_calls(tool_calls.as_deref()),
            tool_call_id,
            reasoning_content,
        });
    }
    Ok(messages)
}
