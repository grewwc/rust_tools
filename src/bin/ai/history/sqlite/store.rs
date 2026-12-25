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
    parse_still_waiting_wake_identity, proxy_transcript_message,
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
    append_history_rows(
        path,
        entries.iter().map(|message| (message, None)),
        source_model,
    )
    .map(|_| ())
}

pub(in crate::ai) fn append_proxy_input_sqlite(path: &Path, prompt: String) -> io::Result<i64> {
    let message = proxy_transcript_message("user", prompt);
    Ok(
        append_history_rows(path, std::iter::once((&message, None)), None)?
            .expect("proxy input append inserts one row"),
    )
}

/// Append a proxy reply and its display metadata, with the input row when
/// committing a side-note delivery. All rows become visible together.
pub(in crate::ai) fn append_proxy_reply_sqlite(
    path: &Path,
    side_note: Option<Message>,
    answer: String,
    activity: &[String],
) -> io::Result<()> {
    let reply = proxy_transcript_message("assistant", answer);
    let note = side_note.iter().map(|note| (note, None));
    let reply = (&reply, (!activity.is_empty()).then_some(activity));
    append_history_rows(path, note.chain(std::iter::once(reply)), None).map(|_| ())
}

fn append_history_rows<'a>(
    path: &Path,
    entries: impl Iterator<Item = (&'a Message, Option<&'a [String]>)> + Clone,
    source_model: Option<&str>,
) -> io::Result<Option<i64>> {
    with_session_state_lock(path, || {
        append_history_rows_unlocked(path, entries, source_model)
    })
}

fn append_history_rows_unlocked<'a>(
    path: &Path,
    entries: impl Iterator<Item = (&'a Message, Option<&'a [String]>)> + Clone,
    source_model: Option<&str>,
) -> io::Result<Option<i64>> {
    let mut conn = open_history_db(path)?;
    init_history_schema(&conn)?;
    let mut entries = entries.peekable();
    if entries.peek().is_none() {
        return Ok(None);
    }
    let first_user_in_blob = entries
        .clone()
        .map(|(message, _)| message)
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
    let last_inserted = tx.last_insert_rowid();
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))?;
    Ok(Some(last_inserted))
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
    insert_messages(&tx, messages.iter().map(|message| (message, None)), None)?;
    prune_orphan_tool_execution_outcomes(&tx)?;
    refresh_first_user_prompt_meta(&tx, messages)?;
    bump_history_revision(&tx)?;
    tx.commit().map_err(|e| io::Error::other(e.to_string()))
}

fn insert_messages<'a>(
    conn: &Connection,
    messages: impl Iterator<Item = (&'a Message, Option<&'a [String]>)>,
    source_model: Option<&str>,
) -> io::Result<()> {
    let mut stmt = conn
        .prepare(
            "INSERT INTO messages
                (role, content, tool_calls, tool_call_id, reasoning_content, source_model,
                 reasoning_source_route, proxy_activity)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    for (message, activity) in messages {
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
        let proxy_activity = activity
            .map(serde_json::to_string)
            .transpose()
            .map_err(io::Error::other)?;
        stmt.execute(params![
            message.role,
            content,
            tool_calls,
            message.tool_call_id,
            reasoning,
            source_model,
            source_route,
            proxy_activity,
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
    read_messages_with_sql_params(conn, sql, [])
}

pub(super) fn read_messages_with_sql_params<P: rusqlite::Params>(
    conn: &Connection,
    sql: &str,
    params: P,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map(params, |row| {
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

/// Read the last `limit` canonical rows together with the full row count.
/// Equivalent to `read_stored_messages_sqlite(path, 0)` followed by a tail
/// `split_off`, without decoding the rows the caller would discard.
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
    let rows = match first_kept_id {
        Some(id) => read_stored_where(&tx, "id >= ?1", &[id], false)?,
        None => read_stored_where(&tx, "id > ?1", &[0], false)?,
    };
    Ok((total.max(0) as usize, rows))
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
    let placeholders = vec!["?"; ids.len()].join(",");
    read_stored_where(&conn, &format!("id IN ({placeholders})"), ids, false)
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
             COALESCE(reasoning_content, '') != ?1 AND
             substr(COALESCE(reasoning_content, ''), 1, length(?2)) != ?2
             ORDER BY id LIMIT 2 OFFSET ?3",
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
        let ids = stmt
            .query_map(
                params![
                    super::super::types::RUNTIME_SYNTHETIC_USER_ORIGIN,
                    super::super::types::PROXY_SIDE_NOTE_ORIGIN,
                    offset
                ],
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
    let schema = conn
        .prepare("SELECT * FROM messages LIMIT 0")
        .map_err(|e| io::Error::other(e.to_string()))?;
    let optional_column = |column| {
        if schema.column_names().any(|name| name == column) {
            column
        } else {
            "NULL"
        }
    };
    let timestamp_column = optional_column("created_at");
    let activity_column = optional_column("proxy_activity");
    drop(schema);
    let order = if descending { "DESC" } else { "ASC" };
    let mut stmt = conn
        .prepare(&format!(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content, id, {timestamp_column}, {activity_column}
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
                proxy_activity: row
                    .get::<_, Option<String>>(7)?
                    .and_then(|raw| serde_json::from_str(&raw).ok())
                    .unwrap_or_default(),
            })
        })
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut out = Vec::new();
    for row in rows {
        let stored = row.map_err(|e| io::Error::other(e.to_string()))?;
        if stop(&stored) {
            return Ok(vec![stored]);
        }
        if !descending {
            out.push(stored);
        }
    }
    Ok(out)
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

/// The delivery ID is recorded in the same transaction as the note and its reply.
pub(in crate::ai) fn proxy_side_note_message_id(
    path: &Path,
    delivery_id: &str,
    author: &str,
) -> io::Result<Option<i64>> {
    if !path.exists() {
        return Ok(None);
    }
    let conn = super::connection::open_history_db_read_only(path)?;
    let origin = super::super::types::proxy_side_note_delivery_origin(delivery_id, author);
    conn.query_row(
        "SELECT id FROM messages WHERE role = 'user' AND reasoning_content = ?1 LIMIT 1",
        [origin],
        |row| row.get(0),
    )
    .optional()
    .map_err(io::Error::other)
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

/// The `source_model` recorded for the newest message batch, if any. A session
/// started outside serve (for example with a CLI `--model`) has no stored serve
/// override, so this provenance is the only record of the model it used.
pub(in crate::ai) fn read_last_source_model_sqlite(path: &Path) -> io::Result<Option<String>> {
    let conn = match super::connection::open_history_db_read_only(path) {
        Ok(conn) => conn,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    // A fresh or pre-migration database has no `messages` table or no
    // `source_model` column; both read as "no provenance" here.
    let has_source_model = conn
        .prepare("SELECT * FROM messages LIMIT 0")
        .and_then(|stmt| Ok(stmt.column_names().any(|name| name == "source_model")))
        .unwrap_or(false);
    if !has_source_model {
        return Ok(None);
    }
    conn.query_row(
        "SELECT source_model FROM messages WHERE source_model IS NOT NULL ORDER BY id DESC LIMIT 1",
        [],
        |row| row.get(0),
    )
    .optional()
    .map_err(|e| io::Error::other(e.to_string()))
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
