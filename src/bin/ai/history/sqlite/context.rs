use std::{
    io::{self, Read},
    path::Path,
    time::{Duration, Instant},
};

use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use super::super::compress;
use super::super::compress::{
    COMPRESSED_TOOL_EVIDENCE_MARKER, INCREMENTAL_SUMMARY_PREFIX,
    PERSISTED_ANSWER_REASONING_REPLAY_PREFIX, PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX,
    PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX, PERSISTED_REASONING_REPLAY_PREFIX,
};
use super::super::tool_guidance::ToolGuidanceFilter;
use super::super::types::{
    Message, PROXY_INPUT_IMAGES_ORIGIN, PROXY_SIDE_NOTE_ORIGIN, PROXY_TRANSCRIPT_ORIGIN,
    ROLE_INTERNAL_NOTE, RUNTIME_DERIVED_ASSISTANT_ORIGIN,
};
use super::connection::{
    open_history_db, open_history_db_with_busy_timeout, sqlite_error, with_cached_read_conn,
};
use super::migrations::init_history_schema;
use super::revision::{
    bump_history_revision, clear_context_snapshot_compression_state, history_generation,
};
use super::store::{
    RecentTurnWindow, decode_message_content, decode_tool_calls, read_messages_since_id,
    read_messages_with_sql, read_messages_with_sql_params,
};
use super::{ContextHistory, SnapshotReadMeta, SnapshotStamp};
use aios_kernel::flock::with_session_state_lock_until;

fn canonical_projection_visibility_sql(
    origin_param: &str,
    side_note_param: &str,
    images_param: &str,
) -> String {
    format!(
        "(reasoning_content IS NULL OR (
             reasoning_content <> {origin_param}
             AND (role <> 'user'
                  OR (substr(reasoning_content, 1, length({side_note_param})) <> {side_note_param}
                      AND substr(reasoning_content, 1, length({images_param})) <> {images_param}))
         ))"
    )
}

fn read_projected_canonical_messages_after_id(
    conn: &Connection,
    after_id: i64,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let visibility_sql = canonical_projection_visibility_sql("?2", "?3", "?4");
    let sql = format!(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content, source_model,
                reasoning_source_route
         FROM messages
         WHERE id > ?1 AND {visibility_sql}
         ORDER BY id ASC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(
        params![
            after_id,
            PROXY_TRANSCRIPT_ORIGIN,
            PROXY_SIDE_NOTE_ORIGIN,
            PROXY_INPUT_IMAGES_ORIGIN,
        ],
        |row| {
            let role: String = row.get(0)?;
            let content: String = row.get(1)?;
            let tool_calls: Option<String> = row.get(2)?;
            let tool_call_id: Option<String> = row.get(3)?;
            let reasoning_content: Option<String> = row.get(4)?;
            let source_model: Option<String> = row.get(5)?;
            let source_route: Option<String> = row.get(6)?;
            Ok((
                Message {
                    role,
                    content: decode_message_content(&content),
                    tool_calls: decode_tool_calls(tool_calls.as_deref()),
                    tool_call_id,
                    reasoning_content,
                },
                source_model,
                source_route,
            ))
        },
    )?;

    // Task reports are canonical display metadata, never model context.
    let mut rows_out = Vec::new();
    for row in rows {
        let (mut message, source_model, source_route) = row?;
        if crate::ai::tools::task_tools::TaskReport::is_message_metadata(&message) {
            message.reasoning_content = None;
        }
        rows_out.push((message, source_model, source_route));
    }
    // One pass over the whole tail so the most recent tool groups keep their
    // narration while older ones stay tightly capped.
    Ok(compress::sanitize_projected_canonical_rows(rows_out))
}

/// Append the canonical messages that survive a truncation but lie past the
/// retained snapshot watermark, so the snapshot covers the whole surviving
/// prefix and `snapshot_is_current` holds on the next turn.
///
/// Truncation already deleted everything past the cutoff, so every row after
/// the watermark belongs to the surviving history. The appended rows use the
/// same persisted projection as a freshly written snapshot; guidance filtering
/// still runs whenever the projection is served.
pub(super) fn extend_context_snapshot_through_latest(conn: &Connection) -> io::Result<()> {
    let snapshot: Option<(i64, i64)> = conn
        .query_row(
            "SELECT source_message_id, snapshot_revision
             FROM context_snapshot WHERE singleton = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let Some((watermark, snapshot_revision)) = snapshot else {
        return Ok(());
    };
    // Rewinds invalidate reuse even when no canonical tail survives.
    clear_context_snapshot_compression_state(conn)?;
    let latest: i64 = conn
        .query_row("SELECT COALESCE(MAX(id), 0) FROM messages", [], |row| {
            row.get(0)
        })
        .map_err(|error| io::Error::other(error.to_string()))?;
    if latest <= watermark {
        return Ok(());
    }
    let next_snapshot_revision = snapshot_revision
        .checked_add(1)
        .ok_or_else(|| io::Error::other("context snapshot revision overflow"))?;
    let tail = read_projected_canonical_messages_after_id(conn, watermark)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let next_position: i64 = conn
        .query_row(
            "SELECT COALESCE(MAX(position) + 1, 0) FROM context_messages",
            [],
            |row| row.get(0),
        )
        .map_err(|error| io::Error::other(error.to_string()))?;
    let mut stmt = conn
        .prepare(
            "INSERT INTO context_messages
                (position, role, content, tool_calls, tool_call_id, reasoning_content)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .map_err(|error| io::Error::other(error.to_string()))?;
    for (offset, message) in tail.iter().enumerate() {
        let content = serde_json::to_string(&message.content)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let tool_calls = message
            .tool_calls
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|error| io::Error::other(error.to_string()))?;
        stmt.execute(params![
            next_position + offset as i64,
            message.role,
            content,
            tool_calls,
            message.tool_call_id,
            message.reasoning_content,
        ])
        .map_err(|error| io::Error::other(error.to_string()))?;
    }
    drop(stmt);
    conn.execute(
        "UPDATE context_snapshot
         SET source_message_id = ?1,
             snapshot_revision = ?2
         WHERE singleton = 1",
        params![latest, next_snapshot_revision],
    )
    .map_err(|error| io::Error::other(error.to_string()))?;
    Ok(())
}
pub(in crate::ai) fn read_context_history_sqlite(
    path: &Path,
    projection_fingerprint: &str,
) -> io::Result<ContextHistory> {
    with_cached_read_conn(path, Duration::from_secs(2), |conn| {
        read_context_history_on_conn(conn, projection_fingerprint)
    })
}

/// Return `true` only when persisted-size upper bounds prove that rebuilding the
/// context projection cannot trigger automatic compaction.
///
/// For image-free content, stored JSON is at least as large as the billable
/// decoded fields, and counting every `user` row includes runtime-synthetic
/// users. Images use a nominal in-memory charge that raw JSON cannot safely
/// upper-bound, so any potential image marker forces the exact path. Guidance
/// filtering and persisted-message sanitization can only remove or shrink
/// the billable values. Rows with runtime metadata or rendered summary sources
/// use the exact Rust billing helper because their request-visible fields differ
/// from the stored JSON. Raw tool state may overstate the projection when a
/// tool batch has no matching result or its reasoning is deferred. Rebill the
/// canonical tail when its tool state can change the preflight decision.
pub(in crate::ai) fn context_projection_within_compaction_limits_sqlite(
    path: &Path,
    projection_fingerprint: &str,
    history_max_chars: usize,
    max_user_turns: usize,
    max_compressed_tool_evidence_chars: usize,
) -> io::Result<bool> {
    with_cached_read_conn(path, Duration::from_secs(2), |conn| {
        init_history_schema(conn)?;
        let tx = conn
            .transaction()
            .map_err(|error| io::Error::other(error.to_string()))?;
        let canonical_generation = history_generation(&tx)?;
        let snapshot_source = tx
            .query_row(
                "SELECT source_message_id, source_generation, projection_fingerprint
                 FROM context_snapshot WHERE singleton = 1",
                [],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()
            .map_err(|error| io::Error::other(error.to_string()))?
            .filter(|(_, generation, fingerprint)| {
                *generation == canonical_generation && fingerprint == projection_fingerprint
            })
            .map(|(source_message_id, _, _)| source_message_id);
        let after_id = snapshot_source.unwrap_or(0);
        // Canonical assistant answers retain encrypted replay and runtime
        // provenance for request replay; the outer query excludes all persisted
        // reasoning replay from the history size budget.
        let visibility_sql = canonical_projection_visibility_sql("?10", "?11", "?12");
        let canonical_tail_sql = format!(
            "SELECT role, content, tool_calls,
                    CASE WHEN role = 'assistant'
                             AND (tool_calls IS NULL OR tool_calls = '[]')
                             AND reasoning_content <> ?5
                             AND substr(reasoning_content, 1, length(?6)) <> ?6
                         THEN NULL ELSE reasoning_content END AS reasoning_content,
                    1 AS is_canonical
             FROM messages WHERE id > ?3 AND {visibility_sql}"
        );
        let projection_sql = if snapshot_source.is_some() {
            format!(
                "SELECT role, content, tool_calls, reasoning_content, 0 AS is_canonical FROM context_messages
                 UNION ALL {canonical_tail_sql}"
            )
        } else {
            canonical_tail_sql
        };
        let sql = format!(
            "SELECT
                 COALESCE(SUM(CASE WHEN role = 'user' THEN 1 ELSE 0 END), 0),
                 COALESCE(SUM(stored_message_chars), 0),
                 COALESCE(SUM(CASE
                     WHEN role = ?1 AND instr(content, ?2) > 0 THEN
                         length(content)
                         + COALESCE(length(tool_calls), 0)
                         + COALESCE(length(reasoning_content), 0)
                     ELSE 0
                 END), 0),
                 COALESCE(SUM(CASE
                     WHEN instr(content, 'data:image/') > 0
                         OR instr(content, '\"image_url\"') > 0
                         OR (
                             instr(content, '\"reference\"') > 0
                             AND instr(content, '\"image\"') > 0
                         )
                     THEN 1
                     ELSE 0
                 END), 0),
                 COALESCE(SUM(stored_message_chars) FILTER (WHERE is_canonical), 0),
                 COALESCE(SUM(COALESCE(length(tool_calls), 0) + billed_reasoning_chars)
                     FILTER (WHERE is_canonical AND role = 'assistant'
                             AND tool_calls IS NOT NULL AND tool_calls <> '[]'), 0)
             FROM (
                 SELECT *, CASE
                         WHEN instr(reasoning_content, 'runtime-origin:') = 1
                              OR ((role = 'system' OR role = ?1)
                                  AND instr(content, ?9) > 0)
                         THEN 0
                         ELSE length(content) + COALESCE(length(tool_calls), 0)
                              + billed_reasoning_chars
                     END AS stored_message_chars
                 FROM (
                     SELECT *, CASE WHEN role = 'assistant'
                                         AND (substr(reasoning_content, 1, length(?4)) = ?4
                                              OR substr(reasoning_content, 1, length(?6)) = ?6
                                              OR substr(reasoning_content, 1, length(?7)) = ?7
                                              OR substr(reasoning_content, 1, length(?8)) = ?8)
                                    THEN 0 ELSE COALESCE(length(reasoning_content), 0) END
                               AS billed_reasoning_chars
                     FROM ({projection_sql})
                 )
             )"
        );
        let projection_params = params![
            ROLE_INTERNAL_NOTE,
            COMPRESSED_TOOL_EVIDENCE_MARKER,
            after_id,
            PERSISTED_ANSWER_REASONING_REPLAY_PREFIX,
            RUNTIME_DERIVED_ASSISTANT_ORIGIN,
            PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX,
            PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX,
            PERSISTED_REASONING_REPLAY_PREFIX,
            INCREMENTAL_SUMMARY_PREFIX,
            PROXY_TRANSCRIPT_ORIGIN,
            PROXY_SIDE_NOTE_ORIGIN,
            PROXY_INPUT_IMAGES_ORIGIN,
        ];
        let (
            user_rows,
            mut stored_chars,
            compressed_tool_evidence_chars,
            potential_image_rows,
            mut canonical_chars,
            canonical_tool_state_chars,
        ) = tx
            .query_row(&sql, projection_params, |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            })
            .map_err(|error| io::Error::other(error.to_string()))?;

        // The main query leaves these rows at zero so the existing Rust billing
        // rules can account for cleared metadata, replayed reminders, and summary
        // source locators without duplicating those rules in SQL.
        let special_sql = format!(
            "SELECT role, content, tool_calls, reasoning_content, is_canonical
             FROM ({projection_sql})
             WHERE instr(reasoning_content, 'runtime-origin:') = 1
                OR ((role = 'system' OR role = ?1) AND instr(content, ?9) > 0)"
        );
        let mut special_stmt = tx
            .prepare(&special_sql)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let special_rows = special_stmt
            .query_map(projection_params, |row| {
                let role: String = row.get(0)?;
                let content: String = row.get(1)?;
                let tool_calls: Option<String> = row.get(2)?;
                Ok((
                    Message {
                        role,
                        content: decode_message_content(&content),
                        tool_calls: decode_tool_calls(tool_calls.as_deref()),
                        tool_call_id: None,
                        reasoning_content: row.get(3)?,
                    },
                    row.get::<_, i64>(4)? != 0,
                ))
            })
            .map_err(|error| io::Error::other(error.to_string()))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|error| io::Error::other(error.to_string()))?;
        drop(special_stmt);
        for (message, is_canonical) in special_rows {
            let chars = i64::try_from(compress::message_history_budget_chars(&message))
                .map_err(|error| io::Error::other(error.to_string()))?;
            stored_chars = stored_chars
                .checked_add(chars)
                .ok_or_else(|| io::Error::other("context char accounting overflow"))?;
            if is_canonical {
                canonical_chars = canonical_chars
                    .checked_add(chars)
                    .ok_or_else(|| io::Error::other("canonical char accounting overflow"))?;
            }
        }

        let within =
            |value: i64, limit: usize| usize::try_from(value).is_ok_and(|value| value <= limit);
        if !within(user_rows, max_user_turns)
            || !within(
                compressed_tool_evidence_chars,
                max_compressed_tool_evidence_chars,
            )
            || potential_image_rows != 0
        {
            return Ok(false);
        }
        if history_max_chars == 0 {
            return Ok(true);
        }

        let fits = if within(stored_chars, history_max_chars) {
            true
        } else if canonical_tool_state_chars > 0
            && within(stored_chars - canonical_tool_state_chars, history_max_chars)
        {
            let tail = read_projected_canonical_messages_after_id(&tx, after_id)
                .map_err(|error| io::Error::other(error.to_string()))?;
            let snapshot_chars = stored_chars - canonical_chars;
            usize::try_from(snapshot_chars)
                .ok()
                .and_then(|chars| chars.checked_add(compress::messages_history_budget_chars(&tail)))
                .is_some_and(|chars| chars <= history_max_chars)
        } else {
            false
        };
        tx.commit()
            .map_err(|error| io::Error::other(error.to_string()))?;
        Ok(fits)
    })
}

fn read_context_history_on_conn(
    conn: &mut Connection,
    projection_fingerprint: &str,
) -> io::Result<ContextHistory> {
    init_history_schema(conn)?;
    let tx = conn
        .transaction()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let canonical_generation = history_generation(&tx)?;
    let latest_message_id = tx
        .query_row("SELECT COALESCE(MAX(id), 0) FROM messages", [], |row| {
            row.get::<_, i64>(0)
        })
        .map_err(|error| io::Error::other(error.to_string()))?;
    let snapshot = tx
        .query_row(
            "SELECT source_message_id, source_generation, projection_fingerprint,
                    snapshot_revision, compression_state
             FROM context_snapshot WHERE singleton = 1",
            [],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, Option<String>>(4)?,
                ))
            },
        )
        .optional()
        .map_err(|error| io::Error::other(error.to_string()))?;
    // The epoch belongs to the physical singleton, including a snapshot that
    // the read policy rejects. Generation always comes from canonical metadata.
    let snapshot_revision = snapshot.as_ref().map_or(0, |snapshot| snapshot.3);
    let snapshot_stamp = SnapshotStamp {
        canonical_generation,
        snapshot_revision,
    };
    let snapshot = snapshot.filter(|(_, generation, fingerprint, _, _)| {
        *generation == canonical_generation && fingerprint == projection_fingerprint
    });

    let (mut messages, after_id, mut snapshot_meta) =
        if let Some((source_message_id, _, fingerprint, _, compression_state)) = snapshot {
            let messages = read_messages_with_sql(
                &tx,
                "SELECT role, content, tool_calls, tool_call_id, reasoning_content
                     FROM context_messages ORDER BY position ASC",
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
            let meta = SnapshotReadMeta {
                source_message_id,
                message_count: messages.len(),
                projection_fingerprint: fingerprint,
                compression_state,
                guidance_unchanged: true,
            };
            (messages, source_message_id, Some(meta))
        } else {
            (Vec::new(), 0, None)
        };
    let canonical_tail = read_projected_canonical_messages_after_id(&tx, after_id)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let projected_tail_is_empty = canonical_tail.is_empty();
    messages.extend(canonical_tail);
    tx.commit()
        .map_err(|error| io::Error::other(error.to_string()))?;

    // Apply the turn boundary only after the canonical tail is merged. A new
    // real user in that tail expires guidance from the persisted snapshot.
    let original_len = messages.len();
    let mut guidance = ToolGuidanceFilter::new(&messages);
    messages.retain(|message| guidance.keep(message));
    let guidance_unchanged = messages.len() == original_len;
    if let Some(meta) = snapshot_meta.as_mut() {
        meta.guidance_unchanged = guidance_unchanged;
    }
    // Hidden proxy rows advance the physical watermark without changing the
    // projection. Any visible canonical row makes the tail non-empty and still
    // invalidates the snapshot, including rows appended after hidden rows.
    let snapshot_is_current =
        snapshot_meta.is_some() && projected_tail_is_empty && guidance_unchanged;
    Ok(ContextHistory {
        messages,
        source_message_id: latest_message_id,
        canonical_generation,
        snapshot_revision,
        snapshot_stamp,
        snapshot_meta,
        snapshot_is_current,
    })
}

#[cfg(test)]
#[test]
fn proxy_uploaded_prompt_does_not_count_as_a_native_turn() {
    use super::super::types::user_input_turn_count;

    let mut conn = Connection::open_in_memory().unwrap();
    init_history_schema(&conn).unwrap();
    let binding = format!(
        r#"{PROXY_INPUT_IMAGES_ORIGIN}[{{"name":"shot.png","asset":"attachments/capture/0.png"}}]"#
    );
    conn.execute(
        "INSERT INTO messages (role, content, reasoning_content)
         VALUES ('user', ?1, NULL), ('user', ?2, ?3)",
        params![
            serde_json::json!("native question").to_string(),
            serde_json::json!("Review [[image:shot.png]]").to_string(),
            binding,
        ],
    )
    .unwrap();

    let history = read_context_history_on_conn(&mut conn, "proxy-uploads").unwrap();
    assert_eq!(user_input_turn_count(&history.messages), 1);
    assert_eq!(history.messages.len(), 1);
    assert_eq!(history.messages[0].content, "native question");
}

/// Atomically replace the rebuildable context snapshot. If canonical is rewritten (rewind/clear, etc.) after the snapshot was read,
/// the generation changes and the stale result is rejected; an ordinary concurrent append does not change the generation, and its
/// message id is greater than the passed watermark, so a later read merges it back as the tail.
pub(in crate::ai) fn write_context_snapshot_sqlite(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
) -> io::Result<bool> {
    write_context_snapshot_sqlite_with_busy_timeout(
        path,
        messages,
        source_message_id,
        canonical_generation,
        projection_fingerprint,
        Duration::from_secs(5),
    )
}

pub(in crate::ai) fn write_context_snapshot_sqlite_with_busy_timeout(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
    busy_timeout: Duration,
) -> io::Result<bool> {
    write_context_snapshot_sqlite_with_revision(
        path,
        messages,
        source_message_id,
        canonical_generation,
        projection_fingerprint,
        None,
        None,
        busy_timeout,
    )
    .map(|stamp| stamp.is_some())
}

/// Replace a snapshot only when it is still the snapshot the caller read.
/// Competing snapshot mutations advance this revision, so stale mechanical work
/// cannot overwrite a newer LLM summary. A plain canonical tail remains
/// mergeable; extending a current snapshot through that tail also advances the
/// revision and conservatively rejects work based on the older snapshot.
pub(in crate::ai) fn write_context_snapshot_sqlite_if_revision(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
    expected_snapshot_revision: i64,
    busy_timeout: Duration,
) -> io::Result<bool> {
    write_context_snapshot_sqlite_if_stamp(
        path,
        messages,
        source_message_id,
        projection_fingerprint,
        SnapshotStamp {
            canonical_generation,
            snapshot_revision: expected_snapshot_revision,
        },
        None,
        busy_timeout,
    )
    .map(|stamp| stamp.is_some())
}

/// Atomically persist a projection and its compression certificate if both
/// canonical lineage and physical snapshot epoch still match the read stamp.
pub(in crate::ai) fn write_context_snapshot_sqlite_if_stamp(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    projection_fingerprint: &str,
    expected: SnapshotStamp,
    compression_state: Option<&str>,
    busy_timeout: Duration,
) -> io::Result<Option<SnapshotStamp>> {
    write_context_snapshot_sqlite_with_revision(
        path,
        messages,
        source_message_id,
        expected.canonical_generation,
        projection_fingerprint,
        Some(expected.snapshot_revision),
        compression_state,
        busy_timeout,
    )
}

fn write_context_snapshot_sqlite_with_revision(
    path: &Path,
    messages: &[Message],
    source_message_id: i64,
    canonical_generation: i64,
    projection_fingerprint: &str,
    expected_snapshot_revision: Option<i64>,
    compression_state: Option<&str>,
    busy_timeout: Duration,
) -> io::Result<Option<SnapshotStamp>> {
    let deadline = Instant::now() + busy_timeout;
    with_session_state_lock_until(path, deadline, || {
        let remaining = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_millis(1));
        let mut conn = open_history_db_with_busy_timeout(path, remaining)?;
        init_history_schema(&conn)?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|error| sqlite_error(path, "begin context snapshot transaction", error))?;
        if history_generation(&tx)? != canonical_generation {
            return Ok(None);
        }
        let current_snapshot_revision = tx
            .query_row(
                "SELECT snapshot_revision FROM context_snapshot WHERE singleton = 1",
                [],
                |row| row.get::<_, i64>(0),
            )
            .optional()
            .map_err(|error| sqlite_error(path, "read context snapshot revision", error))?
            .unwrap_or(0);
        if expected_snapshot_revision.is_some_and(|expected| expected != current_snapshot_revision)
        {
            return Ok(None);
        }
        let stamp = SnapshotStamp {
            canonical_generation,
            snapshot_revision: current_snapshot_revision
                .checked_add(1)
                .ok_or_else(|| io::Error::other("context snapshot revision overflow"))?,
        };

        archive_context_snapshot(&tx, path)?;
        prune_context_snapshot_history(&tx, path)?;
        tx.execute("DELETE FROM context_messages", [])
            .map_err(|error| sqlite_error(path, "clear context_messages", error))?;
        let guidance_unchanged = insert_context_messages(&tx, path, messages)?;
        let compression_state = compression_state.filter(|_| guidance_unchanged);
        tx.execute(
            "INSERT INTO context_snapshot
                (singleton, source_message_id, source_generation, projection_fingerprint,
                 snapshot_revision, compression_state)
             VALUES (1, ?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(singleton) DO UPDATE SET
                source_message_id = excluded.source_message_id,
                source_generation = excluded.source_generation,
                projection_fingerprint = excluded.projection_fingerprint,
                snapshot_revision = excluded.snapshot_revision,
                compression_state = excluded.compression_state",
            params![
                source_message_id,
                canonical_generation,
                projection_fingerprint,
                stamp.snapshot_revision,
                compression_state,
            ],
        )
        .map_err(|error| sqlite_error(path, "upsert context_snapshot", error))?;
        bump_history_revision(&tx)?;
        tx.commit()
            .map_err(|error| sqlite_error(path, "commit context snapshot transaction", error))?;
        Ok(Some(stamp))
    })
}

/// Number of replaced snapshots kept as rewind fallbacks.
///
/// Each entry holds one projection: the compressed prefix plus whatever raw
/// tail a retained rewind appended, stored as one gzip payload so a fallback
/// keeps a single compressed copy instead of every projection row. The ring is
/// therefore bounded in entries rather than bytes.
const CONTEXT_SNAPSHOT_HISTORY_KEEP: usize = 8;

/// Move the snapshot being replaced into the bounded rewind ring.
///
/// A rewind that cuts before the newest snapshot's watermark cannot reuse it,
/// but an older projection whose watermark still survives can serve as the
/// prefix. Keeping several turn boundaries lets consecutive rewinds stay fast
/// instead of recompressing the whole canonical history.
fn archive_context_snapshot(conn: &Connection, path: &Path) -> io::Result<()> {
    let current: Option<(i64, i64, String)> = conn
        .query_row(
            "SELECT source_message_id, source_generation, projection_fingerprint
             FROM context_snapshot WHERE singleton = 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|error| sqlite_error(path, "read context_snapshot", error))?;
    let Some((source_message_id, source_generation, fingerprint)) = current else {
        return Ok(());
    };
    if source_generation != history_generation(conn)? {
        // A canonical rewrite already invalidated the projection; it cannot
        // prove coverage of any surviving prefix, and neither can older rows.
        conn.execute("DELETE FROM context_snapshot_history", [])
            .map_err(|error| sqlite_error(path, "clear context_snapshot_history", error))?;
        return Ok(());
    }
    // The ring keeps increasingly covered prefixes; repeated or older watermarks
    // do not add an earlier rewind boundary.
    // A row without a payload cannot be promoted (for example one written by a
    // build that predates payloads); drop it first so it neither blocks a new
    // archive nor takes a ring slot.
    conn.execute(
        "DELETE FROM context_snapshot_history WHERE payload IS NULL",
        [],
    )
    .map_err(|error| sqlite_error(path, "drop unpromotable ring entries", error))?;
    let newest = conn
        .query_row(
            "SELECT source_message_id FROM context_snapshot_history
             ORDER BY source_message_id DESC LIMIT 1",
            [],
            |row| row.get::<_, i64>(0),
        )
        .optional()
        .map_err(|error| sqlite_error(path, "read context_snapshot_history", error))?;
    if newest.is_some_and(|watermark| watermark >= source_message_id) {
        return Ok(());
    }
    let payload = encode_context_history_payload(&read_archived_context_messages(conn, path)?)?;
    conn.execute(
        "INSERT INTO context_snapshot_history
            (source_message_id, projection_fingerprint, payload)
         VALUES (?1, ?2, ?3)",
        params![source_message_id, fingerprint, payload],
    )
    .map_err(|error| sqlite_error(path, "save context_snapshot_history", error))?;
    Ok(())
}

/// Drop the oldest archived projections beyond the rewind ring.
fn prune_context_snapshot_history(conn: &Connection, path: &Path) -> io::Result<()> {
    conn.execute(
        "DELETE FROM context_snapshot_history
         WHERE snapshot_id IN (
            SELECT snapshot_id FROM context_snapshot_history
            ORDER BY source_message_id DESC, snapshot_id DESC
            LIMIT -1 OFFSET ?1
         )",
        [CONTEXT_SNAPSHOT_HISTORY_KEEP as i64],
    )
    .map_err(|error| sqlite_error(path, "prune context_snapshot_history", error))?;
    Ok(())
}

/// One row of a context projection, kept in exactly the strings
/// `context_messages` stores so promotion never re-encodes message JSON.
#[derive(serde::Deserialize, serde::Serialize)]
struct ArchivedContextMessage {
    position: i64,
    role: String,
    content: String,
    tool_calls: Option<String>,
    tool_call_id: Option<String>,
    reasoning_content: Option<String>,
}

/// Read the current projection in the form archived into a ring entry.
fn read_archived_context_messages(
    conn: &Connection,
    path: &Path,
) -> io::Result<Vec<ArchivedContextMessage>> {
    let mut stmt = conn
        .prepare(
            "SELECT position, role, content, tool_calls, tool_call_id, reasoning_content
             FROM context_messages ORDER BY position ASC",
        )
        .map_err(|error| sqlite_error(path, "read context_messages for archive", error))?;
    let rows = stmt
        .query_map([], |row| {
            Ok(ArchivedContextMessage {
                position: row.get(0)?,
                role: row.get(1)?,
                content: row.get(2)?,
                tool_calls: row.get(3)?,
                tool_call_id: row.get(4)?,
                reasoning_content: row.get(5)?,
            })
        })
        .map_err(|error| sqlite_error(path, "read context_messages for archive", error))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| sqlite_error(path, "read context_messages for archive", error))
}

/// Serialize one ring entry into a single gzip payload.
///
/// Compress repeated JSON structure within each projection. Rewinds read an
/// entire entry, so one compressed payload fits that access pattern.
fn encode_context_history_payload(messages: &[ArchivedContextMessage]) -> io::Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    // Stream serialization straight into the gzip encoder instead of
    // materializing the full uncompressed JSON first; `to_writer` emits
    // byte-identical JSON to `to_vec` for the same value.
    serde_json::to_writer(&mut encoder, messages).map_err(io::Error::other)?;
    encoder.finish()
}

fn decode_context_history_payload(payload: &[u8]) -> io::Result<Vec<ArchivedContextMessage>> {
    let mut json = Vec::new();
    GzDecoder::new(payload).read_to_end(&mut json)?;
    serde_json::from_slice(&json).map_err(io::Error::other)
}

/// Restore the newest archived projection whose whole source range survives a
/// truncation that keeps rows up to `max_kept_id`.
///
/// Archived projections that cover removed rows can never serve a later rewind
/// and are dropped. The promoted row itself stays in the ring: it still covers
/// only surviving rows and remains eligible for later cutoffs that cover it. Returns whether a
/// projection was restored.
pub(super) fn promote_context_snapshot_from_history(
    conn: &Connection,
    max_kept_id: i64,
    generation: i64,
) -> io::Result<bool> {
    let entry = conn
        .query_row(
            "SELECT snapshot_id, payload FROM context_snapshot_history
             WHERE source_message_id <= ?1 AND payload IS NOT NULL
             ORDER BY source_message_id DESC LIMIT 1",
            [max_kept_id],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?)),
        )
        .optional()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let Some((snapshot_id, payload)) = entry else {
        return Ok(false);
    };
    let messages = decode_context_history_payload(&payload)?;
    conn.execute("DELETE FROM context_messages", [])
        .map_err(|error| io::Error::other(error.to_string()))?;
    {
        let mut stmt = conn
            .prepare(
                "INSERT INTO context_messages
                    (position, role, content, tool_calls, tool_call_id, reasoning_content)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
        for message in &messages {
            stmt.execute(params![
                message.position,
                message.role,
                message.content,
                message.tool_calls,
                message.tool_call_id,
                message.reasoning_content,
            ])
            .map_err(|error| io::Error::other(error.to_string()))?;
        }
    }
    conn.execute(
        "INSERT INTO context_snapshot
            (singleton, source_message_id, source_generation, projection_fingerprint, compression_state)
         SELECT 1, source_message_id, ?2, projection_fingerprint, NULL
         FROM context_snapshot_history WHERE snapshot_id = ?1
         ON CONFLICT(singleton) DO UPDATE SET
            source_message_id = excluded.source_message_id,
            source_generation = excluded.source_generation,
            projection_fingerprint = excluded.projection_fingerprint,
            compression_state = NULL",
        params![snapshot_id, generation],
    )
    .map_err(|error| io::Error::other(error.to_string()))?;
    conn.execute(
        "DELETE FROM context_snapshot_history WHERE source_message_id > ?1",
        [max_kept_id],
    )
    .map_err(|error| io::Error::other(error.to_string()))?;
    Ok(true)
}

/// Returns whether guidance filtering preserved every input message.
fn insert_context_messages(
    conn: &Connection,
    path: &Path,
    messages: &[Message],
) -> io::Result<bool> {
    let mut stmt = conn
        .prepare(
            "INSERT INTO context_messages
                (position, role, content, tool_calls, tool_call_id, reasoning_content)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .map_err(|error| sqlite_error(path, "prepare context_messages insert", error))?;
    let mut guidance = ToolGuidanceFilter::new(messages);
    let mut inserted_count = 0;
    for (position, message) in messages
        .iter()
        .filter(|message| guidance.keep(message))
        .enumerate()
    {
        let content = serde_json::to_string(&message.content)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let tool_calls = message
            .tool_calls
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|error| io::Error::other(error.to_string()))?;
        stmt.execute(params![
            position as i64,
            message.role,
            content,
            tool_calls,
            message.tool_call_id,
            message.reasoning_content,
        ])
        .map_err(|error| {
            sqlite_error(
                path,
                &format!("insert context_messages row {position}"),
                error,
            )
        })?;
        inserted_count += 1;
    }
    Ok(inserted_count == messages.len())
}
pub(in crate::ai) fn build_message_arr_sqlite(
    history_count: usize,
    history_file: &Path,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    let conn = match open_history_db(history_file) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err.into()),
    };
    init_history_schema(&conn)?;

    let Some(limit) = i64::try_from(history_count).ok() else {
        return Ok(read_messages_with_sql(
            &conn,
            "SELECT role, content, tool_calls, tool_call_id, reasoning_content
             FROM messages
             ORDER BY id ASC",
        )?);
    };
    let mut messages = read_messages_with_sql_params(
        &conn,
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content
         FROM messages
         ORDER BY id DESC
         LIMIT ?1",
        params![limit],
    )?;
    messages.reverse();
    Ok(messages)
}

pub(in crate::ai) fn read_recent_messages_sqlite(
    history_file: &Path,
    limit: usize,
) -> Result<Vec<Message>, Box<dyn std::error::Error>> {
    if limit == 0 {
        return Ok(Vec::new());
    }

    let conn = match open_history_db(history_file) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err.into()),
    };
    init_history_schema(&conn)?;

    let mut stmt = conn.prepare(
        "SELECT role, content, tool_calls, tool_call_id, reasoning_content
         FROM messages
         ORDER BY id DESC
         LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![limit as i64], |row| {
        let role: String = row.get(0)?;
        let content: String = row.get(1)?;
        let tool_calls: Option<String> = row.get(2)?;
        let tool_call_id: Option<String> = row.get(3)?;
        let reasoning_content: Option<String> = row.get(4)?;
        Ok(Message {
            role,
            content: decode_message_content(&content),
            tool_calls: decode_tool_calls(tool_calls.as_deref()),
            tool_call_id,
            reasoning_content,
        })
    })?;

    let mut messages = Vec::new();
    for row in rows {
        messages.push(row?);
    }
    Ok(messages)
}

pub(in crate::ai) fn read_recent_turn_window_sqlite(
    history_file: &Path,
    keep_last_user_turns: usize,
) -> Result<RecentTurnWindow, Box<dyn std::error::Error>> {
    let conn = match open_history_db(history_file) {
        Ok(c) => c,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Ok(RecentTurnWindow {
                messages: Vec::new(),
                start_message_id: None,
                has_older_messages: false,
            });
        }
        Err(err) => return Err(err.into()),
    };
    init_history_schema(&conn)?;

    if keep_last_user_turns == 0 {
        let messages = read_messages_with_sql(
            &conn,
            "SELECT role, content, tool_calls, tool_call_id, reasoning_content
             FROM messages
             ORDER BY id ASC",
        )?;
        return Ok(RecentTurnWindow {
            messages,
            start_message_id: None,
            has_older_messages: false,
        });
    }

    let threshold_user_id: Option<i64> = conn
        .query_row(
            "SELECT id FROM messages
             WHERE role='user'
             ORDER BY id DESC
             LIMIT 1 OFFSET ?1",
            params![keep_last_user_turns.saturating_sub(1) as i64],
            |row| row.get(0),
        )
        .optional()?;

    let Some(start_message_id) = threshold_user_id else {
        let messages = read_messages_with_sql(
            &conn,
            "SELECT role, content, tool_calls, tool_call_id, reasoning_content
             FROM messages
             ORDER BY id ASC",
        )?;
        return Ok(RecentTurnWindow {
            messages,
            start_message_id: None,
            has_older_messages: false,
        });
    };

    let has_older_messages = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM messages WHERE id < ?1 LIMIT 1)",
            params![start_message_id],
            |row| row.get::<_, i64>(0),
        )
        .unwrap_or(0)
        != 0;

    let messages = read_messages_since_id(&conn, start_message_id)?;
    Ok(RecentTurnWindow {
        messages,
        start_message_id: Some(start_message_id),
        has_older_messages,
    })
}
