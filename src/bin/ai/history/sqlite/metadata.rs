use std::{
    io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use rusqlite::{Connection, OptionalExtension, Transaction};
use rust_tools::commonw::FastMap;

use crate::ai::tools::task_tools::BackendId;

use super::super::compress::value_to_string;
use super::super::sessions::{SessionServeConfig, SessionServeProxy};
use super::super::sessions::is_preserved_content_message;
use super::super::types::PROXY_SIDE_NOTE_ORIGIN;
use super::connection::{
    open_history_db, open_history_db_read_only, open_history_db_with_busy_timeout,
};
use aios_kernel::flock::{with_session_state_lock, with_session_state_lock_until};
use super::migrations::init_history_schema;
use super::revision::{
    bump_history_revision_without_activity, read_i64_meta_from_conn, touch_session_activity,
};
use super::store::{
    SessionListMetadata, decode_message_content, decode_tool_calls, discard_proxy_delivery,
};
use super::{
    LAST_ACTIVITY_META_KEY, SESSION_ARCHIVED_META_KEY, SESSION_CWD_META_KEY,
    SESSION_DEFAULT_SKILLS_META_KEY, SESSION_MARK_MESSAGE_META_KEY, SESSION_MARKED_META_KEY,
    SESSION_SERVE_AGENT_META_KEY, SESSION_SERVE_EFFORT_META_KEY, SESSION_SERVE_MODEL_META_KEY,
    SESSION_SUBAGENT_BACKEND_META_KEY, SESSION_SUBAGENT_KERNEL_MODEL_META_KEY,
    SESSION_SUBAGENT_MODEL_META_KEY, SESSION_SUBAGENT_WORKER_MODELS_META_KEY,
    SESSION_WRITE_ROOTS_META_KEY,
};

const SESSION_SERVE_PROXY_META_KEY: &str = "session_serve_proxy";
const TASK_SANDBOX_RECORD_TIMEOUT: Duration = Duration::from_secs(5);

pub(in crate::ai) fn read_first_user_prompt_sqlite(path: &Path) -> io::Result<Option<String>> {
    let conn = open_history_db(path)?;
    read_first_user_prompt_from_conn(&conn)
}

fn read_first_user_prompt_from_conn(conn: &Connection) -> io::Result<Option<String>> {
    // Older caches could record a side note if it was the first user row.
    let meta: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key='first_user_prompt' AND (
                SELECT substr(COALESCE(reasoning_content, ''), 1, length(?1))
                FROM messages WHERE role='user' ORDER BY id ASC LIMIT 1
             ) <> ?1 LIMIT 1",
            [PROXY_SIDE_NOTE_ORIGIN],
            |row| row.get(0),
        )
        .optional()
        .unwrap_or(None);
    if meta
        .as_deref()
        .is_some_and(|prompt| !is_preserved_content_message(prompt))
    {
        return Ok(meta);
    }

    // The cached first message may be an image/text archival protocol message. Collect opening user text beyond those pointers,
    // so an existing session is not wrongly shown as `new session` after the internal protocol messages are filtered out.
    let mut stmt = conn
        .prepare(
            "SELECT content FROM messages WHERE role='user'
             AND substr(COALESCE(reasoning_content, ''), 1, length(?1)) <> ?1
             ORDER BY id ASC",
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    let rows = stmt
        .query_map([PROXY_SIDE_NOTE_ORIGIN], |row| row.get::<_, String>(0))
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut prompts = Vec::with_capacity(3);
    for raw in rows {
        let raw = raw.map_err(|e| io::Error::other(e.to_string()))?;
        let prompt = value_to_string(&decode_message_content(&raw));
        if !is_preserved_content_message(&prompt) {
            prompts.push(prompt);
            if prompts.len() == 3 {
                break;
            }
        }
    }
    Ok((!prompts.is_empty()).then(|| prompts.join("\n---\n")))
}

/// Display text for the opening canonical user message and first following
/// assistant reply, plus the user's canonical message index. Initial user
/// selection skips runtime-synthetic users and archive stubs; after selection,
/// any later user row ends the search. Assistant rows with nonempty decoded
/// tool calls are skipped.
/// Compression never rewrites the canonical table, so this stays exact however
/// long the session grows.
pub(in crate::ai) fn read_session_origin_sqlite(
    path: &Path,
) -> io::Result<Option<(usize, String, Option<String>)>> {
    use super::super::types::is_runtime_synthetic_user_message;
    let conn = open_history_db_read_only(path)?;
    let mut stmt = conn
        .prepare(
            "SELECT role, content, tool_calls, reasoning_content FROM messages ORDER BY id ASC",
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut rows = stmt
        .query([])
        .map_err(|e| io::Error::other(e.to_string()))?;
    let mut origin: Option<(usize, String)> = None;
    let mut index = 0usize;
    while let Some(row) = rows.next().map_err(|e| io::Error::other(e.to_string()))? {
        let role: String = row.get(0).map_err(|e| io::Error::other(e.to_string()))?;
        let raw: String = row.get(1).map_err(|e| io::Error::other(e.to_string()))?;
        let tool_calls: Option<String> = row.get(2).map_err(|e| io::Error::other(e.to_string()))?;
        let reasoning: Option<String> = row.get(3).map_err(|e| io::Error::other(e.to_string()))?;
        let position = index;
        index += 1;
        let text = value_to_string(&decode_message_content(&raw));
        match (&origin, role.as_str()) {
            (None, "user") => {
                let message = super::super::types::Message {
                    role,
                    content: serde_json::Value::Null,
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: reasoning,
                };
                if !is_runtime_synthetic_user_message(&message)
                    && !is_preserved_content_message(&text)
                    && !text.trim().is_empty()
                {
                    origin = Some((position, text));
                }
            }
            (Some(_), "user") => {
                // The opening turn ended without a text reply.
                let (position, prompt) = origin.take().expect("origin is set");
                return Ok(Some((position, prompt, None)));
            }
            (Some(_), "assistant")
                if decode_tool_calls(tool_calls.as_deref())
                    .is_none_or(|calls| calls.is_empty())
                    && !text.trim().is_empty() =>
            {
                let (position, prompt) = origin.take().expect("origin is set");
                return Ok(Some((position, prompt, Some(text))));
            }
            _ => {}
        }
    }
    Ok(origin.map(|(position, prompt)| (position, prompt, None)))
}

/// Read the session title (stored in the meta table under key='session_title').
pub(in crate::ai) fn read_session_title_sqlite(path: &Path) -> io::Result<Option<String>> {
    let conn = open_history_db(path)?;
    Ok(read_session_title_from_conn(&conn))
}

fn read_session_title_from_conn(conn: &Connection) -> Option<String> {
    let title: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key='session_title' LIMIT 1",
            [],
            |row| row.get(0),
        )
        .optional()
        .unwrap_or(None);
    title.filter(|title| !title.trim().is_empty())
}

/// When an older session has not written an explicit activity time, use the creation time of the last canonical message
/// as the activity time. `messages.created_at` is in Unix seconds; the list interface uniformly returns milliseconds.
fn read_latest_message_activity_unix_ms(conn: &Connection) -> Option<i64> {
    conn.query_row("SELECT MAX(created_at) FROM messages", [], |row| {
        row.get::<_, Option<i64>>(0)
    })
    .ok()
    .flatten()
    .and_then(|seconds| seconds.checked_mul(1_000))
}

/// Read the title, first user request, and activity time for the `/ss` list in a single read-only connection.
///
/// Queries fall back independently, so missing or old-format fields do not block
/// the remaining list metadata.
pub(in crate::ai) fn read_session_list_metadata_sqlite(
    path: &Path,
) -> io::Result<SessionListMetadata> {
    let conn = open_history_db_read_only(path)?;
    Ok(SessionListMetadata {
        first_user_prompt: read_first_user_prompt_from_conn(&conn).unwrap_or(None),
        session_title: read_session_title_from_conn(&conn),
        last_activity_unix_ms: read_i64_meta_from_conn(&conn, LAST_ACTIVITY_META_KEY)
            .or_else(|| read_latest_message_activity_unix_ms(&conn)),
        history_revision: read_i64_meta_from_conn(&conn, "history_revision").unwrap_or(0),
        cwd: read_meta_optional(&conn, SESSION_CWD_META_KEY).map(PathBuf::from),
        marked: read_session_marked_from_conn(&conn),
        archived: read_session_archived_from_conn(&conn),
    })
}

/// Read the session "important" mark stored under meta key `session_marked`.
/// Missing or unparsable values are treated as unmarked (no session is important
/// by default).
fn read_session_marked_from_conn(conn: &Connection) -> bool {
    conn.query_row(
        "SELECT value FROM meta WHERE key='session_marked' LIMIT 1",
        [],
        |row| row.get::<_, String>(0),
    )
    .optional()
    .unwrap_or(None)
    .is_some_and(|value| value == "1")
}

/// Read the session "important" mark (`/mark`).
pub(in crate::ai) fn read_session_marked_sqlite(path: &Path) -> io::Result<bool> {
    let conn = open_history_db_read_only(path)?;
    Ok(read_session_marked_from_conn(&conn))
}

/// Read the formal-archive flag stored under meta key `session_archived`.
/// Missing or unparsable values are treated as active (no session is
/// archived by default, so old databases keep working unchanged).
fn read_session_archived_from_conn(conn: &Connection) -> bool {
    conn.query_row(
        "SELECT value FROM meta WHERE key='session_archived' LIMIT 1",
        [],
        |row| row.get::<_, String>(0),
    )
    .optional()
    .unwrap_or(None)
    .is_some_and(|value| value == "1")
}

/// Read the formal-archive flag (`/archive`).
pub(in crate::ai) fn read_session_archived_sqlite(path: &Path) -> io::Result<bool> {
    let conn = open_history_db_read_only(path)?;
    Ok(read_session_archived_from_conn(&conn))
}

/// Persist the formal-archive flag in one lock + one transaction.
/// It refreshes the session activity clock, so an
/// archive racing a prune confirmation is caught by prune's unchanged
/// check instead of deleting a just-archived session.
pub(in crate::ai) fn write_session_archived_sqlite(path: &Path, archived: bool) -> io::Result<()> {
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn
            .transaction()
            .map_err(|e| io::Error::other(e.to_string()))?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES (?1, ?2, unixepoch())",
            rusqlite::params![SESSION_ARCHIVED_META_KEY, if archived { "1" } else { "0" }],
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
        touch_session_activity(&tx)?;
        tx.commit().map_err(|e| io::Error::other(e.to_string()))
    })
}

pub(in crate::ai) fn read_session_serve_proxy_sqlite(
    path: &Path,
) -> io::Result<Option<SessionServeProxy>> {
    read_serve_proxy(&open_history_db_read_only(path)?)
}

fn read_serve_proxy(conn: &Connection) -> io::Result<Option<SessionServeProxy>> {
    read_meta_optional(conn, SESSION_SERVE_PROXY_META_KEY)
        .map(|value| serde_json::from_str(&value).map_err(io::Error::other))
        .transpose()
}

pub(super) fn invalidate_serve_proxy_thread(
    tx: &Transaction<'_>,
    keep_mode: bool,
) -> io::Result<()> {
    let sql = if keep_mode {
        "UPDATE meta SET value = json_remove(value, '$.thread_id', '$.thread_sandbox') WHERE key=?1"
    } else {
        "DELETE FROM meta WHERE key=?1"
    };
    tx.execute(sql, [SESSION_SERVE_PROXY_META_KEY])
        .map_err(io::Error::other)?;
    discard_proxy_delivery(tx)
}

pub(in crate::ai) fn write_session_serve_proxy_sqlite(
    path: &Path,
    proxy: Option<&SessionServeProxy>,
) -> io::Result<()> {
    let value = proxy
        .map(serde_json::to_string)
        .transpose()
        .map_err(io::Error::other)?;
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn.transaction().map_err(io::Error::other)?;
        if let Some(value) = value {
            if proxy.is_some_and(|proxy| proxy.thread_id.is_none()) {
                discard_proxy_delivery(&tx)?;
            }
            tx.execute(
                "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES (?1, ?2, unixepoch())",
                rusqlite::params![SESSION_SERVE_PROXY_META_KEY, value],
            )
            .map_err(io::Error::other)?;
        } else {
            invalidate_serve_proxy_thread(&tx, false)?;
        }
        tx.commit().map_err(io::Error::other)
    })
}

pub(in crate::ai) fn read_traecli_task_sandbox(
    path: &Path,
    thread_id: &str,
    team_only: bool,
) -> io::Result<Option<String>> {
    read_task_sandbox_value(path, BackendId::TRAECLI, thread_id, team_only)
}

pub(in crate::ai) fn write_traecli_task_sandbox(
    path: &Path,
    thread_id: &str,
    sandbox: &str,
    team: bool,
) -> io::Result<()> {
    write_task_sandbox_value(path, BackendId::TRAECLI, thread_id, sandbox, team)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub(in crate::ai) struct CodexTaskLaunch {
    pub sandbox: String,
    pub cwd: PathBuf,
    pub private_cwd: bool,
}

pub(in crate::ai) fn read_codex_task_launch(
    path: &Path,
    thread_id: &str,
    team_only: bool,
) -> io::Result<Option<CodexTaskLaunch>> {
    read_task_sandbox_value(path, BackendId::CODEX, thread_id, team_only)?
        .map(|record| serde_json::from_str(&record).map_err(io::Error::other))
        .transpose()
}

pub(in crate::ai) fn write_codex_task_launch(
    path: &Path,
    thread_id: &str,
    launch: &CodexTaskLaunch,
    team: bool,
) -> io::Result<()> {
    let value = serde_json::to_string(launch).map_err(io::Error::other)?;
    write_task_sandbox_value(path, BackendId::CODEX, thread_id, &value, team)
}

fn task_sandbox_key(backend: BackendId, thread_id: &str, team: bool) -> String {
    let scope = if team { "agent_team" } else { "task" };
    format!(
        "{scope}_{}_sandbox:{}",
        backend.as_str(),
        thread_id.to_ascii_lowercase()
    )
}

fn read_task_sandbox_value(
    path: &Path,
    backend: BackendId,
    thread_id: &str,
    team_only: bool,
) -> io::Result<Option<String>> {
    if !path.try_exists()? {
        return Ok(None);
    }
    read_task_sandbox_value_from_conn(
        &open_history_db_read_only(path)?,
        backend,
        thread_id,
        team_only,
    )
}

fn read_task_sandbox_value_from_conn(
    conn: &Connection,
    backend: BackendId,
    thread_id: &str,
    team_only: bool,
) -> io::Result<Option<String>> {
    // The team key takes precedence even in ordinary mode. Case-insensitive
    // lookup also covers older team records written with mixed-case UUIDs.
    for team in [true, false] {
        let key = task_sandbox_key(backend, thread_id, team);
        let value = conn
            .query_row(
                "SELECT value FROM meta WHERE key=?1 COLLATE NOCASE ORDER BY key=?1 DESC LIMIT 1",
                [&key],
                |row| row.get(0),
            )
            .optional()
            .map_err(io::Error::other)?;
        if value.is_some() || team_only {
            return Ok(value);
        }
    }
    Ok(None)
}

fn write_task_sandbox_value(
    path: &Path,
    backend: BackendId,
    thread_id: &str,
    sandbox: &str,
    team: bool,
) -> io::Result<()> {
    let key = task_sandbox_key(backend, thread_id, team);
    let deadline = Instant::now() + TASK_SANDBOX_RECORD_TIMEOUT;
    let remaining = || {
        deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "sandbox record write timed out"))
    };
    with_session_state_lock_until(path, deadline, || {
        let conn = open_history_db_with_busy_timeout(path, remaining()?)?;
        conn.busy_timeout(remaining()?).map_err(io::Error::other)?;
        init_history_schema(&conn)?;
        conn.busy_timeout(remaining()?).map_err(io::Error::other)?;
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES (?1, ?2, unixepoch())",
            rusqlite::params![key, sandbox],
        )
        .map(|_| ())
        .map_err(io::Error::other)
    })
}

/// Message part of an atomic mark write (`/mark` / `/unmark`): `Keep` leaves an
/// existing mark message untouched (bare `/mark`), `Set` upserts it
/// (`/mark <message>`), `Clear` removes it (`/unmark`).
pub(in crate::ai) enum MarkMessageUpdate<'a> {
    Keep,
    Set(&'a str),
    Clear,
}

/// Atomically persist the session "important" mark flag and its optional mark message in
/// one lock + one transaction. `/mark`/`/unmark` must never persist a half state:
/// committing the flag and the message in separate transactions would let a crash
/// between the two commits (or a concurrent command interleaving between them)
/// leave "marked without message" or "unmarked with a stale message" behind.
/// Fork and import copy both meta keys with the SQLite file; clear-history removes them.
pub(in crate::ai) fn write_session_mark_sqlite(
    path: &Path,
    marked: bool,
    message: MarkMessageUpdate<'_>,
) -> io::Result<()> {
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn
            .transaction()
            .map_err(|e| io::Error::other(e.to_string()))?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES (?1, ?2, unixepoch())",
            rusqlite::params![SESSION_MARKED_META_KEY, if marked { "1" } else { "0" }],
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
        match message {
            MarkMessageUpdate::Keep => {}
            MarkMessageUpdate::Set(text) => {
                // Blank input is treated as Keep: "Set" never deletes data.
                let text = text.trim();
                if !text.is_empty() {
                    tx.execute(
                        "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES (?1, ?2, unixepoch())",
                        rusqlite::params![SESSION_MARK_MESSAGE_META_KEY, text],
                    )
                    .map_err(|e| io::Error::other(e.to_string()))?;
                }
            }
            MarkMessageUpdate::Clear => {
                tx.execute(
                    "DELETE FROM meta WHERE key=?1",
                    rusqlite::params![SESSION_MARK_MESSAGE_META_KEY],
                )
                .map_err(|e| io::Error::other(e.to_string()))?;
            }
        }
        // A mark changes session state, not recency. Advance the revision so
        // prune's unchanged check observes concurrent mark updates.
        bump_history_revision_without_activity(&tx)?;
        tx.commit().map_err(|e| io::Error::other(e.to_string()))
    })
}

/// Read the `/mark` message stored under meta key `session_mark_message`.
/// Missing or blank values are reported as `None`.
pub(in crate::ai) fn read_session_mark_message_sqlite(path: &Path) -> io::Result<Option<String>> {
    let conn = open_history_db_read_only(path)?;
    let message: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key='session_mark_message' LIMIT 1",
            [],
            |row| row.get(0),
        )
        .optional()
        .unwrap_or(None);
    Ok(message.filter(|message| !message.trim().is_empty()))
}

/// Read the session title's origin (`model`, `user`, or `fallback`); when missing, the caller treats it as legacy data.
pub(in crate::ai) fn read_session_title_origin_sqlite(path: &Path) -> io::Result<Option<String>> {
    let conn = open_history_db(path)?;
    let origin: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key='session_title_origin' LIMIT 1",
            [],
            |row| row.get(0),
        )
        .optional()
        .unwrap_or(None);
    Ok(origin.filter(|value| !value.trim().is_empty()))
}

/// Atomically write the session title and its source, so a fallback is never mistaken for a model title and permanently skips upgrading.
pub(in crate::ai) fn write_session_title_sqlite(
    path: &Path,
    title: &str,
    origin: &str,
) -> io::Result<()> {
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn
            .transaction()
            .map_err(|e| io::Error::other(e.to_string()))?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES ('session_title', ?1, unixepoch())",
            rusqlite::params![title],
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES ('session_title_origin', ?1, unixepoch())",
            rusqlite::params![origin],
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
        touch_session_activity(&tx)?;
        tx.commit().map_err(|e| io::Error::other(e.to_string()))
    })
}

/// Read one meta-table value, treating missing or blank entries as `None`.
fn read_meta_optional(conn: &Connection, key: &str) -> Option<String> {
    conn.query_row(
        "SELECT value FROM meta WHERE key=?1 LIMIT 1",
        rusqlite::params![key],
        |row| row.get::<_, String>(0),
    )
    .optional()
    .unwrap_or(None)
    .filter(|value| !value.trim().is_empty())
}

/// Read the session's persisted runtime config from the meta table. Missing
/// string keys return `None`, leaving the caller to choose the effective default.
pub(in crate::ai) fn read_session_serve_config_sqlite(
    path: &Path,
) -> io::Result<SessionServeConfig> {
    let mut conn = open_history_db_read_only(path)?;
    let tx = conn
        .transaction()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let (additional_write_roots, additional_write_root_warnings) =
        crate::ai::write_roots::bounded_roots(&read_write_roots(&tx)?);
    let config = SessionServeConfig {
        model: read_meta_optional(&tx, SESSION_SERVE_MODEL_META_KEY),
        agent: read_meta_optional(&tx, SESSION_SERVE_AGENT_META_KEY),
        reasoning_effort: read_meta_optional(&tx, SESSION_SERVE_EFFORT_META_KEY),
        subagent_backend: read_meta_optional(&tx, SESSION_SUBAGENT_BACKEND_META_KEY),
        subagent_worker_models: read_meta_optional(&tx, SESSION_SUBAGENT_WORKER_MODELS_META_KEY)
            .and_then(|value| serde_json::from_str::<FastMap<String, String>>(&value).ok())
            .unwrap_or_else(|| {
                read_meta_optional(&tx, SESSION_SUBAGENT_MODEL_META_KEY)
                    .map(|model| (BackendId::TRAECLI.as_str().to_owned(), model))
                    .into_iter()
                    .collect()
            }),
        subagent_kernel_model: read_meta_optional(&tx, SESSION_SUBAGENT_KERNEL_MODEL_META_KEY),
        default_skills: read_meta_optional(&tx, SESSION_DEFAULT_SKILLS_META_KEY)
            .and_then(|value| serde_json::from_str(&value).ok())
            .unwrap_or_default(),
        additional_write_roots,
        additional_write_root_warnings,
    };
    tx.commit()
        .map_err(|error| io::Error::other(error.to_string()))?;
    Ok(config)
}

/// Atomically persist the session's runtime config in one lock + one
/// transaction: these keys are one logical value, so a crash mid-write must
/// not leave a half-updated config (e.g. a new model with the old agent).
/// The keys live in the meta table, so they survive clear-history and are
/// copied by fork / import, except directory grants, which import clears.
pub(in crate::ai) fn write_session_serve_config_sqlite(
    path: &Path,
    config: &SessionServeConfig,
) -> io::Result<()> {
    let default_skills = if config.default_skills.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&config.default_skills).map_err(io::Error::other)?)
    };
    let worker_models =
        serde_json::to_string(&config.subagent_worker_models).map_err(io::Error::other)?;
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn
            .transaction()
            .map_err(|e| io::Error::other(e.to_string()))?;
        // Config snapshots may predate a concurrent directory grant. Never replace newer roots.
        let mut roots = read_write_roots(&tx)?;
        for root in &config.additional_write_roots {
            if !root.is_absolute() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "session writable roots must be absolute",
                ));
            }
            if !roots.contains(root) {
                roots.push(root.clone());
            }
        }
        store_write_roots(&tx, &roots)?;
        for (key, value) in [
            (SESSION_SERVE_MODEL_META_KEY, config.model.as_deref()),
            (SESSION_SERVE_AGENT_META_KEY, config.agent.as_deref()),
            (
                SESSION_SERVE_EFFORT_META_KEY,
                config.reasoning_effort.as_deref(),
            ),
            (
                SESSION_SUBAGENT_BACKEND_META_KEY,
                config.subagent_backend.as_deref(),
            ),
            (
                SESSION_SUBAGENT_WORKER_MODELS_META_KEY,
                Some(worker_models.as_str()),
            ),
            (SESSION_SUBAGENT_MODEL_META_KEY, None),
            (
                SESSION_SUBAGENT_KERNEL_MODEL_META_KEY,
                config.subagent_kernel_model.as_deref(),
            ),
            (SESSION_DEFAULT_SKILLS_META_KEY, default_skills.as_deref()),
        ] {
            match value {
                Some(value) => {
                    tx.execute(
                        "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES (?1, ?2, unixepoch())",
                        rusqlite::params![key, value],
                    )
                    .map_err(|e| io::Error::other(e.to_string()))?;
                }
                None => {
                    tx.execute("DELETE FROM meta WHERE key=?1", rusqlite::params![key])
                        .map_err(|e| io::Error::other(e.to_string()))?;
                }
            }
        }
        let subagent_backend =
            crate::ai::driver::commands::use_backend::effective_subagent_backend(config);
        if read_serve_proxy(&tx)?
            .is_some_and(|proxy| proxy.target.backend(subagent_backend).is_none())
        {
            invalidate_serve_proxy_thread(&tx, false)?;
        }
        touch_session_activity(&tx)?;
        tx.commit().map_err(|e| io::Error::other(e.to_string()))
    })
}

/// Read the directory a terminal session last ran in. Serve uses it as the
/// fallback for sessions that never took a serve-side `/cd`, so a session
/// created from a terminal keeps its working directory in the web UI.
pub(in crate::ai) fn read_session_cwd_sqlite(path: &Path) -> io::Result<Option<PathBuf>> {
    let conn = open_history_db_read_only(path)?;
    Ok(read_meta_optional(&conn, SESSION_CWD_META_KEY).map(PathBuf::from))
}

/// Persist the session's terminal working directory. Absolute paths only; a
/// relative value would resolve differently for the daemon and the terminal.
pub(in crate::ai) fn write_session_cwd_sqlite(path: &Path, cwd: &Path) -> io::Result<()> {
    if !cwd.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "session cwd must be absolute",
        ));
    }
    let Some(cwd) = cwd.to_str() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "session cwd is not valid UTF-8",
        ));
    };
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn
            .transaction()
            .map_err(|e| io::Error::other(e.to_string()))?;
        tx.execute(
            "INSERT OR REPLACE INTO meta (key, value, created_at) VALUES (?1, ?2, unixepoch())",
            rusqlite::params![SESSION_CWD_META_KEY, cwd],
        )
        .map_err(|e| io::Error::other(e.to_string()))?;
        tx.commit().map_err(|e| io::Error::other(e.to_string()))
    })
}

pub(super) fn read_write_roots(conn: &Connection) -> io::Result<Vec<PathBuf>> {
    // Legacy live databases without metadata have no directory authorization to preserve.
    let meta_exists = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'",
            [],
            |_| Ok(()),
        )
        .optional()
        .map_err(io::Error::other)?
        .is_some();
    if !meta_exists {
        return Ok(Vec::new());
    }
    let raw: Option<String> = conn
        .query_row(
            "SELECT value FROM meta WHERE key=?1",
            [SESSION_WRITE_ROOTS_META_KEY],
            |row| row.get(0),
        )
        .optional()
        .map_err(io::Error::other)?;
    let roots: Vec<PathBuf> = raw
        .map(|raw| serde_json::from_str(&raw))
        .transpose()
        .map_err(io::Error::other)?
        .unwrap_or_default();
    if roots.iter().any(|root| !root.is_absolute()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "stored session writable roots must be absolute",
        ));
    }
    Ok(roots)
}

pub(super) fn store_write_roots(conn: &Connection, roots: &[PathBuf]) -> io::Result<()> {
    crate::ai::write_roots::validate_root_limits(roots)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    if roots.is_empty() {
        conn.execute(
            "DELETE FROM meta WHERE key=?1",
            [SESSION_WRITE_ROOTS_META_KEY],
        )
        .map_err(io::Error::other)?;
        return Ok(());
    }
    let raw = serde_json::to_string(roots).map_err(io::Error::other)?;
    conn.execute(
        "INSERT OR REPLACE INTO meta (key,value,created_at) VALUES (?1,?2,unixepoch())",
        rusqlite::params![SESSION_WRITE_ROOTS_META_KEY, raw],
    )
    .map_err(io::Error::other)?;
    Ok(())
}

pub(in crate::ai) fn add_session_write_root_sqlite(
    path: &Path,
    root: &Path,
    defaults: &[PathBuf],
) -> io::Result<(Vec<PathBuf>, bool)> {
    if !root.is_absolute() || !root.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "session writable root must be an existing absolute directory",
        ));
    }
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn.transaction().map_err(io::Error::other)?;
        let mut roots = read_write_roots(&tx)?;
        let added = !roots.iter().any(|stored| stored == root);
        if added {
            roots.push(root.to_path_buf());
        }
        crate::ai::write_roots::validate_root_limits(&roots)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        let mut effective = defaults.to_vec();
        for root in &roots {
            if !effective.contains(root) {
                effective.push(root.clone());
            }
        }
        crate::ai::write_roots::validate_root_limits(&effective)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        if added {
            store_write_roots(&tx, &roots)?;
        }
        touch_session_activity(&tx)?;
        tx.commit().map_err(io::Error::other)?;
        Ok((roots, added))
    })
}

/// Remove one stored grant. An absent grant reports `removed = false` without changing the grant set.
pub(in crate::ai) fn remove_session_write_root_sqlite(
    path: &Path,
    root: &Path,
) -> io::Result<(Vec<PathBuf>, bool)> {
    // Opening a missing SQLite path would create a session file for a command
    // that only reports an absent grant; such a database holds no grants.
    if !path.is_file() {
        return Ok((Vec::new(), false));
    }
    with_session_state_lock(path, || {
        let mut conn = open_history_db(path)?;
        init_history_schema(&conn)?;
        let tx = conn.transaction().map_err(io::Error::other)?;
        let mut roots = read_write_roots(&tx)?;
        let removed = roots.iter().any(|stored| stored == root);
        if removed {
            roots.retain(|stored| stored != root);
            store_write_roots(&tx, &roots)?;
            touch_session_activity(&tx)?;
        }
        tx.commit().map_err(io::Error::other)?;
        Ok((roots, removed))
    })
}

pub(in crate::ai) fn clear_session_write_roots_sqlite(path: &Path) -> io::Result<()> {
    with_session_state_lock(path, || {
        let conn = open_history_db(path)?;
        let result = (|| {
            // History migrations create no triggers. Reject archive-supplied code
            // before any content write can restore grants or alter imported data.
            let trigger: Option<String> = conn
                .query_row(
                    "SELECT name FROM sqlite_master WHERE type='trigger' LIMIT 1",
                    [],
                    |row| row.get(0),
                )
                .optional()
                .map_err(io::Error::other)?;
            if let Some(trigger) = trigger {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("session archive contains unsupported SQLite trigger: {trigger}"),
                ));
            }
            init_history_schema(&conn)?;
            store_write_roots(&conn, &[])
        })();
        // Imports publish or discard this private DB immediately after preparation.
        conn.close();
        result
    })
}

#[cfg(test)]
mod tests {
    use super::super::{
        append_history_sqlite, close_cached_write_conn, read_history_revision,
        remove_history_revision_cache_entry, remove_session_state_lock_entry,
    };
    use super::*;
    use crate::ai::history::{Message, PruneSessionDeleteResult, SessionStore};

    #[test]
    fn session_mark_preserves_activity_and_list_order() {
        for explicit_activity in [true, false] {
            let dir = std::env::temp_dir().join(format!(
                "session_mark_activity_test_{}_{}",
                std::process::id(),
                uuid::Uuid::new_v4()
            ));
            let store = SessionStore::new(&dir.join("history.json"));
            store.ensure_root_dir().unwrap();
            for (id, activity) in [
                ("older", 1_700_000_000_000_i64),
                ("newer", 1_700_000_001_000_i64),
            ] {
                let path = store.session_history_file(id);
                append_history_sqlite(
                    &path,
                    vec![Message {
                        role: "user".to_string(),
                        content: serde_json::Value::String(id.to_string()),
                        tool_calls: None,
                        tool_call_id: None,
                        reasoning_content: None,
                    }],
                )
                .unwrap();
                let conn = open_history_db(&path).unwrap();
                conn.execute("UPDATE messages SET created_at = ?1", [activity / 1_000])
                    .unwrap();
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?1, ?2)",
                    rusqlite::params![LAST_ACTIVITY_META_KEY, activity.to_string()],
                )
                .unwrap();
                if id == "older" && !explicit_activity {
                    // Legacy sessions derive recency from canonical message timestamps.
                    conn.execute("DELETE FROM meta WHERE key = ?1", [LAST_ACTIVITY_META_KEY])
                        .unwrap();
                }
            }

            let initial = store.list_sessions().unwrap();
            assert_eq!(initial.len(), 2);
            for (id, activity) in [
                ("older", 1_700_000_000_000_i64),
                ("newer", 1_700_000_001_000_i64),
            ] {
                let session = initial.iter().find(|s| s.id == id).unwrap();
                assert_eq!(session.modified_local.unwrap().timestamp_millis(), activity);
            }
            let expected_order: Vec<_> = initial
                .iter()
                .map(|s| (s.id.clone(), s.modified_local))
                .collect();
            let mut candidate = initial.iter().find(|s| s.id == "older").unwrap().clone();
            let path = store.session_history_file("older");
            // Keep a reader open so uncheckpointed WAL commits must remain visible.
            let reader = open_history_db_read_only(&path).unwrap();
            let activity_before = read_i64_meta_from_conn(&reader, LAST_ACTIVITY_META_KEY);
            let mut revision = read_history_revision(&path).unwrap();
            let cutoff = chrono::DateTime::<chrono::Utc>::from_timestamp_millis(1_700_000_002_000)
                .unwrap()
                .with_timezone(&chrono::Local);

            for (marked, message, expected_message) in [
                (true, MarkMessageUpdate::Set(" note "), Some("note")),
                (true, MarkMessageUpdate::Keep, Some("note")),
                (false, MarkMessageUpdate::Clear, None),
            ] {
                write_session_mark_sqlite(&path, marked, message).unwrap();
                revision += 1;
                assert_eq!(read_session_marked_from_conn(&reader), marked);
                assert_eq!(
                    read_session_mark_message_sqlite(&path).unwrap().as_deref(),
                    expected_message
                );
                assert_eq!(
                    read_i64_meta_from_conn(&reader, LAST_ACTIVITY_META_KEY),
                    activity_before
                );
                let metadata = read_session_list_metadata_sqlite(&path).unwrap();
                assert_eq!(metadata.last_activity_unix_ms, Some(1_700_000_000_000));
                assert_eq!(metadata.marked, marked);
                assert_eq!(metadata.history_revision, revision);
                assert_eq!(read_history_revision(&path), Some(revision));

                let listed = store.list_sessions().unwrap();
                assert_eq!(
                    listed
                        .iter()
                        .map(|s| (s.id.clone(), s.modified_local))
                        .collect::<Vec<_>>(),
                    expected_order
                );
                let current = listed.iter().find(|s| s.id == "older").unwrap();
                assert_eq!(current.marked, marked);
                assert_eq!(
                    store
                        .delete_session_if_unchanged(&candidate, cutoff, || Ok(false))
                        .unwrap(),
                    PruneSessionDeleteResult::Changed
                );
                assert!(path.exists());
                candidate = current.clone();
            }

            // Canonical history writes still advance recency and the history revision.
            append_history_sqlite(
                &path,
                vec![Message {
                    role: "assistant".to_string(),
                    content: serde_json::Value::String("new activity".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    reasoning_content: None,
                }],
            )
            .unwrap();
            assert_eq!(read_history_revision(&path), Some(revision + 1));
            assert!(
                read_session_list_metadata_sqlite(&path)
                    .unwrap()
                    .last_activity_unix_ms
                    .unwrap()
                    > 1_700_000_001_000
            );
            assert_ne!(
                store
                    .list_sessions()
                    .unwrap()
                    .into_iter()
                    .map(|s| s.id)
                    .collect::<Vec<_>>(),
                initial.into_iter().map(|s| s.id).collect::<Vec<_>>()
            );

            drop(reader);
            for id in ["older", "newer"] {
                let path = store.session_history_file(id);
                close_cached_write_conn(&path);
                remove_history_revision_cache_entry(&path);
                remove_session_state_lock_entry(&path);
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}
