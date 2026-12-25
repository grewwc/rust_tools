//! LLM token usage stats storage (separate SQLite table), with cost and per-day trends.
//!
//! The "collection" side of auditing is handled by the OS layer: the kernel's `LlmOps::llm_account`
//! appends usage to a bounded ledger at the end of every LLM call (see
//! `aios_kernel::primitives::LlmUsageRing`). This module is the "persistence" side of auditing:
//! it drains [`LlmUsageRecord`] entries from the kernel ledger into a separate `token_usage`
//! table, recording:
//!   - `created_at`     : batch persistence time (Unix epoch seconds)
//!   - `model`          : model name
//!   - `source`         : main, subagent, or proxy origin
//!   - `input_tokens`   : input tokens (prompt_tokens)
//!   - `output_tokens`  : output tokens (completion_tokens)
//!   - `total_tokens`   : total tokens (prompt + completion)
//!   - `unreported_token_fields` : bitmask of missing token counts
//!
//! A row records one usage report. External backends that aggregate usage
//! per turn contribute one row per reported turn.
//!
//! The database defaults to `~/.config/rust_tools/token_usage.db`, in the same directory as
//! `agent_memory.db`. The connection lives in a global mutex to avoid
//! contending with the `app.os` kernel lock. Ordinary failed writes remain
//! eligible for best-effort retry; stable receipted writes retain strict
//! exactly-once settlement semantics.
//!
//! Follows the repo convention: no migrations framework; tables are created with `CREATE TABLE IF NOT EXISTS`.
//! Supports purging data older than the retention window (`cleanup_old_locked`), auto-triggered periodically from the write path. New
//! columns are migrated incrementally via `ALTER TABLE ADD COLUMN`, ignoring "duplicate column" errors.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use rusqlite::{Connection, params};

use aios_kernel::primitives::{LlmReportedTokens, LlmUsageRecord};

use crate::ai::{config_schema::AiConfig, unix_secs};
use crate::commonw::configw;

/// Default retention days: records older than this are deleted during automatic cleanup.
const DEFAULT_RETAIN_DAYS: u64 = 90;
/// Number of writes that trigger one automatic cleanup pass (avoids a full-table scan on every write).
const CLEANUP_EVERY_N_INSERTS: u64 = 100;

/// Self-insertion counter used to trigger automatic cleanup at a fixed frequency.
static INSERT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Kernel ledger cursor (`LlmUsageRecord::seq`) for records already handled.
/// Advances after a successful persist, an empty drain, or disabled accounting.
static DRAIN_CURSOR: AtomicU64 = AtomicU64::new(0);

static STORE: Mutex<Option<Connection>> = Mutex::new(None);

fn lock_store() -> Option<MutexGuard<'static, Option<Connection>>> {
    let mut store = STORE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if store.is_none() {
        match open_store() {
            Ok(conn) => *store = Some(conn),
            Err(error) => {
                // Keep initialization retryable. A writer holding the schema
                // lock can prevent an otherwise valid additive migration.
                eprintln!("[TokenUsage] init deferred: {error}");
                return None;
            }
        }
    }
    Some(store)
}

/// Resolve the database file path: prefer the `ai.token_usage.db` config key, else the default path.
fn db_path() -> PathBuf {
    let cfg = configw::get_all_config();
    let raw = cfg
        .get_opt(AiConfig::TOKEN_USAGE_DB)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "~/.config/rust_tools/token_usage.db".to_string());
    PathBuf::from(crate::commonw::utils::expanduser(raw.trim()).as_ref())
}

/// Open and initialize the database connection.
fn open_store() -> Result<Connection, String> {
    let conn = if cfg!(test) {
        // Keep test usage available across calls and settlement threads.
        Connection::open_in_memory().map_err(|e| format!("open in-memory token_usage db: {e}"))?
    } else {
        let path = db_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create token_usage db parent dir failed: {e}"))?;
        }
        Connection::open(&path)
            .map_err(|e| format!("open token_usage db at {}: {e}", path.display()))?
    };
    conn.busy_timeout(Duration::from_millis(200))
        .map_err(|e| e.to_string())?;
    let _ = conn.pragma_update(None, "journal_mode", "WAL");
    let _ = conn.pragma_update(None, "synchronous", "NORMAL");
    init_store_schema(&conn)?;
    Ok(conn)
}

fn init_store_schema(conn: &Connection) -> Result<(), String> {
    conn.execute_batch(
        // Create the full schema for new databases; skip when an existing DB already has the table.
        r#"
        CREATE TABLE IF NOT EXISTS token_usage (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at    INTEGER NOT NULL,
            model         TEXT NOT NULL,
            input_tokens  INTEGER NOT NULL,
            output_tokens  INTEGER NOT NULL,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            total_tokens   INTEGER NOT NULL,
            cost_micros    INTEGER NOT NULL DEFAULT 0,
            cached_input_tokens INTEGER NOT NULL DEFAULT 0,
            unreported_token_fields INTEGER NOT NULL DEFAULT 0,
            source        TEXT NOT NULL DEFAULT 'unknown'
        );
        CREATE INDEX IF NOT EXISTS idx_token_usage_created_at ON token_usage(created_at);
        CREATE TABLE IF NOT EXISTS token_usage_receipts (
            backend   TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            turn_id   TEXT NOT NULL,
            PRIMARY KEY (backend, thread_id, turn_id)
        ) WITHOUT ROWID;
        "#,
    )
    .map_err(|e| format!("init token_usage schema: {e}"))?;
    migrate_token_usage_columns(conn)
}

fn migrate_token_usage_columns(conn: &Connection) -> Result<(), String> {
    // Incremental migration: add the new columns to existing databases (ignoring "duplicate column" errors).
    let migrations = [
        "ALTER TABLE token_usage ADD COLUMN cost_micros INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN reasoning_tokens INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN cached_input_tokens INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN unreported_token_fields INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE token_usage ADD COLUMN source TEXT NOT NULL DEFAULT 'unknown'",
    ];
    for sql in &migrations {
        if let Err(e) = conn.execute_batch(sql) {
            let msg = e.to_string();
            if !msg.to_lowercase().contains("duplicate column") {
                return Err(format!("token_usage migration failed for {sql}: {e}"));
            }
        }
    }
    Ok(())
}

/// Whether token accounting is enabled (on by default; set to false to turn it off).
fn enabled() -> bool {
    let cfg = configw::get_all_config();
    !cfg.get_opt(AiConfig::TOKEN_USAGE_ENABLE)
        .unwrap_or_else(|| "true".to_string())
        .trim()
        .eq_ignore_ascii_case("false")
}

/// Current drain cursor: callers use it to fetch incremental ledger records from the kernel.
pub(crate) fn drain_cursor() -> u64 {
    DRAIN_CURSOR.load(Ordering::Relaxed)
}

/// Serializes the whole "drain from the kernel ledger -> persist -> advance the cursor"
/// sequence performed by `charge_llm_usage_via_kernel`. Without it, two concurrent LLM
/// callers (e.g. in-process subagents) could both read the same cursor, drain the same
/// ledger records, and double-insert them into `token_usage`. The cursor advances
/// before this lock is released, after a commit or an intentional skipped batch,
/// so waiting callers fetch only newer records.
pub(crate) fn drain_lock() -> std::sync::MutexGuard<'static, ()> {
    static DRAIN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DRAIN_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Advance past the drained snapshot only when it was committed or intentionally skipped.
pub(crate) fn persist_drained(records: &[LlmUsageRecord], new_head: u64) -> Result<(), String> {
    if enabled() && !records.is_empty() {
        persist_records(records)?;
    }
    DRAIN_CURSOR.store(new_head, Ordering::Relaxed);
    Ok(())
}

/// A stable receipt and its usage row are committed together before the kernel
/// charges the owner. A concurrent or replayed report therefore returns false.
pub(crate) fn persist_receipted(record: &LlmUsageRecord) -> Result<bool, String> {
    debug_assert!(record.attribution.receipt.is_some());
    persist_records(std::slice::from_ref(record)).map(|inserted| inserted == 1)
}

fn persist_records(records: &[LlmUsageRecord]) -> Result<u64, String> {
    let mut store = lock_store().ok_or_else(|| "usage database unavailable".to_string())?;
    let conn = store.as_mut().expect("initialized usage store");
    let inserted = insert_records(conn, records, unix_secs() as i64).map_err(|e| e.to_string())?;
    // Trigger automatic cleanup at a fixed frequency to avoid a full-table scan on every write.
    let n = INSERT_COUNTER.fetch_add(inserted, Ordering::Relaxed) + inserted;
    if inserted > 0 && n % CLEANUP_EVERY_N_INSERTS < inserted {
        let retain_days = configw::get_all_config()
            .get_opt(AiConfig::TOKEN_USAGE_RETAIN_DAYS)
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|d| *d > 0)
            .unwrap_or(DEFAULT_RETAIN_DAYS);
        cleanup_old_locked(conn, retain_days);
    }
    Ok(inserted)
}

fn insert_records(
    conn: &mut Connection,
    records: &[LlmUsageRecord],
    ts: i64,
) -> rusqlite::Result<u64> {
    // Commit receipts and usage together. Receipts survive usage retention so
    // a resumed backend cannot make an already-counted turn look new again.
    let tx = conn.transaction()?;
    let mut inserted = 0u64;
    {
        let mut receipt_stmt = tx.prepare_cached(
            "INSERT INTO token_usage_receipts (backend, thread_id, turn_id) VALUES (?1, ?2, ?3) \
             ON CONFLICT(backend, thread_id, turn_id) DO NOTHING",
        )?;
        let mut stmt = tx.prepare_cached(
            "INSERT INTO token_usage (created_at, model, input_tokens, output_tokens, \
             reasoning_tokens, total_tokens, cost_micros, cached_input_tokens, \
             unreported_token_fields, source) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )?;
        for r in records {
            if let Some(receipt) = &r.attribution.receipt
                && receipt_stmt.execute(params![
                    receipt.backend,
                    receipt.thread_id,
                    receipt.turn_id
                ])? == 0
            {
                continue;
            }
            stmt.execute(params![
                ts,
                r.model,
                sqlite_count(r.prompt_tokens),
                sqlite_count(r.completion_tokens),
                sqlite_count(r.reasoning_tokens),
                sqlite_count(r.total_tokens),
                sqlite_count(r.cost_micros),
                sqlite_count(r.cached_prompt_tokens),
                r.unreported_token_fields,
                r.attribution.source.unwrap_or("unknown"),
            ])?;
            inserted += 1;
        }
    }
    tx.commit()?;
    Ok(inserted)
}

fn sqlite_count(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// Delete records older than `retain_days` days (call while holding the connection lock).
fn cleanup_old_locked(conn: &mut Connection, retain_days: u64) {
    let cutoff = unix_secs().saturating_sub(retain_days * 86400);
    if let Err(e) = conn.execute(
        "DELETE FROM token_usage WHERE created_at < ?1",
        params![cutoff as i64],
    ) {
        eprintln!("[TokenUsage] cleanup failed: {e}");
    }
}

/// Aggregated token usage over a time window.
#[derive(Debug, Clone, Default)]
pub(crate) struct UsageTotals {
    pub calls: u64,
    pub input: u64,
    pub output: u64,
    /// The subset of `output` spent on reasoning/thinking.
    pub reasoning: u64,
    pub total: u64,
    pub incomplete: bool,
}

/// One usage row aggregated by a model or source label.
#[derive(Debug, Clone)]
pub(crate) struct GroupedUsage {
    pub label: String,
    pub calls: u64,
    pub input: u64,
    /// The subset of `input` the provider reported as served from its prompt
    /// cache. Rows persisted before this column existed contribute 0, so the
    /// ratio is a lower bound for windows that span the migration.
    pub cached_input: u64,
    pub output: u64,
    /// The subset of `output` spent on reasoning/thinking.
    pub reasoning: u64,
    pub total: u64,
    pub incomplete: bool,
    pub cache_ratio_known: bool,
}

/// One usage row aggregated per day.
#[derive(Debug, Clone)]
pub(crate) struct DailyUsage {
    pub day: String,
    pub calls: u64,
    pub input: u64,
    pub output: u64,
    /// The subset of `output` spent on reasoning/thinking.
    pub reasoning: u64,
    pub total: u64,
    pub incomplete: bool,
}

/// Query total usage over a time window. `window_secs=None` means all history;
/// otherwise only the last `window_secs` seconds are counted. A `None` return means storage is unavailable.
pub(crate) fn query_totals(window_secs: Option<u64>) -> Option<UsageTotals> {
    let store = lock_store()?;
    let conn = store.as_ref()?;
    let cutoff = window_secs.map(|w| unix_secs().saturating_sub(w) as i64);
    // TOTAL avoids SQLite's integer SUM overflow. The cast clamps out-of-range
    // totals and keeps ordinary token counts exact within REAL's integer range.
    let sql = "SELECT COUNT(*), \
               CAST(TOTAL(input_tokens) AS INTEGER), \
               CAST(TOTAL(output_tokens) AS INTEGER), \
               CAST(TOTAL(reasoning_tokens) AS INTEGER), \
               CAST(TOTAL(total_tokens) AS INTEGER), \
               CAST(TOTAL(cost_micros) AS INTEGER), \
               COALESCE(MAX(unreported_token_fields != 0),0) \
               FROM token_usage WHERE (?1 IS NULL OR created_at >= ?1)";
    conn.query_row(sql, params![cutoff], |row| {
        Ok(UsageTotals {
            calls: row.get::<_, i64>(0)? as u64,
            input: row.get::<_, i64>(1)? as u64,
            output: row.get::<_, i64>(2)? as u64,
            reasoning: row.get::<_, i64>(3)? as u64,
            total: row.get::<_, i64>(4)? as u64,
            incomplete: row.get(6)?,
        })
    })
    .ok()
}

#[derive(Clone, Copy)]
pub(crate) enum UsageGroup {
    Model,
    Source,
}

impl UsageGroup {
    pub(crate) fn column(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Source => "source",
        }
    }
}

/// Query grouped usage over a time window, ordered by total tokens descending.
pub(crate) fn query_grouped(
    window_secs: Option<u64>,
    group: UsageGroup,
) -> Option<Vec<GroupedUsage>> {
    let store = lock_store()?;
    let conn = store.as_ref()?;
    let cutoff = window_secs.map(|w| unix_secs().saturating_sub(w) as i64);
    let column = group.column();
    let sql = format!(
        "SELECT {column}, COUNT(*), \
               CAST(TOTAL(input_tokens) AS INTEGER), \
               CAST(TOTAL(output_tokens) AS INTEGER), \
               CAST(TOTAL(reasoning_tokens) AS INTEGER), \
               CAST(TOTAL(total_tokens) AS INTEGER), \
               CAST(TOTAL(cost_micros) AS INTEGER), \
               CAST(TOTAL(cached_input_tokens) AS INTEGER), \
               MAX(unreported_token_fields != 0), \
               MAX((unreported_token_fields & ?2) != 0) = 0 \
               FROM token_usage WHERE (?1 IS NULL OR created_at >= ?1) \
               GROUP BY {column} ORDER BY 6 DESC"
    );
    let mut stmt = conn.prepare(&sql).ok()?;
    let cache_fields = LlmReportedTokens::PROMPT_UNREPORTED | LlmReportedTokens::CACHE_UNREPORTED;
    let rows = stmt
        .query_map(params![cutoff, cache_fields], |row| {
            Ok(GroupedUsage {
                label: row.get::<_, String>(0)?,
                calls: row.get::<_, i64>(1)? as u64,
                input: row.get::<_, i64>(2)? as u64,
                cached_input: row.get::<_, i64>(7)? as u64,
                output: row.get::<_, i64>(3)? as u64,
                reasoning: row.get::<_, i64>(4)? as u64,
                total: row.get::<_, i64>(5)? as u64,
                incomplete: row.get(8)?,
                cache_ratio_known: row.get(9)?,
            })
        })
        .ok()?;
    Some(rows.filter_map(|r| r.ok()).collect())
}

/// Aggregate the last `days * 24` hours by local calendar date, newest first.
/// A zero `days` value disables the time cutoff.
pub(crate) fn query_daily_breakdown(days: u64) -> Option<Vec<DailyUsage>> {
    query_daily_impl(days, None)
}

/// Query the most recent N days that have data (one row per day), newest first.
/// Difference from [`query_daily_breakdown`]: that function uses an elapsed-time window; this one has no time window,
/// and just takes the first `limit` days that have data, fitting the "default overview shows the most recent days with data" case.
pub(crate) fn query_recent_days(limit: usize) -> Option<Vec<DailyUsage>> {
    query_daily_impl(0, Some(limit as i64))
}

/// Internal implementation of per-day usage aggregation.
///
/// - `days > 0`: count the last `days * 24` hours (`cutoff = now - days*86400`).
/// - `limit > 0`: keep only the first `limit` days that have data (`ORDER BY day DESC LIMIT limit`).
fn query_daily_impl(days: u64, limit: Option<i64>) -> Option<Vec<DailyUsage>> {
    let store = lock_store()?;
    let conn = store.as_ref()?;
    // days=0 disables the cutoff; positive values count the last days*24 hours.
    let cutoff = if days == 0 {
        0i64
    } else {
        unix_secs().saturating_sub(days * 86_400) as i64
    };
    let limit_clause = match limit {
        Some(n) if n > 0 => format!("LIMIT {n}"),
        _ => String::new(),
    };
    // Use 'localtime' to convert UTC epoch seconds to the local date before grouping; otherwise calls made in the
    // small hours of UTC+8 get attributed to the previous day, making "today's usage" show up as yesterday.
    let sql = format!(
        "\
        SELECT DATE(created_at, 'unixepoch', 'localtime') AS day, \
               COUNT(*), \
               CAST(TOTAL(input_tokens) AS INTEGER), \
               CAST(TOTAL(output_tokens) AS INTEGER), \
               CAST(TOTAL(reasoning_tokens) AS INTEGER), \
               CAST(TOTAL(total_tokens) AS INTEGER), \
               CAST(TOTAL(cost_micros) AS INTEGER), \
               MAX(unreported_token_fields != 0) \
        FROM token_usage \
        WHERE created_at >= ?1 \
        GROUP BY day \
        ORDER BY day DESC {limit_clause}"
    );
    let mut stmt = match conn.prepare(&sql) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[TokenUsage] prepare daily query failed: {e}");
            return None;
        }
    };
    let rows = match stmt.query_map(params![cutoff], |row| {
        Ok(DailyUsage {
            day: row.get::<_, String>(0)?,
            calls: row.get::<_, i64>(1)? as u64,
            input: row.get::<_, i64>(2)? as u64,
            output: row.get::<_, i64>(3)? as u64,
            reasoning: row.get::<_, i64>(4)? as u64,
            total: row.get::<_, i64>(5)? as u64,
            incomplete: row.get(7)?,
        })
    }) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[TokenUsage] query daily rows failed: {e}");
            return None;
        }
    };
    Some(rows.filter_map(|r| r.ok()).collect())
}

/// Database file path (displayed by `/usage`).
pub(crate) fn store_path() -> PathBuf {
    db_path()
}

/// Whether enabled (displayed by `/usage`).
pub(crate) fn is_enabled() -> bool {
    enabled()
}

/// Format cost_micros (micro-dollars) as a human-readable string. 1 USD = 1,000,000 μ$.
pub(crate) fn format_cost(micros: u64) -> String {
    if micros >= 100_000_000 {
        // ≥ $100: show whole dollars
        format!("${}", micros / 1_000_000)
    } else if micros >= 1_000_000 {
        // $1 – $99.99: show dollars with two decimal places
        let dol = micros / 1_000_000;
        let cent = (micros % 1_000_000) / 10_000;
        format!("${}.{:02}", dol, cent)
    } else if micros >= 10_000 {
        // 1¢ – 99.99¢: show cents
        let c = micros / 10_000;
        let f = (micros % 10_000) / 100;
        if f == 0 {
            format!("{}¢", c)
        } else {
            format!("{}.{:02}¢", c, f)
        }
    } else if micros > 0 {
        // < 1¢
        format!("{:.2}¢", micros as f64 / 10_000.0)
    } else {
        "0".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_usage_test_store_is_in_memory() {
        let store = lock_store().expect("test usage store should initialize");
        assert_eq!(store.as_ref().unwrap().path(), Some(""));
    }

    #[test]
    fn token_usage_migration_retries_after_a_write_lock() {
        let uri = format!(
            "file:usage-{}?mode=memory&cache=shared",
            uuid::Uuid::new_v4()
        );
        let writer = Connection::open(&uri).unwrap();
        let locker = Connection::open(&uri).unwrap();
        writer.busy_timeout(std::time::Duration::ZERO).unwrap();
        locker
            .execute_batch(
                "CREATE TABLE token_usage (
                input_tokens INTEGER NOT NULL,
                cost_micros INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                cached_input_tokens INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO token_usage (input_tokens) VALUES (25);
            BEGIN IMMEDIATE;",
            )
            .unwrap();
        let error = migrate_token_usage_columns(&writer).unwrap_err();
        assert!(error.contains("locked"), "{error}");
        locker.execute_batch("ROLLBACK;").unwrap();
        migrate_token_usage_columns(&writer).unwrap();
        writer
            .execute(
                "INSERT INTO token_usage (input_tokens, unreported_token_fields) VALUES (10, 8)",
                [],
            )
            .unwrap();
        let rows: Vec<(i64, i64, String)> = writer
            .prepare("SELECT input_tokens, unreported_token_fields, source FROM token_usage ORDER BY rowid")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            rows,
            [(25, 0, "unknown".to_owned()), (10, 8, "unknown".to_owned())]
        );
    }

    #[test]
    fn token_usage_attribution_and_receipts_survive_reopening_and_rollback() {
        use aios_kernel::kernel::KernelInternal;
        use aios_kernel::local::LocalOS;
        use aios_kernel::primitives::{LlmOps, LlmUsageAttribution, LlmUsageReceipt};

        let file = std::env::temp_dir().join(format!("a-usage-{}.sqlite", uuid::Uuid::new_v4()));
        let mut kernel = LocalOS::new();
        let pid = kernel.begin_foreground("fixture".to_owned(), String::new(), 10, 0, None);
        for (source, turn) in [("subagent:traecli", "turn-a"), ("proxy:traecli", "turn-b")] {
            kernel.llm_account_reported_attributed(
                pid,
                "actual-model".to_owned(),
                LlmReportedTokens {
                    prompt_tokens: Some(25),
                    ..Default::default()
                },
                LlmUsageAttribution {
                    source: Some(source),
                    receipt: Some(LlmUsageReceipt {
                        backend: "traecli",
                        thread_id: "thread".to_owned(),
                        turn_id: turn.to_owned(),
                    }),
                },
            );
        }
        let records = kernel.llm_usage_drain_since(0);
        let mut first = Connection::open(&file).unwrap();
        init_store_schema(&first).unwrap();
        assert_eq!(insert_records(&mut first, &records[..1], 10).unwrap(), 1);
        drop(first);

        let mut second = Connection::open(&file).unwrap();
        second.execute_batch(
            "CREATE TRIGGER fixture_reject BEFORE INSERT ON token_usage BEGIN SELECT RAISE(ABORT, 'fixture'); END;",
        ).unwrap();
        assert!(insert_records(&mut second, &records, 20).is_err());
        second
            .execute_batch("DROP TRIGGER fixture_reject;")
            .unwrap();
        assert_eq!(insert_records(&mut second, &records, 20).unwrap(), 1);
        let sources: Vec<(String, i64)> = second
            .prepare("SELECT source, input_tokens FROM token_usage ORDER BY id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            sources,
            [
                ("subagent:traecli".to_owned(), 25),
                ("proxy:traecli".to_owned(), 25)
            ]
        );
        second.execute("DELETE FROM token_usage", []).unwrap();
        assert_eq!(insert_records(&mut second, &records, 30).unwrap(), 0);
        drop(second);
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn token_usage_sqlite_counts_saturate_without_sum_failure() {
        let conn = Connection::open_in_memory().unwrap();
        let (single, combined): (i64, i64) = conn
            .query_row(
                "WITH usage(value) AS (VALUES (?1), (?2))
             SELECT MAX(value), CAST(TOTAL(value) AS INTEGER) FROM usage",
                params![sqlite_count(u64::MAX), 1000_i64],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(single, i64::MAX);
        assert_eq!(combined, i64::MAX);
    }

    #[test]
    fn test_format_cost() {
        assert_eq!(format_cost(0), "0");
        assert_eq!(format_cost(5000), "0.50¢"); // 0.5¢
        assert_eq!(format_cost(10_000), "1¢");
        assert_eq!(format_cost(15_000), "1.50¢");
        assert_eq!(format_cost(100_000), "10¢");
        assert_eq!(format_cost(1_000_000), "$1.00");
        assert_eq!(format_cost(1_500_000), "$1.50");
        assert_eq!(format_cost(100_000_000), "$100");
    }
}
