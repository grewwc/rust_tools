//! `rsi_signals`: read-only aggregator over agent sessions' recorded outcome
//! signals: `stream_outcomes.jsonl` (plus its rotated `.1` sibling),
//! `mutation_log.jsonl`, and `context-checkpoints/task-evidence.sqlite`.
//!
//! Three entry points, each emitting one JSON document (single line, or
//! indented with `--pretty`):
//!
//! * `--session-id <ID>`: one `rsi_signals.v0` document for that session.
//! * `round --manifest <path>`: one `rsi_signals.v1` document aggregating the
//!   sessions a round manifest names, with summed totals and normalized rates.
//! * `compare --baseline <path> --current <path> [--policy <path>]`: one
//!   `rsi_compare.v1` document gating the current signals against the baseline
//!   under a policy; exits 1 when the verdict is not PASS.
//!
//! Only counts and identifiers leave this binary: request bodies, file
//! snapshots, diffs, task payloads, summaries, and reports are never copied
//! into the output. Missing sources are warnings, not failures; bad arguments
//! exit with code 2.
//!
//! The assets directory is derived from a session id with the runtime's own
//! placement rule: `<sessions-root>/<id>.assets`, where the sessions root is
//! the `<stem>.sessions` directory beside the history file. An id that resolves
//! to no existing directory is a bad argument too.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::CommandFactory;
use clap::Parser;
use clap::error::ErrorKind;
use rusqlite::{Connection, OpenFlags};
use serde_json::{Value, json};

use rust_tools::commonw::{configw, utils::expanduser};

const SCHEMA: &str = "rsi_signals.v0";
/// History file used when the configW file does not set `history_file`.
const DEFAULT_HISTORY_FILE: &str = "~/.history_file.sqlite";
/// Upper bound on a session id, as enforced by the runtime.
const MAX_SESSION_ID_BYTES: usize = 128;
const STREAM_OUTCOMES: &str = "stream_outcomes.jsonl";
const STREAM_OUTCOMES_ROTATED: &str = "stream_outcomes.jsonl.1";
const MUTATION_LOG: &str = "mutation_log.jsonl";
const TASK_EVIDENCE_DB: &str = "context-checkpoints/task-evidence.sqlite";
/// `mutation_log.jsonl` discriminator for check observations.
const CHECK_RECORD_TYPE: &str = "check_observation";
/// `turn == 0` marks records written outside any turn.
const UNSCOPED_TURN: u64 = 0;
/// Label for absent `client.outcome` / `client.finish_reason` values.
const UNKNOWN_LABEL: &str = "unknown";

const LONG_ABOUT: &str = "Summarize agent session outcome signals

With --session-id, emit one rsi_signals.v0 document for that session.
Subcommands:
  round    Aggregate the sessions a round manifest names into one rsi_signals.v1 document.
  compare  Gate a current document against a baseline under a policy (rsi_compare.v1);
           exits 1 when the verdict is not PASS.

The assets directory is resolved from the session id as <sessions-root>/<ID>.assets,
where the sessions root is the `<stem>.sessions` directory beside the history file.
The history file is the `history_file` key in the configW file ($CONFIGW_PATH, else
~/.configW), else ~/.history_file.sqlite.";

#[derive(Parser, Debug)]
#[command(
    name = "rsi_signals",
    about = "Summarize agent session outcome signals (one session, a round, or a comparison)",
    long_about = LONG_ABOUT
)]
struct Args {
    /// Session id; the assets directory is resolved under the session store
    /// derived from the configW `history_file` key (else ~/.history_file.sqlite).
    #[arg(long)]
    session_id: Option<String>,
    /// Only emit this turn in `turns[]`; session totals stay session-wide.
    #[arg(long)]
    turn: Option<u64>,
    #[command(flatten)]
    pretty: Pretty,
    #[command(subcommand)]
    command: Option<Command>,
}

/// `--pretty`, accepted by the top-level command and by every subcommand.
#[derive(clap::Args, Debug)]
struct Pretty {
    /// Pretty-print the JSON document.
    #[arg(long)]
    pretty: bool,
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Aggregate the sessions named by a round manifest into one document
    Round {
        /// Path to the round manifest JSON: {"round", "sessions": [id, ...], "commit"?, "model"?, "notes"?}
        #[arg(long)]
        manifest: PathBuf,
        #[command(flatten)]
        pretty: Pretty,
    },
    /// Compare a current signals document against a baseline under a gate policy
    Compare {
        /// Path to the baseline document (rsi_signals.v0 or rsi_signals.v1)
        #[arg(long)]
        baseline: PathBuf,
        /// Path to the current document (rsi_signals.v0 or rsi_signals.v1)
        #[arg(long)]
        current: PathBuf,
        /// Path to the gate policy JSON (else the built-in defaults)
        #[arg(long)]
        policy: Option<PathBuf>,
        #[command(flatten)]
        pretty: Pretty,
    },
}

/// Per-turn (and, in aggregate, session-wide) counters.
#[derive(Default)]
struct TurnAcc {
    depths: BTreeSet<u64>,
    requests: u64,
    responses: u64,
    request_errors: u64,
    request_failures: u64,
    prompt_tokens: u64,
    cached_prompt_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    outcomes: BTreeMap<String, u64>,
    finish_reasons: BTreeMap<String, u64>,
    tool_calls: u64,
    assistant_chars: u64,
    reasoning_chars: u64,
    checks: CheckCounts,
    mutations: MutationCounts,
    task_ids: BTreeSet<String>,
}

impl TurnAcc {
    fn to_json(&self, turn: u64) -> Value {
        json!({
            "turn": turn,
            "depths": self.depths,
            "requests": self.requests,
            "responses": self.responses,
            "request_errors": self.request_errors,
            "request_failures": self.request_failures,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "cached_prompt_tokens": self.cached_prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
            },
            "outcomes": self.outcomes,
            "finish_reasons": self.finish_reasons,
            "tool_calls": self.tool_calls,
            "assistant_chars": self.assistant_chars,
            "reasoning_chars": self.reasoning_chars,
            "checks": self.checks.to_json(),
            "mutations": self.mutations.to_json(),
            "task_ids": self.task_ids,
        })
    }
}

#[derive(Default, Clone)]
struct CheckCounts {
    success: u64,
    failure: u64,
    running: u64,
    unknown: u64,
}

impl CheckCounts {
    fn bump(&mut self, status: Option<&str>) {
        match status {
            Some("success") => self.success += 1,
            Some("failure") => self.failure += 1,
            Some("running") => self.running += 1,
            _ => self.unknown += 1,
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "success": self.success,
            "failure": self.failure,
            "running": self.running,
            "unknown": self.unknown,
        })
    }
}

#[derive(Default, Clone)]
struct MutationCounts {
    write: u64,
    delete: u64,
}

impl MutationCounts {
    fn to_json(&self) -> Value {
        json!({"write": self.write, "delete": self.delete})
    }
}

/// Fan-out target: each record updates the session-wide accumulator and, when
/// it belongs to a real turn, that turn's accumulator too.
struct Sink<'a> {
    totals: &'a mut TurnAcc,
    turn: Option<&'a mut TurnAcc>,
}

impl Sink<'_> {
    fn each(&mut self, update: impl Fn(&mut TurnAcc)) {
        update(self.totals);
        if let Some(turn) = self.turn.as_deref_mut() {
            update(turn);
        }
    }
}

/// Records outside any turn are counted under `unscoped` and reach no turn.
fn sink<'a>(
    totals: &'a mut TurnAcc,
    turns: &'a mut BTreeMap<u64, TurnAcc>,
    turn: u64,
    unscoped: &mut u64,
) -> Sink<'a> {
    if turn == UNSCOPED_TURN {
        *unscoped += 1;
        Sink { totals, turn: None }
    } else {
        Sink {
            totals,
            turn: Some(turns.entry(turn).or_default()),
        }
    }
}

/// Reads a JSONL file line by line, handing each parsed record to `visit`.
/// Returns the number of lines read. A torn final line (the stream writers take
/// no file lock) and malformed lines are skipped with a warning.
fn read_jsonl(
    path: &Path,
    warnings: &mut Vec<String>,
    mut visit: impl FnMut(&Value) -> Result<(), String>,
) -> u64 {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) => {
            warnings.push(format!("cannot open {}: {error}", path.display()));
            return 0;
        }
    };
    let mut lines = BufReader::new(file).lines().peekable();
    let mut index = 0u64;
    while let Some(line) = lines.next() {
        let line = match line {
            Ok(line) => line,
            Err(error) => {
                warnings.push(format!(
                    "{}: read error after line {index}: {error}",
                    path.display()
                ));
                break;
            }
        };
        index += 1;
        if line.trim().is_empty() {
            continue;
        }
        let record: Value = match serde_json::from_str(&line) {
            Ok(record) => record,
            Err(error) => {
                let torn = lines.peek().is_none();
                warnings.push(format!(
                    "{}: {} line {index} skipped: {error}",
                    path.display(),
                    if torn { "torn last" } else { "malformed" }
                ));
                continue;
            }
        };
        if let Err(error) = visit(&record) {
            warnings.push(format!("{}: line {index}: {error}", path.display()));
        }
    }
    index
}

struct TaskRow {
    task_id: String,
    agent_name: String,
    model: String,
    status: String,
    delivered_at_unix_ms: i64,
    integrated_at_unix_ms: Option<i64>,
    disposition: Option<String>,
}

/// Opens the store read-only (never creates or alters it) and reads only the
/// identity/status columns; payload, summary, and report bodies stay behind.
fn read_task_evidence(path: &Path) -> Result<Vec<TaskRow>, String> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|error| format!("open {}: {error}", path.display()))?;
    conn.busy_timeout(Duration::from_secs(2))
        .map_err(|error| format!("{}: set busy timeout: {error}", path.display()))?;
    let mut statement = conn
        .prepare(
            "SELECT task_id, agent_name, model, status, delivered_at_unix_ms, \
             integrated_at_unix_ms, disposition FROM task_evidence ORDER BY task_id",
        )
        .map_err(|error| format!("{}: prepare query: {error}", path.display()))?;
    let rows = statement
        .query_map([], |row| {
            Ok(TaskRow {
                task_id: row.get(0)?,
                agent_name: row.get(1)?,
                model: row.get(2)?,
                status: row.get(3)?,
                delivered_at_unix_ms: row.get(4)?,
                integrated_at_unix_ms: row.get(5)?,
                disposition: row.get(6)?,
            })
        })
        .map_err(|error| format!("{}: query task_evidence: {error}", path.display()))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("{}: read task_evidence row: {error}", path.display()))
}

/// History file the runtime keeps sessions under: the `history_file` key in
/// the configW file, else `~/.history_file.sqlite`. Same rule as `load_config`
/// in `src/bin/ai/config.rs`.
fn default_history_file() -> PathBuf {
    let raw = configw::get_all_config()
        .get_opt("history_file")
        .unwrap_or_else(|| DEFAULT_HISTORY_FILE.to_string());
    PathBuf::from(expanduser(&raw).as_ref())
}

/// `<parent>/<stem>.sessions` beside a history file. Same rule as
/// `sessions_root_from_history_file` in `src/bin/ai/history/sessions.rs`.
fn sessions_root(history_file: &Path) -> PathBuf {
    let parent = history_file.parent().unwrap_or_else(|| Path::new("."));
    let stem = history_file
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("history");
    parent.join(format!("{stem}.sessions"))
}

/// Mirrors `SessionStore::validate_session_id`: 1-128 ASCII letters, digits,
/// '-' or '_'. The runtime refuses to address anything else, so no store can
/// exist under such an id.
fn validate_session_id(session_id: &str) -> Result<(), String> {
    let valid = !session_id.is_empty()
        && session_id.len() <= MAX_SESSION_ID_BYTES
        && session_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    if valid {
        Ok(())
    } else {
        Err(format!(
            "invalid session id {session_id:?}: must contain 1-128 ASCII letters, digits, '-' or '_'"
        ))
    }
}

/// Mirrors `sanitize_session_id` in `src/bin/ai/history/sessions.rs` so the
/// directory name is the one the runtime derives from the same id. After
/// [`validate_session_id`] only the leading/trailing `_` trim can still change
/// it; an all-`_` id becomes `session`.
fn sanitize_session_id(session_id: &str) -> String {
    let trimmed = session_id.trim_matches('_');
    if trimmed.is_empty() {
        "session".to_string()
    } else {
        trimmed.to_string()
    }
}

/// `<sessions-root>/<id>.assets` for a session id, i.e. the directory
/// `SessionStore::session_assets_dir` hands the runtime's writers. Fails when
/// no such directory exists, naming the candidate that was checked.
fn resolve_assets_dir(session_id: &str) -> Result<PathBuf, String> {
    validate_session_id(session_id)?;
    let history_file = default_history_file();
    let candidate =
        sessions_root(&history_file).join(format!("{}.assets", sanitize_session_id(session_id)));
    if candidate.is_dir() {
        Ok(candidate)
    } else {
        Err(format!(
            "cannot resolve session id {session_id:?}: no assets directory at\n  {}\n  \
             (sessions root derived from history file {})",
            candidate.display(),
            history_file.display()
        ))
    }
}

fn build_report(assets_dir: &Path, session_id: &str, turn: Option<u64>) -> Value {
    let dir = assets_dir;
    let mut warnings = Vec::new();
    let mut turns: BTreeMap<u64, TurnAcc> = BTreeMap::new();
    let mut totals = TurnAcc::default();
    let mut unscoped = 0u64;
    // task_id -> turns whose check/mutation records name it (never turn 0).
    let mut task_turns: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();

    if !dir.is_dir() {
        warnings.push(format!("assets dir not found: {}", dir.display()));
    }

    // Stream outcomes: rotated sibling first, then the live file.
    let rotated_path = dir.join(STREAM_OUTCOMES_ROTATED);
    let rotated = rotated_path.is_file();
    let mut stream_lines = 0u64;
    {
        let mut visit_stream = |record: &Value| -> Result<(), String> {
            let turn = record
                .get("turn")
                .and_then(Value::as_u64)
                .unwrap_or(UNSCOPED_TURN);
            let mut sink = sink(&mut totals, &mut turns, turn, &mut unscoped);
            if let Some(depth) = record.get("depth").and_then(Value::as_u64) {
                sink.each(|acc| {
                    acc.depths.insert(depth);
                });
            }
            match record.get("kind").and_then(Value::as_str) {
                Some("request") => sink.each(|acc| acc.requests += 1),
                Some("request_error") => sink.each(|acc| acc.request_errors += 1),
                Some("request_failure") => sink.each(|acc| acc.request_failures += 1),
                Some(other) => return Err(format!("unknown record kind {other:?}")),
                None => {
                    // Stream-side record; a null client still counts as a response.
                    let client = record.get("client");
                    let field = |key: &str| {
                        client
                            .and_then(|c| c.get(key))
                            .and_then(Value::as_u64)
                            .unwrap_or(0)
                    };
                    let usage = |key: &str| {
                        client
                            .and_then(|c| c.get("usage"))
                            .and_then(|u| u.get(key))
                            .and_then(Value::as_u64)
                            .unwrap_or(0)
                    };
                    let label = |key: &str| {
                        client
                            .and_then(|c| c.get(key))
                            .and_then(Value::as_str)
                            .unwrap_or(UNKNOWN_LABEL)
                            .to_string()
                    };
                    let (outcome, finish_reason) = (label("outcome"), label("finish_reason"));
                    let (tool_calls, assistant_chars, reasoning_chars) = (
                        field("tool_calls"),
                        field("assistant_chars"),
                        field("reasoning_chars"),
                    );
                    let (prompt_tokens, cached_prompt_tokens, completion_tokens, reasoning_tokens) = (
                        usage("prompt_tokens"),
                        usage("cached_prompt_tokens"),
                        usage("completion_tokens"),
                        usage("reasoning_tokens"),
                    );
                    sink.each(|acc| {
                        acc.responses += 1;
                        acc.prompt_tokens += prompt_tokens;
                        acc.cached_prompt_tokens += cached_prompt_tokens;
                        acc.completion_tokens += completion_tokens;
                        acc.reasoning_tokens += reasoning_tokens;
                        *acc.outcomes.entry(outcome.clone()).or_default() += 1;
                        *acc.finish_reasons.entry(finish_reason.clone()).or_default() += 1;
                        acc.tool_calls += tool_calls;
                        acc.assistant_chars += assistant_chars;
                        acc.reasoning_chars += reasoning_chars;
                    });
                }
            }
            Ok(())
        };
        if rotated {
            stream_lines += read_jsonl(&rotated_path, &mut warnings, &mut visit_stream);
        }
        let live_path = dir.join(STREAM_OUTCOMES);
        if live_path.is_file() {
            stream_lines += read_jsonl(&live_path, &mut warnings, &mut visit_stream);
        } else {
            warnings.push(format!("missing {}", live_path.display()));
        }
    }

    // Mutation log: mutation entries and check observations share one file.
    let mutation_path = dir.join(MUTATION_LOG);
    let (mutation_lines, mutations, checks) = if mutation_path.is_file() {
        let (mut mutations, mut checks) = (0u64, 0u64);
        let mut visit_mutation = |record: &Value| -> Result<(), String> {
            let turn = record
                .get("turn_id")
                .and_then(Value::as_u64)
                .unwrap_or(UNSCOPED_TURN);
            let mut sink = sink(&mut totals, &mut turns, turn, &mut unscoped);
            if record.get("record_type").and_then(Value::as_str) == Some(CHECK_RECORD_TYPE) {
                checks += 1;
                let status = record
                    .get("status")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                sink.each(|acc| acc.checks.bump(status.as_deref()));
            } else {
                mutations += 1;
                match record.get("op").and_then(Value::as_str) {
                    Some("write") => sink.each(|acc| acc.mutations.write += 1),
                    Some("delete") => sink.each(|acc| acc.mutations.delete += 1),
                    other => return Err(format!("unrecognized mutation op {other:?}")),
                }
            }
            let task_id = record
                .get("task_id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(str::to_string);
            if let (Some(task_id), Some(acc)) = (task_id, sink.turn.as_deref_mut()) {
                acc.task_ids.insert(task_id.clone());
                task_turns.entry(task_id).or_default().insert(turn);
            }
            Ok(())
        };
        let lines = read_jsonl(&mutation_path, &mut warnings, &mut visit_mutation);
        (lines, mutations, checks)
    } else {
        warnings.push(format!("missing {}", mutation_path.display()));
        (0, 0, 0)
    };

    // Task evidence store.
    let db_path = dir.join(TASK_EVIDENCE_DB);
    let (db_present, task_rows) = if db_path.is_file() {
        match read_task_evidence(&db_path) {
            Ok(rows) => (true, rows),
            Err(error) => {
                warnings.push(error);
                (false, Vec::new())
            }
        }
    } else {
        warnings.push(format!("missing {}", db_path.display()));
        (false, Vec::new())
    };

    let turn_values: Vec<Value> = match turn {
        Some(only) => turns
            .get(&only)
            .map(|acc| vec![acc.to_json(only)])
            .unwrap_or_default(),
        None => turns.iter().map(|(turn, acc)| acc.to_json(*turn)).collect(),
    };
    let integrated = task_rows
        .iter()
        .filter(|row| row.integrated_at_unix_ms.is_some())
        .count();
    let task_values: Vec<Value> = task_rows
        .iter()
        .map(|row| {
            let turn_ids: Vec<u64> = task_turns
                .get(&row.task_id)
                .map(|set| set.iter().copied().collect())
                .unwrap_or_default();
            json!({
                "task_id": row.task_id,
                "agent_name": row.agent_name,
                "model": row.model,
                "status": row.status,
                "delivered_at_unix_ms": row.delivered_at_unix_ms,
                "integrated_at_unix_ms": row.integrated_at_unix_ms,
                "disposition": row.disposition,
                "turn_ids": turn_ids,
            })
        })
        .collect();

    json!({
        "schema": SCHEMA,
        "session": session_id,
        "assets_dir": dir.to_string_lossy(),
        "generated_at": chrono::Utc::now().to_rfc3339(),
        "sources": {
            "stream_outcomes": {"lines": stream_lines, "rotated": rotated},
            "mutation_log": {"lines": mutation_lines, "mutations": mutations, "checks": checks},
            "task_evidence": {"present": db_present, "rows": task_rows.len()},
        },
        "session_totals": {
            "requests": totals.requests,
            "responses": totals.responses,
            "request_errors": totals.request_errors,
            "request_failures": totals.request_failures,
            "prompt_tokens": totals.prompt_tokens,
            "cached_prompt_tokens": totals.cached_prompt_tokens,
            "completion_tokens": totals.completion_tokens,
            "reasoning_tokens": totals.reasoning_tokens,
            "tool_calls": totals.tool_calls,
            "checks": totals.checks.to_json(),
            "mutations": totals.mutations.to_json(),
            "tasks": {"total": task_rows.len(), "integrated": integrated},
            "unscoped_turn0_records": unscoped,
        },
        "turns": turn_values,
        "tasks": task_values,
        "warnings": warnings,
    })
}

// ---------------------------------------------------------------------------
// v1: round aggregation and gate comparison
// ---------------------------------------------------------------------------

const ROUND_SCHEMA: &str = "rsi_signals.v1";
const COMPARE_SCHEMA: &str = "rsi_compare.v1";
/// Below this many sessions a round's rates are too noisy to read without a warning.
const SMALL_SAMPLE_SESSIONS: u64 = 5;
const DEFAULT_MIN_SESSIONS: u64 = 1;
const DEFAULT_TOLERANCE_PCT: f64 = 5.0;
const DEFAULT_TARGETS: &[&str] = &[
    "request_error_rate",
    "request_failure_rate",
    "tool_calls_per_request",
];
const DEFAULT_GUARDS: &[&str] = &["check_failure_rate"];

/// Reads and parses a JSON document; any failure is a usage/data error.
fn read_json_file(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("{}: invalid JSON: {error}", path.display()))
}

/// `numerator / denominator`, or `0.0` when the denominator is 0 so every
/// rate stays a finite number and the gate never sees a null metric.
fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

/// Integer counters of one session or of a whole round. `to_json` has the
/// shape of a v0 `session_totals` object, so `compare` parses both with
/// `from_json`.
#[derive(Default, Clone)]
struct Totals {
    requests: u64,
    responses: u64,
    request_errors: u64,
    request_failures: u64,
    prompt_tokens: u64,
    cached_prompt_tokens: u64,
    completion_tokens: u64,
    reasoning_tokens: u64,
    tool_calls: u64,
    checks: CheckCounts,
    mutations: MutationCounts,
    tasks_total: u64,
    tasks_integrated: u64,
    unscoped_turn0_records: u64,
}

impl Totals {
    /// Strict: every counter must be present as a non-negative integer, so a
    /// malformed document fails the gate instead of silently reading as zero.
    fn from_json(value: &Value, context: &str) -> Result<Self, String> {
        let counter = |key: &str| {
            value
                .get(key)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("{context}: `{key}` must be a non-negative integer"))
        };
        let nested = |parent: &str, key: &str| {
            value
                .get(parent)
                .and_then(|p| p.get(key))
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    format!("{context}: `{parent}.{key}` must be a non-negative integer")
                })
        };
        Ok(Self {
            requests: counter("requests")?,
            responses: counter("responses")?,
            request_errors: counter("request_errors")?,
            request_failures: counter("request_failures")?,
            prompt_tokens: counter("prompt_tokens")?,
            cached_prompt_tokens: counter("cached_prompt_tokens")?,
            completion_tokens: counter("completion_tokens")?,
            reasoning_tokens: counter("reasoning_tokens")?,
            tool_calls: counter("tool_calls")?,
            checks: CheckCounts {
                success: nested("checks", "success")?,
                failure: nested("checks", "failure")?,
                running: nested("checks", "running")?,
                unknown: nested("checks", "unknown")?,
            },
            mutations: MutationCounts {
                write: nested("mutations", "write")?,
                delete: nested("mutations", "delete")?,
            },
            tasks_total: nested("tasks", "total")?,
            tasks_integrated: nested("tasks", "integrated")?,
            unscoped_turn0_records: counter("unscoped_turn0_records")?,
        })
    }

    fn to_json(&self) -> Value {
        json!({
            "requests": self.requests,
            "responses": self.responses,
            "request_errors": self.request_errors,
            "request_failures": self.request_failures,
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "tool_calls": self.tool_calls,
            "checks": self.checks.to_json(),
            "mutations": self.mutations.to_json(),
            "tasks": {"total": self.tasks_total, "integrated": self.tasks_integrated},
            "unscoped_turn0_records": self.unscoped_turn0_records,
        })
    }

    /// Saturating sum, so a round of large sessions can never wrap into a
    /// small number and flip a rate.
    fn add(&mut self, other: &Self) {
        self.requests = self.requests.saturating_add(other.requests);
        self.responses = self.responses.saturating_add(other.responses);
        self.request_errors = self.request_errors.saturating_add(other.request_errors);
        self.request_failures = self.request_failures.saturating_add(other.request_failures);
        self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
        self.cached_prompt_tokens = self
            .cached_prompt_tokens
            .saturating_add(other.cached_prompt_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(other.completion_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.tool_calls = self.tool_calls.saturating_add(other.tool_calls);
        self.checks.success = self.checks.success.saturating_add(other.checks.success);
        self.checks.failure = self.checks.failure.saturating_add(other.checks.failure);
        self.checks.running = self.checks.running.saturating_add(other.checks.running);
        self.checks.unknown = self.checks.unknown.saturating_add(other.checks.unknown);
        self.mutations.write = self.mutations.write.saturating_add(other.mutations.write);
        self.mutations.delete = self.mutations.delete.saturating_add(other.mutations.delete);
        self.tasks_total = self.tasks_total.saturating_add(other.tasks_total);
        self.tasks_integrated = self.tasks_integrated.saturating_add(other.tasks_integrated);
        self.unscoped_turn0_records = self
            .unscoped_turn0_records
            .saturating_add(other.unscoped_turn0_records);
    }
}

/// One normalized rate: the single place that maps a metric name to the
/// counters it is derived from. Both `round` (to report) and `compare` (to
/// gate) read this registry, so a name means the same thing everywhere.
struct MetricSpec {
    name: &'static str,
    compute: fn(&Totals) -> f64,
}

const METRICS: &[MetricSpec] = &[
    MetricSpec {
        name: "request_error_rate",
        compute: |t| ratio(t.request_errors, t.requests),
    },
    MetricSpec {
        name: "request_failure_rate",
        compute: |t| ratio(t.request_failures, t.requests),
    },
    MetricSpec {
        name: "tool_calls_per_request",
        compute: |t| ratio(t.tool_calls, t.requests),
    },
    MetricSpec {
        name: "completion_tokens_per_request",
        compute: |t| ratio(t.completion_tokens, t.requests),
    },
    MetricSpec {
        name: "check_failure_rate",
        compute: |t| {
            ratio(
                t.checks.failure,
                t.checks.success.saturating_add(t.checks.failure),
            )
        },
    },
    MetricSpec {
        name: "mutation_delete_rate",
        compute: |t| {
            ratio(
                t.mutations.delete,
                t.mutations.write.saturating_add(t.mutations.delete),
            )
        },
    },
];

fn metric_spec(name: &str) -> Option<&'static MetricSpec> {
    METRICS.iter().find(|spec| spec.name == name)
}

fn known_metric_names() -> Vec<&'static str> {
    METRICS.iter().map(|spec| spec.name).collect()
}

/// Every normalized rate of one counter set, by metric name.
fn rates(totals: &Totals) -> BTreeMap<&'static str, f64> {
    METRICS
        .iter()
        .map(|spec| (spec.name, (spec.compute)(totals)))
        .collect()
}

/// The round manifest: which sessions make up the round, plus free-form
/// provenance a later `compare` can echo back.
struct Manifest {
    round: String,
    commit: Option<String>,
    model: Option<String>,
    notes: Option<String>,
    sessions: Vec<String>,
}

fn parse_manifest(doc: &Value) -> Result<Manifest, String> {
    let round = doc
        .get("round")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or("manifest: `round` must be a non-empty string")?
        .to_string();
    let sessions = doc
        .get("sessions")
        .and_then(Value::as_array)
        .filter(|s| !s.is_empty())
        .ok_or("manifest: `sessions` must be a non-empty array of session ids")?;
    let sessions = sessions
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| "manifest: every `sessions` entry must be a string".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Optional provenance: absent or null means "not given"; anything else must be a string.
    let optional = |key: &str| -> Result<Option<String>, String> {
        match doc.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.clone())),
            Some(_) => Err(format!("manifest: `{key}` must be a string or null")),
        }
    };
    Ok(Manifest {
        round,
        commit: optional("commit")?,
        model: optional("model")?,
        notes: optional("notes")?,
        sessions,
    })
}

/// Builds the `rsi_signals.v1` round document: one auditable row per session
/// (the v0 `session_totals` that session produced), integer round totals, and
/// the normalized rates derived from them. Every session is resolved before
/// anything is built, so one bad id fails the whole round naming all offenders.
fn build_round(manifest_path: &Path) -> Result<Value, String> {
    let manifest = parse_manifest(&read_json_file(manifest_path)?)?;

    let mut warnings = Vec::new();
    let mut seen = BTreeSet::new();
    let mut resolved = Vec::new();
    let mut unresolved = Vec::new();
    for session_id in &manifest.sessions {
        if !seen.insert(session_id.clone()) {
            warnings.push(format!(
                "session {session_id} is listed more than once in the manifest; counted once"
            ));
            continue;
        }
        match resolve_assets_dir(session_id) {
            Ok(dir) => resolved.push((session_id.clone(), dir)),
            Err(error) => unresolved.push(error),
        }
    }
    if !unresolved.is_empty() {
        return Err(unresolved.join("\n"));
    }
    // Sorted by id so the same manifest always yields the same document.
    resolved.sort_by(|a, b| a.0.cmp(&b.0));

    let mut rows = Vec::new();
    let mut totals = Totals::default();
    for (session_id, dir) in &resolved {
        let report = build_report(dir, session_id, None);
        let session_totals = report.get("session_totals").cloned().unwrap_or(Value::Null);
        totals.add(&Totals::from_json(&session_totals, "session_totals")?);
        let session_warnings: Vec<String> = report
            .get("warnings")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        for warning in &session_warnings {
            warnings.push(format!("[{session_id}] {warning}"));
        }
        rows.push(json!({
            "session": session_id,
            "assets_dir": dir.to_string_lossy(),
            "requests": totals_of(&session_totals, "requests"),
            "request_errors": totals_of(&session_totals, "request_errors"),
            "request_failures": totals_of(&session_totals, "request_failures"),
            "tool_calls": totals_of(&session_totals, "tool_calls"),
            "prompt_tokens": totals_of(&session_totals, "prompt_tokens"),
            "cached_prompt_tokens": totals_of(&session_totals, "cached_prompt_tokens"),
            "completion_tokens": totals_of(&session_totals, "completion_tokens"),
            "reasoning_tokens": totals_of(&session_totals, "reasoning_tokens"),
            "session_totals": session_totals,
            "warnings": session_warnings,
        }));
    }

    let session_count = rows.len() as u64;
    if session_count < SMALL_SAMPLE_SESSIONS {
        warnings.push(format!(
            "small sample: {session_count} session(s) in this round; rates are noisy below \
             {SMALL_SAMPLE_SESSIONS} sessions"
        ));
    }
    Ok(json!({
        "schema": ROUND_SCHEMA,
        "round": {
            "round": manifest.round,
            "commit": manifest.commit,
            "model": manifest.model,
            "notes": manifest.notes,
            "manifest": manifest_path.display().to_string(),
        },
        "generated_at": chrono::Utc::now().to_rfc3339(),
        "session_count": session_count,
        "sessions": rows,
        "round_totals": totals.to_json(),
        "rates": rates(&totals),
        "warnings": warnings,
    }))
}

/// Integer field of a `session_totals` object (0 when absent); the row's flat
/// summary mirrors the nested object so either can be read at a glance.
fn totals_of(session_totals: &Value, key: &str) -> u64 {
    session_totals.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn main() {
    let args = Args::parse();
    let code = match (&args.command, args.session_id.as_deref(), args.turn) {
        (Some(_), Some(_), _) | (Some(_), None, Some(_)) => {
            eprintln!("rsi_signals: --session-id / --turn cannot be combined with a subcommand");
            2
        }
        (Some(command), None, None) => run_command(command, args.pretty.pretty),
        (None, Some(session_id), turn) => run_single(session_id, turn, args.pretty.pretty),
        (None, None, _) => Args::command()
            .error(
                ErrorKind::MissingRequiredArgument,
                "--session-id <ID> is required unless a subcommand (round, compare) is given",
            )
            .exit(),
    };
    std::process::exit(code);
}

/// v0 path: one session, one `rsi_signals.v0` document.
fn run_single(session_id: &str, turn: Option<u64>, pretty: bool) -> i32 {
    let assets_dir = match resolve_assets_dir(session_id) {
        Ok(dir) => dir,
        Err(error) => fail(error),
    };
    let report = build_report(&assets_dir, session_id, turn);
    emit(&report, pretty)
}

/// `--pretty` is accepted before or after the subcommand name.
fn run_command(command: &Command, pretty: bool) -> i32 {
    match command {
        Command::Round {
            manifest,
            pretty: own,
        } => match build_round(manifest) {
            Ok(report) => emit(&report, pretty || own.pretty),
            Err(error) => fail(error),
        },
        Command::Compare {
            baseline,
            current,
            policy,
            pretty: own,
        } => {
            match build_compare(baseline, current, policy.as_deref()) {
                Ok((report, verdict)) => {
                    let code = emit(&report, pretty || own.pretty);
                    // A gate that did not pass must block a caller even though the document is fine.
                    if code == 0 && verdict != Overall::Pass {
                        1
                    } else {
                        code
                    }
                }
                Err(error) => fail(error),
            }
        }
    }
}

/// Renders one document to stdout; exit code 0, or 1 when serialization fails.
fn emit(document: &Value, pretty: bool) -> i32 {
    let rendered = if pretty {
        serde_json::to_string_pretty(document)
    } else {
        serde_json::to_string(document)
    };
    match rendered {
        Ok(text) => {
            println!("{text}");
            0
        }
        Err(error) => {
            eprintln!("rsi_signals: serialize report: {error}");
            1
        }
    }
}

/// Prints a usage/data error to stderr and exits with code 2.
fn fail(error: String) -> ! {
    eprintln!("rsi_signals: {error}");
    std::process::exit(2)
}

/// Which way a metric is allowed to move. `Lower` is the default; a policy
/// may flip a metric to `Higher` when a bigger number is the better one.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Direction {
    #[default]
    Lower,
    Higher,
}

impl Direction {
    fn as_str(self) -> &'static str {
        match self {
            Direction::Lower => "lower",
            Direction::Higher => "higher",
        }
    }

    fn parse(value: &str) -> Option<Self> {
        match value {
            "lower" => Some(Direction::Lower),
            "higher" => Some(Direction::Higher),
            _ => None,
        }
    }
}

/// Gate policy. Every field is optional in the file and falls back to the
/// built-in default; `targets` and `guards` are metric names from
/// [`METRICS`] and are gated identically (the split is informational).
#[derive(Debug)]
struct Policy {
    min_sessions: u64,
    tolerance_pct: f64,
    targets: Vec<String>,
    guards: Vec<String>,
    directions: BTreeMap<String, Direction>,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            min_sessions: DEFAULT_MIN_SESSIONS,
            tolerance_pct: DEFAULT_TOLERANCE_PCT,
            targets: DEFAULT_TARGETS.iter().map(|s| s.to_string()).collect(),
            guards: DEFAULT_GUARDS.iter().map(|s| s.to_string()).collect(),
            directions: BTreeMap::new(),
        }
    }
}

impl Policy {
    fn from_json(doc: &Value) -> Result<Self, String> {
        if !doc.is_object() {
            return Err("policy: must be a JSON object".to_string());
        }
        // A null field means "use the default", same as an absent one.
        let field = |key: &str| doc.get(key).filter(|value| !value.is_null());
        let string_list = |key: &str, value: &Value| -> Result<Vec<String>, String> {
            value
                .as_array()
                .ok_or_else(|| format!("policy: `{key}` must be an array of metric names"))?
                .iter()
                .map(|entry| {
                    entry
                        .as_str()
                        .map(str::to_string)
                        .ok_or_else(|| format!("policy: every `{key}` entry must be a string"))
                })
                .collect()
        };
        let mut policy = Self::default();
        if let Some(value) = field("min_sessions") {
            policy.min_sessions = value
                .as_u64()
                .ok_or("policy: `min_sessions` must be a non-negative integer")?;
        }
        if let Some(value) = field("tolerance_pct") {
            policy.tolerance_pct = value
                .as_f64()
                .filter(|tolerance| tolerance.is_finite() && *tolerance >= 0.0)
                .ok_or("policy: `tolerance_pct` must be a non-negative number")?;
        }
        if let Some(value) = field("targets") {
            policy.targets = string_list("targets", value)?;
        }
        if let Some(value) = field("guards") {
            policy.guards = string_list("guards", value)?;
        }
        if let Some(value) = field("directions") {
            let entries = value.as_object().ok_or(
                "policy: `directions` must be an object of metric name -> \"lower\" | \"higher\"",
            )?;
            for (name, direction) in entries {
                let parsed = direction
                    .as_str()
                    .and_then(Direction::parse)
                    .ok_or_else(|| {
                        format!("policy: `directions.{name}` must be \"lower\" or \"higher\"")
                    })?;
                policy.directions.insert(name.clone(), parsed);
            }
        }
        policy.validate()?;
        Ok(policy)
    }

    /// Rejects any name the metric registry does not know, listing the known
    /// ones, so a typo cannot silently drop a metric from the gate.
    fn validate(&self) -> Result<(), String> {
        let unknown: BTreeSet<&str> = self
            .targets
            .iter()
            .chain(&self.guards)
            .chain(self.directions.keys())
            .map(String::as_str)
            .filter(|name| metric_spec(name).is_none())
            .collect();
        if unknown.is_empty() {
            Ok(())
        } else {
            let listed = unknown
                .iter()
                .map(|name| format!("{name:?}"))
                .collect::<Vec<_>>()
                .join(", ");
            Err(format!(
                "policy: unknown metric(s) {listed}; known metrics: {}",
                known_metric_names().join(", ")
            ))
        }
    }

    fn direction(&self, metric: &str) -> Direction {
        self.directions.get(metric).copied().unwrap_or_default()
    }

    fn to_json(&self) -> Value {
        json!({
            "min_sessions": self.min_sessions,
            "tolerance_pct": self.tolerance_pct,
            "targets": self.targets,
            "guards": self.guards,
            "directions": self
                .directions
                .iter()
                .map(|(name, direction)| (name.clone(), direction.as_str()))
                .collect::<BTreeMap<_, _>>(),
        })
    }
}

/// Per-metric outcome. Only `Regressed` fails the gate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    Pass,
    Regressed,
    Improved,
    Flat,
}

impl Verdict {
    fn as_str(self) -> &'static str {
        match self {
            Verdict::Pass => "pass",
            Verdict::Regressed => "regressed",
            Verdict::Improved => "improved",
            Verdict::Flat => "flat",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Overall {
    Pass,
    Reject,
    InsufficientData,
}

impl Overall {
    fn as_str(self) -> &'static str {
        match self {
            Overall::Pass => "PASS",
            Overall::Reject => "REJECT",
            Overall::InsufficientData => "INSUFFICIENT_DATA",
        }
    }
}

struct MetricResult {
    name: String,
    role: &'static str,
    before: f64,
    after: f64,
    delta_pct: Option<f64>,
    direction: Direction,
    tolerance_pct: f64,
    verdict: Verdict,
}

/// `delta_pct = (after - before) / before * 100`, undefined when `before` is
/// 0. A metric fails when it moves in its bad direction by more than
/// `tolerance_pct`; exactly the tolerance passes. From a zero baseline any
/// move is unbounded in percent, so it is judged by direction alone.
fn evaluate_metric(
    name: &str,
    role: &'static str,
    before: f64,
    after: f64,
    direction: Direction,
    tolerance_pct: f64,
) -> MetricResult {
    let delta_pct = (before != 0.0).then(|| (after - before) / before * 100.0);
    // Signed move in the metric's bad direction: positive means worse.
    let worsening = match direction {
        Direction::Lower => after - before,
        Direction::Higher => before - after,
    };
    let verdict = if worsening == 0.0 {
        Verdict::Flat
    } else if delta_pct.is_none_or(|delta| delta.abs() > tolerance_pct) {
        if worsening > 0.0 {
            Verdict::Regressed
        } else {
            Verdict::Improved
        }
    } else {
        Verdict::Pass
    };
    MetricResult {
        name: name.to_string(),
        role,
        before,
        after,
        delta_pct,
        direction,
        tolerance_pct,
        verdict,
    }
}

impl MetricResult {
    fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "role": self.role,
            "before": self.before,
            "after": self.after,
            "delta_pct": self.delta_pct,
            "direction": self.direction.as_str(),
            "tolerance_pct": self.tolerance_pct,
            "verdict": self.verdict.as_str(),
        })
    }
}

/// Insufficient data outranks a regressed metric: with too few sessions the
/// per-metric verdicts are not trustworthy enough to reject on.
fn overall_verdict(
    baseline_count: u64,
    current_count: u64,
    min_sessions: u64,
    any_failed: bool,
) -> Overall {
    if baseline_count < min_sessions || current_count < min_sessions {
        Overall::InsufficientData
    } else if any_failed {
        Overall::Reject
    } else {
        Overall::Pass
    }
}

/// One side of a comparison, normalized: a v0 document is a round of exactly
/// one session, a v1 document is the round it aggregates. Rates are always
/// recomputed from these raw counters, never read from a `rates` block.
struct Side {
    path: String,
    schema: String,
    session_count: u64,
    totals: Totals,
}

fn side_from_document(path: &Path, doc: &Value) -> Result<Side, String> {
    let where_ = path.display().to_string();
    let schema = doc
        .get("schema")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{where_}: missing `schema`"))?;
    let (session_count, totals) = match schema {
        SCHEMA => (
            1,
            Totals::from_json(
                doc.get("session_totals").unwrap_or(&Value::Null),
                "session_totals",
            )?,
        ),
        ROUND_SCHEMA => {
            let session_count = doc
                .get("session_count")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    format!("{where_}: `session_count` must be a non-negative integer")
                })?;
            // A round whose declared count disagrees with its rows is not a usable aggregate.
            if let Some(rows) = doc.get("sessions").and_then(Value::as_array) {
                if rows.len() as u64 != session_count {
                    return Err(format!(
                        "{where_}: `session_count` is {session_count} but `sessions` lists {} row(s)",
                        rows.len()
                    ));
                }
            }
            (
                session_count,
                Totals::from_json(
                    doc.get("round_totals").unwrap_or(&Value::Null),
                    "round_totals",
                )?,
            )
        }
        other => {
            return Err(format!(
                "{where_}: unsupported schema {other:?}; expected `{SCHEMA}` or `{ROUND_SCHEMA}`"
            ));
        }
    };
    Ok(Side {
        path: where_,
        schema: schema.to_string(),
        session_count,
        totals,
    })
}

/// Builds the `rsi_compare.v1` document and its overall verdict.
fn build_compare(
    baseline_path: &Path,
    current_path: &Path,
    policy_path: Option<&Path>,
) -> Result<(Value, Overall), String> {
    let baseline = side_from_document(baseline_path, &read_json_file(baseline_path)?)?;
    let current = side_from_document(current_path, &read_json_file(current_path)?)?;
    let (policy, policy_source, mut warnings) = match policy_path {
        Some(path) => (
            Policy::from_json(&read_json_file(path)?)?,
            json!(path.display().to_string()),
            Vec::new(),
        ),
        None => (
            Policy::default(),
            Value::Null,
            vec![format!(
                "no --policy given; using built-in defaults (min_sessions {}, tolerance_pct {}%)",
                DEFAULT_MIN_SESSIONS, DEFAULT_TOLERANCE_PCT
            )],
        ),
    };

    // Sorted by name so the same inputs always yield the same document.
    let names: BTreeSet<&str> = policy
        .targets
        .iter()
        .chain(&policy.guards)
        .map(String::as_str)
        .collect();
    let metrics: Vec<MetricResult> = names
        .iter()
        .map(|name| {
            let spec = metric_spec(name).expect("policy validated every name against the registry");
            let role = if policy.guards.iter().any(|guard| guard == name) {
                "guard"
            } else {
                "target"
            };
            evaluate_metric(
                name,
                role,
                (spec.compute)(&baseline.totals),
                (spec.compute)(&current.totals),
                policy.direction(name),
                policy.tolerance_pct,
            )
        })
        .collect();
    for metric in &metrics {
        if metric.delta_pct.is_none() {
            warnings.push(format!(
                "{}: baseline value is 0 so delta_pct is undefined; verdict \"{}\" from the raw change",
                metric.name,
                metric.verdict.as_str()
            ));
        }
    }

    let failed: Vec<&str> = metrics
        .iter()
        .filter(|m| m.verdict == Verdict::Regressed)
        .map(|m| m.name.as_str())
        .collect();
    let verdict = overall_verdict(
        baseline.session_count,
        current.session_count,
        policy.min_sessions,
        !failed.is_empty(),
    );
    if verdict == Overall::InsufficientData {
        warnings.push(format!(
            "insufficient data: baseline has {} session(s), current has {}; policy requires at least {} on each side",
            baseline.session_count, current.session_count, policy.min_sessions
        ));
    }

    let side_json = |side: &Side| json!({"path": side.path, "schema": side.schema, "session_count": side.session_count});
    Ok((
        json!({
            "schema": COMPARE_SCHEMA,
            "baseline": side_json(&baseline),
            "current": side_json(&current),
            "policy": policy.to_json(),
            "policy_path": policy_source,
            "metrics": metrics.iter().map(MetricResult::to_json).collect::<Vec<_>>(),
            "failed": failed,
            "verdict": verdict.as_str(),
            "warnings": warnings,
        }),
        verdict,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Counters in the exact shape of a v0 `session_totals` object.
    fn sample_totals() -> Value {
        json!({
            "requests": 166, "responses": 166, "request_errors": 0, "request_failures": 0,
            "prompt_tokens": 100, "cached_prompt_tokens": 50, "completion_tokens": 200,
            "reasoning_tokens": 7, "tool_calls": 240,
            "checks": {"success": 1, "failure": 0, "running": 2, "unknown": 1},
            "mutations": {"write": 0, "delete": 0},
            "tasks": {"total": 18, "integrated": 17},
            "unscoped_turn0_records": 6,
        })
    }

    #[test]
    fn delta_before_zero_both_ways() {
        let flat = evaluate_metric("m", "target", 0.0, 0.0, Direction::Lower, 5.0);
        assert_eq!((flat.delta_pct, flat.verdict), (None, Verdict::Flat));
        let up = evaluate_metric("m", "target", 0.0, 0.25, Direction::Lower, 5.0);
        assert_eq!((up.delta_pct, up.verdict), (None, Verdict::Regressed));
        let up_higher = evaluate_metric("m", "target", 0.0, 0.25, Direction::Higher, 5.0);
        assert_eq!(
            (up_higher.delta_pct, up_higher.verdict),
            (None, Verdict::Improved)
        );
        let normal = evaluate_metric("m", "target", 2.0, 3.0, Direction::Lower, 5.0);
        assert_eq!(normal.delta_pct, Some(50.0));
    }

    #[test]
    fn tolerance_boundary() {
        // 4 -> 5 is exactly +25%; both values are binary-exact so the boundary is not a rounding artifact.
        assert_eq!(
            evaluate_metric("m", "target", 4.0, 5.0, Direction::Lower, 25.0).verdict,
            Verdict::Pass
        );
        assert_eq!(
            evaluate_metric("m", "target", 4.0, 5.0, Direction::Lower, 24.9).verdict,
            Verdict::Regressed
        );
        assert_eq!(
            evaluate_metric("m", "target", 4.0, 3.0, Direction::Lower, 25.0).verdict,
            Verdict::Pass
        );
        assert_eq!(
            evaluate_metric("m", "target", 4.0, 3.0, Direction::Lower, 24.9).verdict,
            Verdict::Improved
        );
        // 'higher' flips which side is the bad one.
        assert_eq!(
            evaluate_metric("m", "target", 4.0, 5.0, Direction::Higher, 24.9).verdict,
            Verdict::Improved
        );
        assert_eq!(
            evaluate_metric("m", "target", 4.0, 3.0, Direction::Higher, 24.9).verdict,
            Verdict::Regressed
        );
    }

    #[test]
    fn insufficient_data_from_min_sessions() {
        assert_eq!(overall_verdict(1, 1, 1, false), Overall::Pass);
        assert_eq!(overall_verdict(1, 1, 5, false), Overall::InsufficientData);
        assert_eq!(overall_verdict(5, 1, 5, false), Overall::InsufficientData);
        assert_eq!(overall_verdict(1, 1, 5, true), Overall::InsufficientData);
        assert_eq!(overall_verdict(5, 5, 5, true), Overall::Reject);
    }

    #[test]
    fn v0_normalizes_to_round_of_one() {
        let v0 = json!({"schema": SCHEMA, "session": "s1", "session_totals": sample_totals()});
        let side = side_from_document(Path::new("v0.json"), &v0).unwrap();
        assert_eq!(
            (
                side.session_count,
                side.totals.requests,
                side.totals.request_errors
            ),
            (1, 166, 0)
        );
        assert_eq!(side.totals.checks.failure, 0);

        let round = json!({"schema": ROUND_SCHEMA, "session_count": 2, "round_totals": sample_totals(), "sessions": [{}, {}]});
        assert_eq!(
            side_from_document(Path::new("r.json"), &round)
                .unwrap()
                .session_count,
            2
        );

        let inconsistent = json!({"schema": ROUND_SCHEMA, "session_count": 3, "round_totals": sample_totals(), "sessions": [{}]});
        assert!(side_from_document(Path::new("bad.json"), &inconsistent).is_err());
        assert!(
            side_from_document(Path::new("x.json"), &json!({"schema": "rsi_signals.v9"})).is_err()
        );
        assert!(side_from_document(Path::new("x.json"), &json!({"schema": SCHEMA})).is_err());
    }

    #[test]
    fn policy_defaults_and_overrides() {
        let defaults = Policy::from_json(&json!({})).unwrap();
        assert_eq!((defaults.min_sessions, defaults.tolerance_pct), (1, 5.0));
        assert_eq!(
            defaults.targets,
            vec![
                "request_error_rate",
                "request_failure_rate",
                "tool_calls_per_request"
            ]
        );
        assert_eq!(defaults.guards, vec!["check_failure_rate"]);
        assert_eq!(
            defaults.direction("tool_calls_per_request"),
            Direction::Lower
        );

        let custom = Policy::from_json(&json!({
            "min_sessions": 5, "tolerance_pct": 5,
            "targets": ["request_error_rate"],
            "guards": ["check_failure_rate", "mutation_delete_rate"],
            "directions": {"completion_tokens_per_request": "higher"}
        }))
        .unwrap();
        assert_eq!((custom.min_sessions, custom.guards.len()), (5, 2));
        assert_eq!(
            custom.direction("completion_tokens_per_request"),
            Direction::Higher
        );
        assert_eq!(custom.direction("request_error_rate"), Direction::Lower);
        // A null field falls back to the default, same as an absent one.
        assert_eq!(
            Policy::from_json(&json!({"min_sessions": null}))
                .unwrap()
                .min_sessions,
            1
        );

        assert!(Policy::from_json(&json!({"tolerance_pct": -1.0})).is_err());
        assert!(Policy::from_json(&json!({"min_sessions": "5"})).is_err());
        assert!(
            Policy::from_json(&json!({"directions": {"request_error_rate": "sideways"}})).is_err()
        );
        assert!(Policy::from_json(&json!("nope")).is_err());
    }

    #[test]
    fn unknown_metric_rejected() {
        let error = Policy::from_json(&json!({"targets": ["request_error_rate", "bogus_rate"]}))
            .unwrap_err();
        assert!(error.contains("bogus_rate"), "{error}");
        for known in known_metric_names() {
            assert!(error.contains(known), "{error}");
        }
        assert!(Policy::from_json(&json!({"guards": ["nope"]})).is_err());
        assert!(Policy::from_json(&json!({"directions": {"nope": "higher"}})).is_err());
    }

    #[test]
    fn rates_guard_division_by_zero() {
        let empty = Totals::default();
        for spec in METRICS {
            assert_eq!((spec.compute)(&empty), 0.0, "{}", spec.name);
        }
        let totals = Totals::from_json(&sample_totals(), "t").unwrap();
        let by_name = rates(&totals);
        assert_eq!(by_name["request_error_rate"], 0.0);
        assert_eq!(by_name["check_failure_rate"], 0.0);
        assert_eq!(by_name["mutation_delete_rate"], 0.0);
        assert!((by_name["tool_calls_per_request"] - 240.0 / 166.0).abs() < 1e-12);
        assert_eq!(by_name.len(), METRICS.len());
    }

    #[test]
    fn totals_sum_and_round_trip() {
        let one = Totals::from_json(&sample_totals(), "t").unwrap();
        let mut sum = one.clone();
        sum.add(&one);
        assert_eq!(
            (sum.requests, sum.tool_calls, sum.checks.success),
            (332, 480, 2)
        );
        let back = Totals::from_json(&sum.to_json(), "sum").unwrap();
        assert_eq!(back.requests, sum.requests);
        assert_eq!(back.mutations.delete, 0);
        assert!(Totals::from_json(&json!({"requests": 1}), "t").is_err());
        assert!(Totals::from_json(&json!({"requests": -1}), "t").is_err());
    }
}
