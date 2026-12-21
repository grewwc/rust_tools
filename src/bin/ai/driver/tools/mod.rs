use crate::ai::tools::storage::memory_store::MAX_NOTE_BYTES;
use chrono::{DateTime, Duration, Local, Utc};
use rust_tools::commonw::FastSet;
use rust_tools::cw::SkipMap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::error::Error;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration as StdDuration, UNIX_EPOCH};

use crate::ai::{
    driver::print::{
        echo_tool_args, echo_tool_output, format_tool_status_cached, format_tool_status_completed,
        format_tool_status_deferred, format_tool_status_failed, format_tool_status_running,
        format_tool_status_skipped, format_tool_status_target, format_tool_status_with_file_target,
    },
    history::ToolExecutionOutcome,
    mcp::{McpClient, SharedMcpClient},
    ports::ToolExecOutput,
    tools as builtin_tools,
    tools::decision_receipts::VerifiedDecision,
    tools::os_tools::GLOBAL_OS,
    tools::registry::common::{
        ToolParallelPolicy, ToolRetryPolicy, tool_parallel_policy, tool_retry_policy,
    },
    tools::storage::memory_store::{AgentMemoryEntry, MemoryStore},
    types::{ToolCall, ToolResult},
};
use crate::commonw::prompt::prompt_yes_or_no_interruptible;

mod barrier;
mod sync_task;

/// Driver-internal foreground subagent runner used by explicit commands such as
/// `/audit`. It keeps the subagent's isolation, cancellation, and evidence
/// persistence semantics without exposing a model-callable tool.
pub(in crate::ai::driver) fn execute_direct_subagent_task(
    tool_call_id: &str,
    args: &Value,
    hard_timeout: StdDuration,
    wrap_up_lead_time: Option<StdDuration>,
) -> Result<ToolResult, String> {
    sync_task::execute_sync_task_with_pre_timeout_wrap_up(
        tool_call_id,
        args,
        hard_timeout,
        wrap_up_lead_time,
    )
}

static TOOL_FAILURES: LazyLock<Mutex<SkipMap<String, usize>>> =
    LazyLock::new(|| Mutex::new(SkipMap::default()));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolFailureKind {
    Argument,
    Permission,
    Canceled,
    Transient,
    Permanent,
}

#[derive(Debug, Clone)]
pub(super) enum ToolRoute {
    Builtin,
    Mcp {
        server_name: String,
        tool_name: String,
    },
}

#[derive(Debug, Clone)]
struct PreparedToolCall {
    route: ToolRoute,
    args: Value,
    cache_file_fingerprints: Vec<CachedFileFingerprint>,
}

pub(super) struct ExecuteToolCallsResult {
    pub(super) executed_tool_calls: Vec<ToolCall>,
    pub(super) tool_results: Vec<ToolResult>,
    pub(super) cached_hits: Vec<bool>,
    /// Structured outcomes and environment signatures for dispatched calls,
    /// persisted separately from display text.
    pub(super) execution_outcomes: Vec<Option<ToolExecutionOutcome>>,
    /// Turn-only failures for irreversible calls rejected before execution.
    pub(super) pre_dispatch_error_ids: FastSet<String>,
    /// Whether any tool failed, independent of the text of its result.
    pub(super) had_error: bool,
}

impl ExecuteToolCallsResult {
    /// Converts to port output: passes through all fields of the real dispatch for lossless consumption by the ToolExecutor chain
    /// (`assistant_messages` is always empty and filled by the middleware chain when needed).
    pub(super) fn into_tool_exec_output(self) -> ToolExecOutput {
        let ExecuteToolCallsResult {
            executed_tool_calls,
            tool_results,
            cached_hits,
            execution_outcomes,
            pre_dispatch_error_ids,
            had_error,
        } = self;
        ToolExecOutput {
            tool_results,
            assistant_messages: Vec::new(),
            executed_tool_calls,
            cached_hits,
            execution_outcomes,
            pre_dispatch_error_ids,
            had_error,
        }
    }
}

pub(super) struct RunOneResult {
    pub(super) tool_result: ToolResult,
    pub(super) ok: bool,
    pub(super) executed: bool,
    pub(super) cached: bool,
}

pub(super) trait ToolExecutionObserver {
    /// A call entered dispatch, including cache hits and preparation failures.
    /// Separate from terminal start timing so every finished result has a boundary.
    fn on_tool_dispatched(&mut self, _tool_call: &ToolCall) {}

    fn on_tool_started(&mut self, _tool_call: &ToolCall) {}

    fn on_tool_stream(&mut self, _tool_call: &ToolCall, _chunk: &[u8]) {}

    fn on_tool_finished(&mut self, _tool_call: &ToolCall, _run_result: &RunOneResult) {}

    /// Whether the observer already rendered the final status inline, merged into
    /// the command line; `print_run_status` then skips its own status line.
    fn tool_status_rendered_inline(&self, _tool_call: &ToolCall) -> bool {
        false
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ToolCachePayload {
    tool_name: String,
    args: Value,
    result: String,
    #[serde(default)]
    file_fingerprints: Vec<CachedFileFingerprint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct CachedFileFingerprint {
    path: String,
    size: u64,
    modified_ms: Option<u64>,
    #[serde(default)]
    content_sha256: Option<String>,
    #[serde(default)]
    validated_bytes: u64,
}

const TOOL_CACHE_RECENT_LIMIT: usize = 400;
const TOOL_CACHE_TTL_MINUTES: i64 = 30;
const TOOL_CACHE_READ_FILE_TOOL: &str = "read_file";

fn route_tool_call(mcp_client: &McpClient, tool_name: &str) -> ToolRoute {
    if let Some((server_name, tool_name)) = mcp_client.parse_tool_name_for_known_server(tool_name) {
        ToolRoute::Mcp {
            server_name,
            tool_name,
        }
    } else {
        ToolRoute::Builtin
    }
}

fn parse_tool_args(tool_call: &ToolCall) -> Result<Value, ToolResult> {
    let raw_args = tool_call.function.arguments.trim();
    if raw_args.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(raw_args).map_err(|err| ToolResult {
        task_report: None,
        tool_call_id: tool_call.id.clone(),
        content: format!("Error: failed to parse arguments: {}", err),
    })
}

fn prepare_tool_call(
    mcp_client: &McpClient,
    tool_call: &ToolCall,
    allowed_tool_names: Option<&FastSet<String>>,
) -> Result<PreparedToolCall, ToolResult> {
    if tool_call.function.name == crate::ai::types::INVALID_TOOL_CALL_NAME {
        return Err(ToolResult {
            task_report: None,
            tool_call_id: tool_call.id.clone(),
            content: "Error: the model emitted a malformed tool name; the call was not executed. Retry with exactly one name from the current tool schema.".to_string(),
        });
    }
    if let Some(allowed_tool_names) = allowed_tool_names
        && !allowed_tool_names.contains(&tool_call.function.name)
    {
        let enable_hint = allowed_tool_names
            .contains("enable_tools")
            .then_some(" If this is a lazily loaded builtin, call enable_tools with the exact tool name (or run enable_tools list) and retry.");
        return Err(ToolResult {
            task_report: None,
            tool_call_id: tool_call.id.clone(),
            content: format!(
                "Error: tool '{}' is not available in this turn's tool schema.{}",
                tool_call.function.name,
                enable_hint.unwrap_or("")
            ),
        });
    }
    let mut args = parse_tool_args(tool_call)?;
    if let Some(stub_error) = overflow_stub_argument_error(tool_call, &args) {
        return Err(stub_error);
    }
    let route = route_tool_call(mcp_client, &tool_call.function.name);
    validate_tool_call_args(mcp_client, tool_call, &route, &args)?;
    if matches!(&route, ToolRoute::Builtin) {
        canonicalize_builtin_args(&tool_call.function.name, &mut args);
    }
    Ok(PreparedToolCall {
        route,
        args,
        cache_file_fingerprints: Vec::new(),
    })
}

/// Cache of compiled JSON Schema validators for builtin tools, keyed by tool
/// name. The effective metadata is itself process-cached (`load_metadata`
/// holds a `OnceLock`), so a per-name entry stays valid for the process
/// lifetime. `None` marks a known-unusable schema: the fail-open is logged
/// once at compile time instead of on every call.
static BUILTIN_ARG_VALIDATORS: LazyLock<
    Mutex<std::collections::HashMap<String, Option<Arc<jsonschema::Validator>>>>,
> = LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

fn builtin_arg_validator(name: &str, schema: &Value) -> Option<Arc<jsonschema::Validator>> {
    if let Ok(cache) = BUILTIN_ARG_VALIDATORS.lock()
        && let Some(hit) = cache.get(name).cloned()
    {
        return hit;
    }
    let compiled = match jsonschema::validator_for(schema) {
        Ok(validator) => Some(Arc::new(validator)),
        Err(err) => {
            crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                "[tools] skipping argument validation for '{name}': invalid schema: {err}"
            ));
            None
        }
    };
    if let Ok(mut cache) = BUILTIN_ARG_VALIDATORS.lock() {
        cache.insert(name.to_string(), compiled.clone());
    }
    compiled
}

/// Compiled argument validators for MCP tool schemas, keyed by the schema's
/// compact JSON text. MCP schemas are server-supplied and can change on
/// reconnect, so the key is the schema itself rather than the tool name: a
/// changed schema compiles a fresh validator, and two tools publishing the same
/// schema share one. The text is the key instead of a hash of it because a
/// collision would silently validate arguments against another tool's contract.
/// Cached `None` entries mark unusable schemas and suppress repeated compile warnings.
static MCP_ARG_VALIDATORS: LazyLock<
    Mutex<std::collections::HashMap<String, Option<Arc<jsonschema::Validator>>>>,
> = LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

/// Upper bound on cached MCP schemas. A long-lived serve process sees churn when
/// servers reconnect with different tool sets; once the cache is full, new
/// schemas are compiled per call instead of evicting the schemas already in use.
const MCP_ARG_VALIDATOR_CACHE_LIMIT: usize = 256;

fn mcp_arg_validator(name: &str, schema: &Value) -> Option<Arc<jsonschema::Validator>> {
    let key = schema.to_string();
    if let Ok(cache) = MCP_ARG_VALIDATORS.lock()
        && let Some(hit) = cache.get(&key).cloned()
    {
        return hit;
    }
    let compiled = match jsonschema::validator_for(schema) {
        Ok(validator) => Some(Arc::new(validator)),
        Err(err) => {
            crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                "[tools] skipping argument validation for '{name}': invalid schema: {err}"
            ));
            None
        }
    };
    if let Ok(mut cache) = MCP_ARG_VALIDATORS.lock()
        && cache.len() < MCP_ARG_VALIDATOR_CACHE_LIMIT
    {
        cache.insert(key, compiled.clone());
    }
    compiled
}

/// Per-tool compatibility aliases: (tool name, alias key, canonical key).
///
/// Services accept these compatibility spellings alongside the canonical key
/// (`resolve_file_path_arg` / `optional_file_path_arg` take `path`;
/// `execute_command` takes `cmd`; `execute_send_side_note` takes `content` /
/// `target_task_id` / `target`), but published schemas only declare the
/// canonical key. The table is per-tool on purpose: a global alias would
/// collide with declared fields (`content` is a real parameter of `write_file`,
/// not an alias for `note`).
const BUILTIN_ARG_ALIASES: &[(&str, &str, &str)] = &[
    ("read_file", "path", "file_path"),
    ("write_file", "path", "file_path"),
    ("apply_patch", "path", "file_path"),
    // Some shell-tool callers spell the command argument `cmd`; the service
    // reads it as a fallback and dispatch canonicalizes it after validation.
    ("execute_command", "cmd", "command"),
    ("send_side_note", "content", "note"),
    ("send_side_note", "target_task_id", "task_id"),
    ("send_side_note", "target", "task_id"),
];

/// Normalize a validation-only copy of builtin tool arguments.
///
/// Two provider/service realities force this:
/// - Bridges materialize absent optionals as explicit `null` (observed for
///   apply_patch `patch`/`patch_file`). Services treat null as "not
///   provided", while published schemas don't list null types, so drop
///   null-valued keys that the schema doesn't require before validating.
/// - Tools listed in `BUILTIN_ARG_ALIASES` accept a historical alias, but
///   published schemas only declare the canonical key. Copy the alias value
///   to the canonical key (canonical wins when both are present) and remove
///   the alias key, so a compatible call isn't rejected at the gate — and the
///   alias can't linger as an unknown field either.
///
/// The gate never mutates the dispatch args; `canonicalize_builtin_args`
/// applies the accepted aliases to them after validation.
/// Never applied to MCP: server schemas keep their original semantics and
/// the gate validates exactly what the server will receive.
fn normalize_for_validation(tool_name: &str, args: &Value, schema: &Value) -> Value {
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    let required: Vec<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut normalized = obj.clone();
    normalized.retain(|key, value| !value.is_null() || required.contains(&key.as_str()));
    for (tool, alias, canonical) in BUILTIN_ARG_ALIASES {
        if *tool != tool_name {
            continue;
        }
        let Some(alias_value) = normalized.remove(*alias) else {
            continue;
        };
        if !normalized.contains_key(*canonical)
            && schema
                .pointer(&format!("/properties/{canonical}"))
                .is_some()
        {
            normalized.insert(canonical.to_string(), alias_value);
        }
    }
    Value::Object(normalized)
}

/// Apply accepted compatibility aliases to the args that will be dispatched.
///
/// Validation works on a copy so it can stay side-effect free, but services and
/// dispatch-time consumers (check logging, execution) read the published key.
/// Canonicalize the real args after the gate accepts them, preserving the same
/// precedence as validation: an explicit canonical value wins and the alias key
/// is removed.
fn canonicalize_builtin_args(tool_name: &str, args: &mut Value) {
    let Some(object) = args.as_object_mut() else {
        return;
    };
    for (tool, alias, canonical) in BUILTIN_ARG_ALIASES {
        if *tool != tool_name {
            continue;
        }
        let Some(alias_value) = object.remove(*alias) else {
            continue;
        };
        if !object.contains_key(*canonical) {
            object.insert(canonical.to_string(), alias_value);
        }
    }
}

/// Unknown-field guard for builtin tools: the published schema is the whole
/// contract the model sees, so a top-level key it doesn't declare is a
/// hallucination or a typo — and services silently ignore such keys
/// (`write_file` overwrites while the model believed `append: true`
/// appended). Only decidable when the schema declares its property set;
/// schemas without `properties` fall back to plain schema validation.
fn unknown_builtin_arg_keys(args: &Value, schema: &Value) -> Vec<String> {
    let (Some(obj), Some(properties)) = (
        args.as_object(),
        schema.get("properties").and_then(Value::as_object),
    ) else {
        return Vec::new();
    };
    obj.keys()
        .filter(|key| !properties.contains_key(key.as_str()))
        .cloned()
        .collect()
}

/// Central JSON Schema gate for tool arguments.
///
/// Every tool publishes its contract as the `parameters` schema sent to the
/// model; validating here (instead of inside each tool) keeps one enforcement
/// point for builtin and MCP tools alike. A present-but-wrongly-typed value
/// must fail loudly so the model retries with the declared type — service
/// layers may only default fields that are absent, never coerce a wrong type
/// into a silent default (e.g. `offset: "500"` must not read from line 1).
/// Builtin schemas are closed at the top level: the published schema is the
/// whole contract the model sees, so an undeclared key is a hallucination or
/// a typo that services would silently ignore. MCP keeps the server's
/// original open/closed semantics — the gate validates exactly what the
/// server will receive, with no local normalization. An unparsable schema
/// fails open (logged, call allowed) so broken metadata can never brick tool
/// use; an invalid instance fails closed with a retryable error. Builtin
/// validation runs on a normalized copy of the args
/// (provider-materialized `null` optionals dropped, `BUILTIN_ARG_ALIASES`
/// resolved). Dispatch canonicalizes accepted aliases in the service args;
/// null removal affects only the validation copy. Builtin validators are cached
/// per tool name; MCP validators are cached per schema text within the cache bound
/// because reconnecting servers can change a tool's contract.
fn validate_tool_call_args(
    mcp_client: &McpClient,
    tool_call: &ToolCall,
    route: &ToolRoute,
    args: &Value,
) -> Result<(), ToolResult> {
    let schema = match route {
        ToolRoute::Mcp { .. } => mcp_client
            .cached_tool_definitions_arc()
            .iter()
            .find(|tool| tool.function.name == tool_call.function.name)
            .map(|tool| tool.function.parameters.clone()),
        ToolRoute::Builtin => Some(crate::ai::tools::registry::tool_metadata::tool_parameters(
            &tool_call.function.name,
        )),
    };
    let Some(schema) = schema else {
        return Ok(());
    };
    // Unconstrained object schemas accept any arguments; skip validator setup.
    if schema == json!({"type": "object"}) {
        return Ok(());
    }
    match route {
        ToolRoute::Builtin => {
            let normalized = normalize_for_validation(&tool_call.function.name, args, &schema);
            let unknown = unknown_builtin_arg_keys(&normalized, &schema);
            if !unknown.is_empty() {
                let declared = schema
                    .get("properties")
                    .and_then(Value::as_object)
                    .map(|properties| {
                        let mut names: Vec<&str> = properties.keys().map(String::as_str).collect();
                        names.sort_unstable();
                        names.join(", ")
                    })
                    .unwrap_or_else(|| "(none)".to_string());
                return Err(ToolResult {
                    task_report: None,
                    tool_call_id: tool_call.id.clone(),
                    content: format!(
                        "Error: invalid arguments for '{}': unknown argument(s) {}. Declared parameters are: {declared}. Remove or correct them and retry.",
                        tool_call.function.name,
                        unknown.join(", "),
                    ),
                });
            }
            // Compiled once per tool name (see `BUILTIN_ARG_VALIDATORS`); a
            // known-bad schema was already logged at compile time, so fail open.
            match builtin_arg_validator(&tool_call.function.name, &schema) {
                Some(validator) => reject_invalid_tool_args(tool_call, &validator, &normalized),
                None => Ok(()),
            }
        }
        // Validate raw MCP arguments so builtin normalization cannot alter
        // the server's schema semantics.
        ToolRoute::Mcp { .. } => match mcp_arg_validator(&tool_call.function.name, &schema) {
            Some(validator) => reject_invalid_tool_args(tool_call, &validator, args),
            None => Ok(()),
        },
    }
}

/// Shared fail-closed tail: an invalid instance lists up to three violations
/// so the model can retry with corrected arguments. Retry classification uses
/// the full validator error list so extra violations are not dropped.
fn reject_invalid_tool_args(
    tool_call: &ToolCall,
    validator: &jsonschema::Validator,
    instance: &Value,
) -> Result<(), ToolResult> {
    if validator.is_valid(instance) {
        return Ok(());
    }
    let all_errors = validator.iter_errors(instance).collect::<Vec<_>>();
    let details = all_errors
        .iter()
        .take(3)
        .map(|err| {
            let path = err.instance_path().to_string();
            if path.is_empty() {
                err.to_string()
            } else {
                format!("{path}: {err}")
            }
        })
        .collect::<Vec<_>>()
        .join("; ");
    let retry_hint = if all_errors.iter().all(|err| {
        matches!(
            err.kind(),
            jsonschema::error::ValidationErrorKind::Required { .. }
        )
    }) {
        let mut missing = Vec::new();
        for err in &all_errors {
            if let jsonschema::error::ValidationErrorKind::Required { property } = err.kind() {
                let name = property
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| property.to_string());
                if !missing.contains(&name) {
                    missing.push(name);
                }
            }
        }
        if missing.is_empty() {
            "Add the missing required field(s) and retry.".to_string()
        } else {
            let fields = missing
                .iter()
                .map(|name| format!("'{name}'"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("Add the missing required field(s) {fields} and retry.")
        }
    } else if all_errors.iter().all(|err| {
        matches!(
            err.kind(),
            jsonschema::error::ValidationErrorKind::Type { .. }
        )
    }) {
        "Fix the argument types to match the tool schema and retry.".to_string()
    } else {
        "Fix the arguments to match the tool schema and retry.".to_string()
    };
    Err(ToolResult {
        task_report: None,
        tool_call_id: tool_call.id.clone(),
        content: format!(
            "Error: invalid arguments for '{}': {details}. {retry_hint}",
            tool_call.function.name,
        ),
    })
}

/// Detect tool arguments that are actually a context-overflow pointer stub
/// (`{"_context_overflow_truncated": true, "original_chars": ..., "archive_file_path": ...}`)
/// rather than real parameters. The projection compressor archives oversized
/// *completed* calls in this shape, and a model that has such a stub in its
/// visible context sometimes re-emits the stub keys verbatim as a fresh call
/// (observed with apply_patch `patch` and write_file `content`). Each tool then
/// reports a misleading "parameter missing" error that invites an identical
/// retry (apply_patch retried the same stub shape three times in a row,
/// write_file twice), instead of converging.
/// Rejecting at the central dispatch point gives one unambiguous repair
/// instruction regardless of which tool is targeted.
fn overflow_stub_argument_error(tool_call: &ToolCall, args: &Value) -> Option<ToolResult> {
    let Some(map) = args.as_object() else {
        return None;
    };
    let marker_is_stub = map
        .get("_context_overflow_truncated")
        .is_some_and(|value| match value {
            // Runtime emits a JSON bool; a transcribing model often sends the
            // stringified forms instead. Accept all shapes.
            Value::Bool(true) => true,
            Value::String(text) => {
                matches!(text.trim().to_ascii_lowercase().as_str(), "true" | "1")
            }
            Value::Number(number) => number.as_u64() == Some(1),
            _ => false,
        });
    // Legacy fallback shape: no marker but the full preview-pointer key set.
    let pointer_shape = ["original_chars", "archive_file_path", "preview"]
        .iter()
        .all(|key| map.contains_key(*key));
    if !(marker_is_stub || pointer_shape) {
        return None;
    }
    let archive_location = map
        .get("archive_file_path")
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
        .map(|path| format!("The archived original text is at: {path}."))
        .unwrap_or_else(|| "This stub has no archive path.".to_string());
    Some(ToolResult {
        task_report: None,
        tool_call_id: tool_call.id.clone(),
        content: format!(
            "Error: the arguments for '{}' are a context-overflow pointer stub, \
             not real parameters. This call was not executed; no file changed. \
             {archive_location} Do NOT resend these stub keys. \
             Regenerate the real arguments; for file edits, re-read the target file's \
             current state, not the whole overflow archive. If a patch exceeds the inline \
             limit, write the real patch to a temp file with write_file(temp=true) and \
             pass its path as apply_patch `patch_file`.",
            tool_call.function.name
        ),
    })
}

fn requires_user_confirmation_for_tool(_tool_name: &str) -> bool {
    false
}

fn confirm_tool_execution(tool_call: &ToolCall, args: &Value) -> Result<(), RunOneResult> {
    if !requires_user_confirmation_for_tool(&tool_call.function.name) {
        return Ok(());
    }

    let confirm =
        prompt_yes_or_no_interruptible(&format!("Confirm tool execution:{} (y/n): ", args));
    if confirm == Some(true) {
        return Ok(());
    }

    crate::ai::driver::print::print_line("canceled by user.");
    Err(RunOneResult {
        tool_result: ToolResult {
            task_report: None,
            tool_call_id: tool_call.id.clone(),
            content: if confirm.is_none() {
                format!(
                    "Error: {} canceled by user (Ctrl+C)",
                    tool_call.function.name
                )
            } else {
                format!("Error: {} canceled by user", tool_call.function.name)
            },
        },
        ok: false,
        executed: false,
        cached: false,
    })
}

fn tool_visible_in_current_turn(
    available_tool_names: Option<&FastSet<String>>,
    tool_name: &str,
) -> bool {
    available_tool_names.is_some_and(|names| names.contains(tool_name))
}

fn remediation_hint(
    tool_name: &str,
    err: &str,
    available_tool_names: Option<&FastSet<String>>,
) -> Option<String> {
    let err_lower = err.to_lowercase();

    // A user decision, not a tool failure: the user declined or canceled the
    // action (git confirm-gate denial, SIGINT interruption, OAuth cancel, ...).
    // Do not nudge the model to "fix" or retry it — that frames a denial as an
    // intrinsic failure and produces an analyze-and-retry loop where each retry
    // is denied again (and the generic execute_command hint below would suggest
    // "break the command into smaller pieces" for a git commit).
    if err_lower.contains("canceled by user") || err_lower.contains("cancelled by user") {
        return Some(
            "The user declined or canceled this action, so this is not a tool error to fix. \
             Do not retry it or rephrase it; acknowledge the cancellation and either wait for \
             the user's direction or propose a different approach for them to approve."
                .to_string(),
        );
    }

    if tool_name == "apply_patch"
        && (err_lower.contains("no hunks found")
            || err_lower.contains("invalid hunk")
            || err_lower.contains("context mismatch")
            || err_lower.contains("ambiguous patch")
            || err_lower.contains("missing file_path")
            || err_lower.contains("missing patch")
            || err_lower.contains("patch target mismatch"))
    {
        // Give differentiated advice per error type, so the model does not keep making the same mistake after a generic hint
        let specific_hint = if err_lower.contains("context mismatch") {
            "Hunk context does not match the file. Re-read the file with `read_file` first, then build hunk context from the EXACT raw text (no line numbers, no truncation notices)."
        } else if err_lower.contains("ambiguous patch") {
            "Multiple locations match. Add more unique surrounding context lines (2–4 extra) so the tool can pin the exact location."
        } else if err_lower.contains("no hunks found") || err_lower.contains("invalid hunk") {
            "Patch could not be parsed. Use raw unified-diff format starting with `@@ -old_start,old_count +new_start,new_count @@` or the `*** Begin Patch` / `*** Update File:` envelope."
        } else if err_lower.contains("missing file_path") {
            "Provide `file_path` as a parameter, or wrap the patch in a `*** Begin Patch` / `*** Update File: <path>` envelope."
        } else if err_lower.contains("missing patch") {
            "`patch` must be a string, not a JSON object or array. Pass the patch text as a string value."
        } else if err_lower.contains("patch target mismatch") {
            "The `file_path` arg does not match the target in the envelope. Use consistent file paths, or omit `file_path` and let the envelope specify the target."
        } else {
            "Use raw unified-diff hunks or the `*** Begin Patch` envelope format. Re-read the file before building hunk context."
        };
        let write_file_hint = if tool_visible_in_current_turn(available_tool_names, "write_file") {
            " If replacing the whole file, use `write_file` instead."
        } else {
            ""
        };
        return Some(format!("Suggestion: {}", specific_hint) + write_file_hint);
    }

    if err_lower.contains("failed to parse arguments") || err_lower.contains("invalid type") {
        return Some(
            "Suggestion: fix the tool arguments to match the declared JSON schema before retrying."
                .to_string(),
        );
    }

    // Must run BEFORE the generic "not found" branch below: "Step 6 not found in the
    // active plan." matches both patterns, and a file-path hint would be misleading.
    if err_lower.contains("in the active plan") {
        // plan_update failures already carry the full rendered plan (plan_state/store.rs),
        // so a generic "verify the path or identifier" hint would be actively misleading:
        // Reuse a real step number or inspect without writing. Creating a new plan
        // is only appropriate when its structure changes, not for recovering context.
        return Some(
            "Suggestion: reuse an existing step number from the plan listed in the error, or use `plan_read` to inspect it without changes. Call `plan` only when the step list needs replacing. Plan state persists in the session assets and survives context compression."
                .to_string(),
        );
    }

    if tool_name == "command_session" && err_lower.contains("unknown command session") {
        return Some(
            "Suggestion: reuse a session id printed by `execute_command` as `[session ...]` in this agent session. Ids disappear after the process exits or is closed; start the command again if the session is gone."
                .to_string(),
        );
    }

    if err_lower.contains("no such file") || err_lower.contains("not found") {
        return Some(
            "Suggestion: verify the path or identifier first, or use a search/list tool to discover the correct target before retrying.".to_string(),
        );
    }

    if err_lower.contains("timeout") || err_lower.contains("timed out") {
        return Some(
            "Suggestion: retry once with a narrower query or a smaller scope. If it still fails, switch to another tool or ask the user.".to_string(),
        );
    }

    if tool_name == "execute_command" {
        let mut fallback = Vec::new();
        if tool_visible_in_current_turn(available_tool_names, "read_file") {
            fallback.push("read files (whole or precise line ranges) with `read_file`");
        }
        if tool_visible_in_current_turn(available_tool_names, "tree") {
            fallback.push("inspect directory layout with `tree`");
        }
        if !fallback.is_empty() {
            return Some(format!(
                "Suggestion: if this failure is intrinsic (not a transient I/O error), break the command into smaller pieces or {} instead of running shell just to inspect state.",
                fallback.join(", ")
            ));
        }
    }

    None
}

fn format_tool_error(
    tool_call: &ToolCall,
    err: &str,
    available_tool_names: Option<&FastSet<String>>,
) -> ToolResult {
    ToolResult {
        task_report: None,
        tool_call_id: tool_call.id.clone(),
        content: if let Some(hint) =
            remediation_hint(&tool_call.function.name, err, available_tool_names)
        {
            format!(
                "Error: {} failed: {}\n{}",
                tool_call.function.name, err, hint
            )
        } else {
            format!("Error: {} failed: {}", tool_call.function.name, err)
        },
    }
}

fn execute_prepared_tool_call(
    shared_mcp_client: &SharedMcpClient,
    tool_call: &ToolCall,
    prepared: &PreparedToolCall,
    observer: &mut Option<&mut dyn ToolExecutionObserver>,
) -> Result<ToolResult, String> {
    match &prepared.route {
        ToolRoute::Builtin => execute_prepared_builtin_tool_call(tool_call, prepared, |chunk| {
            if let Some(observer) = observer.as_deref_mut() {
                observer.on_tool_stream(tool_call, chunk);
            }
        }),
        ToolRoute::Mcp {
            server_name,
            tool_name,
        } => {
            // Execute through the shared live client: the prepared route comes
            // from a routing snapshot without server handles.
            let guard = shared_mcp_client
                .lock()
                .map_err(|_| "Shared MCP client poisoned".to_string())?;
            let content = guard.call_tool(server_name, tool_name, prepared.args.clone())?;
            Ok(ToolResult {
                task_report: None,
                tool_call_id: tool_call.id.clone(),
                content,
            })
        }
    }
}

fn execute_prepared_builtin_tool_call<F>(
    tool_call: &ToolCall,
    prepared: &PreparedToolCall,
    mut on_chunk: F,
) -> Result<ToolResult, String>
where
    F: FnMut(&[u8]),
{
    builtin_tools::execute_tool_call_with_args_streaming(
        &tool_call.id,
        &tool_call.function.name,
        &prepared.args,
        &mut on_chunk,
    )
}

fn record_tool_failure(tool_name: &str) {
    if let Ok(mut map) = TOOL_FAILURES.lock() {
        let counter = map.entry(tool_name.to_string()).or_insert(0);
        *counter = counter.saturating_add(1).min(100);
    }
}

fn classify_tool_error(err: &str) -> ToolFailureKind {
    let lower = err.to_ascii_lowercase();
    if lower.contains("failed to parse arguments")
        || lower.contains("invalid type")
        || lower.contains("missing '")
        || lower.contains("missing parameter")
    {
        return ToolFailureKind::Argument;
    }
    if lower.contains("permission denied")
        || lower.contains("not in the allowed whitelist")
        || lower.contains("not available in this turn's tool schema")
        || lower.contains("kernel tool-call quota")
        || lower.contains("forbidden")
    {
        return ToolFailureKind::Permission;
    }
    if lower.contains("canceled by user") || lower.contains("cancelled by user") {
        return ToolFailureKind::Canceled;
    }
    if lower.contains("timeout")
        || lower.contains("timed out")
        || lower.contains("temporar")
        || lower.contains("connection reset")
        || lower.contains("connection refused")
        || lower.contains("broken pipe")
        || lower.contains("eof")
        || lower.contains("dns")
        || lower.contains("unavailable")
        || lower.contains("rate limit")
    {
        return ToolFailureKind::Transient;
    }
    ToolFailureKind::Permanent
}

fn should_retry_once(route: &ToolRoute, tool_name: &str, err: &str) -> bool {
    if classify_tool_error(err) != ToolFailureKind::Transient {
        return false;
    }
    // Retry only explicitly registered idempotent builtins. Tool names do not
    // encode side effects: `knowledge_forget` contains "get" and
    // `read_mailbox` drains state, so neither may be replayed.
    matches!(route, ToolRoute::Builtin)
        && matches!(tool_retry_policy(tool_name), ToolRetryPolicy::RetrySafe)
}

fn execute_with_safe_retry<F>(
    route: &ToolRoute,
    tool_name: &str,
    mut exec: F,
) -> Result<ToolResult, String>
where
    F: FnMut() -> Result<ToolResult, String>,
{
    let mut result = exec();
    if let Err(err) = result.as_ref() {
        if should_retry_once(route, tool_name, err) {
            crate::ai::driver::print::print_line(&format!(
                "\r\x1b[2K{} (transient error; one safe retry)",
                crate::ai::driver::print::format_tool_status(
                    "Retry",
                    tool_name,
                    crate::ai::theme::current().accent_warn
                )
            ));
            result = exec();
        }
    }
    result
}

fn finalize_execution_result(
    session_id: &str,
    tool_call: &ToolCall,
    prepared: &PreparedToolCall,
    result: Result<ToolResult, String>,
    available_tool_names: Option<&FastSet<String>>,
    executed: bool,
    cached: bool,
) -> RunOneResult {
    let failure_kind = result.as_ref().err().map(|err| classify_tool_error(err));
    let run_result = match result {
        Ok(tool_result) => {
            if executed && !cached {
                store_tool_cache_result(
                    session_id,
                    tool_call,
                    &prepared.args,
                    &tool_result,
                    &prepared.cache_file_fingerprints,
                );
            }
            RunOneResult {
                tool_result,
                ok: true,
                executed,
                cached,
            }
        }
        Err(err) => RunOneResult {
            tool_result: format_tool_error(tool_call, &err, available_tool_names),
            ok: false,
            executed,
            cached,
        },
    };
    if run_result.executed && !run_result.ok {
        // Count only failures that reflect "tool reliability", so argument errors/user cancellation are not
        // wrongly treated as tool instability and degrade routing/penalties.
        if matches!(
            failure_kind,
            Some(ToolFailureKind::Transient | ToolFailureKind::Permanent)
        ) {
            record_tool_failure(&tool_call.function.name);
        }
    }
    run_result
}

fn print_run_status(
    tool_call: &ToolCall,
    run_result: &RunOneResult,
    observer: &Option<&mut dyn ToolExecutionObserver>,
) {
    if !crate::ai::driver::runtime_ctx::terminal_output_enabled() {
        return;
    }
    if observer
        .as_deref()
        .is_some_and(|obs| obs.tool_status_rendered_inline(tool_call))
    {
        return;
    }
    let name = &tool_call.function.name;
    let inline_file_target = format_tool_status_target(name, &tool_call.function.arguments);
    let with_file_target = |status_line: String| {
        if let Some(target) = inline_file_target.as_deref() {
            format_tool_status_with_file_target(status_line, target)
        } else {
            status_line
        }
    };

    if run_result.cached {
        crate::ai::driver::print::print_line(&with_file_target(format_tool_status_cached(name)));
    } else if !run_result.executed {
        crate::ai::driver::print::print_line(&with_file_target(format_tool_status_skipped(name)));
    } else if run_result.ok {
        // Executed tools overwrite the running status in place with `\r`, keeping one line.
        crate::ai::driver::print::print_line(&format!(
            "\r\x1b[2K{}",
            with_file_target(format_tool_status_completed(name))
        ));
    } else {
        crate::ai::driver::print::print_line(&format!(
            "\r\x1b[2K{}",
            with_file_target(format_tool_status_failed(name))
        ));
    }

    // Some tools' output has high visibility value for the user, so echo it to the terminal as well.
    // Which tools echo is controlled by the `ToolDisplayConfig` each tool submits,
    // so this code does not know specific tool names, easing future extension.
    if run_result.ok || run_result.cached {
        echo_tool_args(name, &tool_call.function.arguments);
    }
    if run_result.ok {
        echo_tool_output(
            name,
            &run_result.tool_result.content,
            &tool_call.function.arguments,
        );
    }
}

fn reserve_current_process_tool_call_budget(tool_call: &ToolCall) -> Result<(), RunOneResult> {
    use aios_kernel::primitives::{ResourceUsageDelta, RlimitDim, RlimitVerdict};

    let Ok(guard) = GLOBAL_OS.lock() else {
        return Ok(());
    };
    let Some(os_arc) = guard.as_ref() else {
        return Ok(());
    };
    let Ok(mut os) = os_arc.lock() else {
        return Ok(());
    };
    let Some(pid) = os.current_process_id() else {
        return Ok(());
    };

    match os.rlimit_check(
        pid,
        &ResourceUsageDelta {
            tool_calls: 1,
            ..Default::default()
        },
    ) {
        RlimitVerdict::Exceeded {
            dimension: RlimitDim::ToolCalls,
            used,
            limit,
        } => Err(RunOneResult {
            tool_result: ToolResult {
                task_report: None,
                tool_call_id: tool_call.id.clone(),
                content: format!(
                    "Error: tool '{}' would exceed the kernel tool-call quota (used={} limit={}).",
                    tool_call.function.name, used, limit
                ),
            },
            ok: false,
            executed: false,
            cached: false,
        }),
        _ => {
            os.increment_tool_calls_used_for(pid);
            Ok(())
        }
    }
}

fn subagent_tool_phase(tool_name: &str, args: &Value) -> String {
    let target = args
        .get("file_path")
        .or_else(|| args.get("path"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty());
    match target {
        Some(target) => format!("using {tool_name} · {target}"),
        None => format!("using {tool_name}"),
    }
}

fn rejected_decision(tool_call: &ToolCall, content: String) -> RunOneResult {
    RunOneResult {
        tool_result: ToolResult {
            task_report: None,
            tool_call_id: tool_call.id.clone(),
            content,
        },
        ok: false,
        executed: false,
        cached: false,
    }
}

fn verify_prepared_decision(
    tool_call: &ToolCall,
    prepared: &mut PreparedToolCall,
) -> Result<Option<VerifiedDecision>, RunOneResult> {
    if !matches!(prepared.route, ToolRoute::Builtin) {
        return Ok(None);
    }
    // `decision_receipt` is intentionally not registered here: it bootstraps verification.
    let Some(policy) = builtin_tools::registry::common::irreversible_tool(&tool_call.function.name)
    else {
        return Ok(None);
    };
    builtin_tools::decision_receipts::verify_before_dispatch(policy, &mut prepared.args)
        .map(Some)
        .map_err(|content| rejected_decision(tool_call, content))
}

/// Model-backed distillation uses the same preflight and budget as synchronous tools.
pub(super) async fn run_session_distill(
    app: &crate::ai::types::App,
    mcp_client: &McpClient,
    session_id: &str,
    tool_call: &ToolCall,
    allowed_tool_names: &FastSet<String>,
) -> RunOneResult {
    let mut prepared = match prepare_tool_call(mcp_client, tool_call, Some(allowed_tool_names)) {
        Ok(prepared) => prepared,
        Err(tool_result) => {
            return RunOneResult {
                tool_result,
                ok: false,
                executed: false,
                cached: false,
            };
        }
    };
    if let Err(result) = confirm_tool_execution(tool_call, &prepared.args) {
        return result;
    }
    if let Some(result) = process_tool_denial(tool_call) {
        return result;
    }
    if let Err(result) = verify_prepared_decision(tool_call, &mut prepared) {
        return result;
    }
    if let Err(result) = reserve_current_process_tool_call_budget(tool_call) {
        return result;
    }
    let result = crate::ai::tools::session_distill_tools::execute_with_app(app, &prepared.args)
        .await
        .map(|content| ToolResult {
            task_report: None,
            tool_call_id: tool_call.id.clone(),
            content,
        });
    finalize_execution_result(
        session_id,
        tool_call,
        &prepared,
        result,
        Some(allowed_tool_names),
        true,
        false,
    )
}

fn process_tool_denial(tool_call: &ToolCall) -> Option<RunOneResult> {
    let guard = GLOBAL_OS.lock().ok()?;
    let os = guard.as_ref()?.lock().ok()?;
    let proc = os.get_process(os.current_process_id()?)?;
    if proc.allowed_tools.is_empty() || proc.allowed_tools.contains(&tool_call.function.name) {
        return None;
    }
    Some(RunOneResult {
        tool_result: ToolResult {
            task_report: None,
            tool_call_id: tool_call.id.clone(),
            content: format!(
                "Error: tool '{}' is not in the allowed whitelist for this process.",
                tool_call.function.name
            ),
        },
        ok: false,
        executed: false,
        cached: false,
    })
}

fn run_one(
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    session_id: &str,
    tool_call: &ToolCall,
    allowed_tool_names: Option<&FastSet<String>>,
    observer: &mut Option<&mut dyn ToolExecutionObserver>,
) -> (ToolRoute, RunOneResult) {
    let ((route, mut result), report) =
        crate::ai::tools::task_tools::capture_task_report(&tool_call.function.name, || {
            run_one_inner(
                mcp_client,
                shared_mcp_client,
                session_id,
                tool_call,
                allowed_tool_names,
                observer,
            )
        });
    if let Some(mut report) = report {
        if !result.ok {
            report.record_execution_error(&result.tool_result.content);
        }
        result.tool_result.task_report = Some(report);
    }
    (route, result)
}

fn run_one_inner(
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    session_id: &str,
    tool_call: &ToolCall,
    allowed_tool_names: Option<&FastSet<String>>,
    observer: &mut Option<&mut dyn ToolExecutionObserver>,
) -> (ToolRoute, RunOneResult) {
    if let Some(observer) = observer.as_deref_mut() {
        observer.on_tool_dispatched(tool_call);
    }
    let mut prepared = match prepare_tool_call(mcp_client, tool_call, allowed_tool_names) {
        Ok(prepared) => prepared,
        Err(tool_result) => {
            return (
                route_tool_call(mcp_client, &tool_call.function.name),
                RunOneResult {
                    tool_result,
                    ok: false,
                    executed: true,
                    cached: false,
                },
            );
        }
    };

    if let Err(result) = confirm_tool_execution(tool_call, &prepared.args) {
        return (prepared.route, result);
    }

    let side_note = tool_call.function.name == "send_side_note";
    if !side_note && let Some(result) = process_tool_denial(tool_call) {
        return (prepared.route, result);
    }
    // Check at the individual dispatch, after permissions and earlier batch calls.
    let decision = match verify_prepared_decision(tool_call, &mut prepared) {
        Ok(decision) => decision,
        Err(result) => return (prepared.route, result),
    };

    // Handle lead-agent side notes directly, without an MCP round trip.
    if side_note {
        let res = crate::ai::tools::service::side_note::handle_send_side_note(
            &tool_call.id,
            &prepared.args,
        );
        let run_result = finalize_execution_result(
            session_id,
            tool_call,
            &prepared,
            res,
            allowed_tool_names,
            true,
            false,
        );
        return (prepared.route, run_result);
    }

    if decision.is_none() {
        prepared.cache_file_fingerprints =
            collect_tool_cache_file_fingerprints(&tool_call.function.name, &prepared.args);
        if let Some(tool_result) = load_cached_tool_result_with_fingerprints(
            session_id,
            tool_call,
            &prepared.args,
            &prepared.cache_file_fingerprints,
        ) {
            return (
                prepared.route,
                RunOneResult {
                    tool_result,
                    ok: true,
                    executed: false,
                    cached: true,
                },
            );
        }
    }

    let progress = subagent_tool_phase(&tool_call.function.name, &prepared.args);
    crate::ai::driver::runtime_ctx::publish_subagent_phase(&progress);

    if crate::ai::driver::runtime_ctx::terminal_output_enabled() {
        let running = format_tool_status_running(&tool_call.function.name);
        let row = match format_tool_status_target(
            &tool_call.function.name,
            &tool_call.function.arguments,
        ) {
            Some(target) => format_tool_status_with_file_target(running, &target),
            None => running,
        };
        if crate::ai::driver::runtime_ctx::stdout_is_terminal() {
            // Keep the line open so completion can replace it with a carriage return.
            crate::ai::stream::side_note_input::print_output_fragment(&row);
        } else {
            // A pipe consumer reads whole lines. Without the newline the running
            // marker only surfaces when the completion row arrives, so a remote
            // client learns about a tool after it finished instead of when it
            // started, and a long tool looks like a dead stream.
            crate::ai::driver::print::print_line(&row);
        }
        let _ = std::io::stdout().flush();
    }

    if let Err(run_result) = reserve_current_process_tool_call_budget(tool_call) {
        return (prepared.route, run_result);
    }

    if let Some(observer) = observer.as_deref_mut() {
        observer.on_tool_started(tool_call);
    }

    let result = if let Some(decision) = decision {
        // The start callback and dispatch setup can run after the first check.
        // Re-resolve and bind the observed identity to the actual executor here.
        let authorized = match decision.authorize_execution(&prepared.args) {
            Ok(authorized) => authorized,
            Err(content) => return (prepared.route, rejected_decision(tool_call, content)),
        };
        builtin_tools::registry::common::execute_authorized_tool_call(&tool_call.id, authorized)
    } else {
        execute_with_safe_retry(&prepared.route, &tool_call.function.name, || {
            execute_prepared_tool_call(shared_mcp_client, tool_call, &prepared, observer)
        })
    };
    let run_result = finalize_execution_result(
        session_id,
        tool_call,
        &prepared,
        result,
        allowed_tool_names,
        true,
        false,
    );

    (prepared.route, run_result)
}

pub(super) fn execute_tool_calls(
    session_id: &str,
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    tool_calls: &[ToolCall],
    allowed_tool_names: Option<&FastSet<String>>,
    observer: Option<&mut dyn ToolExecutionObserver>,
) -> Result<ExecuteToolCallsResult, Box<dyn Error>> {
    if tokio::runtime::Handle::try_current().is_ok() {
        return tokio::task::block_in_place(|| {
            execute_tool_calls_inner(
                session_id,
                mcp_client,
                shared_mcp_client,
                tool_calls,
                allowed_tool_names,
                observer,
            )
        });
    }
    execute_tool_calls_inner(
        session_id,
        mcp_client,
        shared_mcp_client,
        tool_calls,
        allowed_tool_names,
        observer,
    )
}

fn execute_tool_calls_inner(
    session_id: &str,
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    tool_calls: &[ToolCall],
    allowed_tool_names: Option<&FastSet<String>>,
    mut observer: Option<&mut dyn ToolExecutionObserver>,
) -> Result<ExecuteToolCallsResult, Box<dyn Error>> {
    let mut executed_tool_calls = Vec::with_capacity(tool_calls.len());
    let mut tool_results = Vec::with_capacity(tool_calls.len());
    let mut cached_hits = Vec::with_capacity(tool_calls.len());
    let mut execution_outcomes = Vec::with_capacity(tool_calls.len());
    let mut pre_dispatch_error_ids = FastSet::default();
    let mut had_error = false;
    let execution_cwd = crate::ai::driver::runtime_ctx::effective_cwd()
        .map(|path| path.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut idx = 0usize;
    while idx < tool_calls.len() {
        if crate::ai::tools::registry::common::is_tool_cancel_requested() {
            if crate::ai::driver::runtime_ctx::terminal_output_enabled() {
                for deferred in &tool_calls[idx..] {
                    crate::ai::driver::print::print_line(&format_tool_status_deferred(
                        &deferred.function.name,
                    ));
                }
            }
            break;
        }

        // When the model emits several read-only, side-effect-free tool calls that never trigger a barrier
        // in one round, execute these consecutive calls in parallel to reduce latency.
        //
        // Exception: source-grounding tools like `read_file` must be forced
        // serial. Local execution is fast, but the returned payload is large and expensive to put into context; if run
        // in parallel in the same round, it easily amplifies the evidence surface, strains the history budget, and induces the model to "read more"
        // instead of converging on existing evidence. Any tool with side effects / requiring a barrier / streaming output
        // also stays on the original sequential path.
        let batch_len = parallel_safe_batch_len(mcp_client, &tool_calls[idx..]);
        if batch_len >= 2 {
            let batch = &tool_calls[idx..idx + batch_len];
            for tool_call in batch.iter() {
                crate::ai::driver::hooks::run_lifecycle_hook(
                    crate::ai::driver::hooks::HookEvent::BeforeTool,
                    Some(&tool_call.function.name),
                    None,
                );
            }
            let batch_results = run_parallel_readonly_batch(
                mcp_client,
                shared_mcp_client,
                session_id,
                batch,
                allowed_tool_names,
                &mut observer,
            );
            for (tool_call, (route, run_result)) in batch.iter().zip(batch_results.into_iter()) {
                executed_tool_calls.push(tool_call.clone());
                cached_hits.push(run_result.cached);
                execution_outcomes.push(Some(tool_execution_outcome(
                    session_id,
                    &execution_cwd,
                    &route,
                    tool_call,
                    run_result.ok,
                )));
                notify_tool_finished(&mut observer, tool_call, &run_result);
                print_run_status(tool_call, &run_result, &observer);
                crate::ai::driver::hooks::run_lifecycle_hook(
                    crate::ai::driver::hooks::HookEvent::AfterTool,
                    Some(&tool_call.function.name),
                    Some(run_result.ok),
                );
                tool_results.push(run_result.tool_result);
                had_error |= !run_result.ok;
            }
            idx += batch_len;
            continue;
        }

        let tool_call = &tool_calls[idx];
        let is_last = idx + 1 >= tool_calls.len();
        crate::ai::driver::hooks::run_lifecycle_hook(
            crate::ai::driver::hooks::HookEvent::BeforeTool,
            Some(&tool_call.function.name),
            None,
        );
        let (route, run_result) = run_one(
            mcp_client,
            shared_mcp_client,
            session_id,
            tool_call,
            allowed_tool_names,
            &mut observer,
        );
        let should_barrier = barrier::should_barrier_after(
            &route,
            tool_call,
            run_result.ok,
            &run_result.tool_result.content,
        );

        executed_tool_calls.push(tool_call.clone());
        cached_hits.push(run_result.cached);
        // Receipt rejection is per call: preserve the aligned error result but
        // omit its execution outcome. Unrelated siblings keep their normal dispatch.
        let rejected_irreversible = matches!(route, ToolRoute::Builtin)
            && !run_result.executed
            && builtin_tools::registry::common::irreversible_tool(&tool_call.function.name)
                .is_some();
        if rejected_irreversible && !run_result.ok {
            pre_dispatch_error_ids.insert(tool_call.id.clone());
        }
        execution_outcomes.push((!rejected_irreversible).then(|| {
            tool_execution_outcome(session_id, &execution_cwd, &route, tool_call, run_result.ok)
        }));
        notify_tool_finished(&mut observer, tool_call, &run_result);
        print_run_status(tool_call, &run_result, &observer);
        crate::ai::driver::hooks::run_lifecycle_hook(
            crate::ai::driver::hooks::HookEvent::AfterTool,
            Some(&tool_call.function.name),
            Some(run_result.ok),
        );
        tool_results.push(run_result.tool_result);
        had_error |= !run_result.ok;

        if should_barrier && !is_last {
            if crate::ai::driver::runtime_ctx::terminal_output_enabled() {
                for deferred in &tool_calls[idx + 1..] {
                    crate::ai::driver::print::print_line(&format_tool_status_deferred(
                        &deferred.function.name,
                    ));
                }
            }
            break;
        }

        if crate::ai::tools::registry::common::is_tool_cancel_requested() {
            if crate::ai::driver::runtime_ctx::terminal_output_enabled() {
                for deferred in &tool_calls[idx + 1..] {
                    crate::ai::driver::print::print_line(&format_tool_status_deferred(
                        &deferred.function.name,
                    ));
                }
            }
            break;
        }
        idx += 1;
    }

    Ok(ExecuteToolCallsResult {
        executed_tool_calls,
        tool_results,
        cached_hits,
        execution_outcomes,
        pre_dispatch_error_ids,
        had_error,
    })
}

fn tool_execution_outcome(
    session_id: &str,
    cwd: &str,
    route: &ToolRoute,
    tool_call: &ToolCall,
    succeeded: bool,
) -> ToolExecutionOutcome {
    fn canonicalize_json(value: Value) -> Value {
        match value {
            Value::Array(values) => {
                Value::Array(values.into_iter().map(canonicalize_json).collect())
            }
            Value::Object(values) => {
                let mut entries = values.into_iter().collect::<Vec<_>>();
                entries.sort_by(|left, right| left.0.cmp(&right.0));
                Value::Object(
                    entries
                        .into_iter()
                        .map(|(key, value)| (key, canonicalize_json(value)))
                        .collect(),
                )
            }
            scalar => scalar,
        }
    }

    let arguments = serde_json::from_str::<Value>(&tool_call.function.arguments)
        .map(canonicalize_json)
        .map(|value| json!({ "json": value }))
        .unwrap_or_else(|_| json!({ "raw": tool_call.function.arguments }));
    let route = match route {
        ToolRoute::Builtin => json!({ "kind": "builtin" }),
        ToolRoute::Mcp {
            server_name,
            tool_name,
        } => json!({
            "kind": "mcp",
            "server": server_name,
            "tool": tool_name,
        }),
    };
    let execution_signature = json!({
        "version": 1,
        "session": session_id,
        "cwd": cwd,
        "route": route,
        "tool": tool_call.function.name,
        "arguments": arguments,
    })
    .to_string();

    ToolExecutionOutcome {
        tool_call_id: tool_call.id.clone(),
        execution_signature,
        succeeded,
    }
}

/// Limit: concurrency of one batch of parallel read-only tools, avoiding thread exhaustion when the model issues dozens of calls at once.
const PARALLEL_READONLY_MAX_CONCURRENCY: usize = 8;

/// A tool may run in a parallel batch only when its registered policy is
/// [`ToolParallelPolicy::ReadOnly`], it routes to a builtin implementation,
/// and it can never trigger a barrier. Side effects are therefore declared
/// next to the tool registration instead of inferred from its name.
///
/// `read_file` stays serial by explicit registration: the execution itself
/// is cheap, but returning several precise evidence blocks at once floods the
/// context and disrupts the locate -> read -> judge -> edit convergence path.
///
/// MCP tools (always barriers), mutating tools, commands, and subagent /
/// async task tools are excluded, so a parallel batch is semantically
/// equivalent to sequential execution; only latency changes.
fn is_parallel_safe_tool_call(mcp_client: &McpClient, tool_call: &ToolCall) -> bool {
    let name = &tool_call.function.name;
    if !matches!(tool_parallel_policy(name), ToolParallelPolicy::ReadOnly) {
        return false;
    }
    let route = route_tool_call(mcp_client, name);
    if !matches!(route, ToolRoute::Builtin) {
        return false;
    }
    barrier::rule_is_never(&route, name)
}

/// Returns the number of consecutive parallelizable tools from the head of the slice (capped by the concurrency limit).
fn parallel_safe_batch_len(mcp_client: &McpClient, tool_calls: &[ToolCall]) -> usize {
    let mut len = 0usize;
    for tool_call in tool_calls {
        if len >= PARALLEL_READONLY_MAX_CONCURRENCY {
            break;
        }
        if !is_parallel_safe_tool_call(mcp_client, tool_call) {
            break;
        }
        len += 1;
    }
    len
}

/// Run read-only calls on scoped threads and return results in input order.
/// Publish dispatched/started callbacks before workers run without observers;
/// the caller publishes finished callbacks in input order after joining.
fn run_parallel_readonly_batch(
    mcp_client: &McpClient,
    shared_mcp_client: &SharedMcpClient,
    session_id: &str,
    batch: &[ToolCall],
    allowed_tool_names: Option<&FastSet<String>>,
    observer: &mut Option<&mut dyn ToolExecutionObserver>,
) -> Vec<(ToolRoute, RunOneResult)> {
    // Publish boundaries in input order before workers run without an observer.
    if let Some(observer) = observer.as_deref_mut() {
        for tool_call in batch {
            observer.on_tool_dispatched(tool_call);
            observer.on_tool_started(tool_call);
        }
    }

    // Batch threads are raw OS threads created by `std::thread::scope`; tokio task-local
    // `DRIVER_CTX` is not visible on them. Capture the context in the driver task first, then install
    // it as a fallback on each batch thread; otherwise read-only tools that depend on session context (e.g. search_overflow resolving
    // the session assets directory) fail hard when run in parallel batches.
    let batch_ctx = crate::ai::driver::runtime_ctx::try_current();
    std::thread::scope(|scope| {
        let handles: Vec<_> = batch
            .iter()
            .map(|tool_call| {
                let ctx = batch_ctx.clone();
                scope.spawn(move || {
                    let _ctx_fallback = ctx.as_ref().map(|driver_ctx| {
                        crate::ai::driver::runtime_ctx::DriverCtxThreadFallback::install(Some(
                            std::sync::Arc::clone(driver_ctx),
                        ))
                    });
                    let mut no_observer: Option<&mut dyn ToolExecutionObserver> = None;
                    run_one(
                        mcp_client,
                        shared_mcp_client,
                        session_id,
                        tool_call,
                        allowed_tool_names,
                        &mut no_observer,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .zip(batch.iter())
            .map(|(h, tool_call)| {
                h.join().unwrap_or_else(|_| {
                    (
                        ToolRoute::Builtin,
                        RunOneResult {
                            tool_result: ToolResult {
                                task_report: None,
                                tool_call_id: tool_call.id.clone(),
                                content: "Error: parallel tool execution thread panicked"
                                    .to_string(),
                            },
                            ok: false,
                            executed: true,
                            cached: false,
                        },
                    )
                })
            })
            .collect()
    })
}

fn notify_tool_finished(
    observer: &mut Option<&mut dyn ToolExecutionObserver>,
    tool_call: &ToolCall,
    run_result: &RunOneResult,
) {
    if let Some(observer) = observer.as_deref_mut() {
        observer.on_tool_finished(tool_call, run_result);
    }
}

#[cfg(test)]
fn load_cached_tool_result(
    session_id: &str,
    tool_call: &ToolCall,
    args: &Value,
) -> Option<ToolResult> {
    let current = collect_tool_cache_file_fingerprints(&tool_call.function.name, args);
    load_cached_tool_result_with_fingerprints(session_id, tool_call, args, &current)
}

fn load_cached_tool_result_with_fingerprints(
    session_id: &str,
    tool_call: &ToolCall,
    args: &Value,
    current: &[CachedFileFingerprint],
) -> Option<ToolResult> {
    if current.is_empty() {
        return None;
    }
    let source = format!("session:{session_id}");
    let cache_key = build_tool_cache_key(&tool_call.function.name, args);
    let store = MemoryStore::from_env_or_config();
    let entries = store.recent(TOOL_CACHE_RECENT_LIMIT).ok()?;
    for entry in entries {
        if entry.category != "tool_cache" {
            continue;
        }
        if !is_tool_cache_entry_fresh(&entry) {
            continue;
        }
        if entry.source.as_deref() != Some(source.as_str()) {
            continue;
        }
        if entry.tags.first().map(String::as_str) != Some(tool_call.function.name.as_str()) {
            continue;
        }
        if entry.tags.get(1).map(String::as_str) != Some(cache_key.as_str()) {
            continue;
        }
        if entry.note.len() > MAX_NOTE_BYTES {
            continue;
        }
        let Ok(payload) = serde_json::from_str::<ToolCachePayload>(&entry.note) else {
            // Older entries may contain JSON cut off by the memory note cap.
            continue;
        };
        if payload.tool_name != tool_call.function.name || payload.args != *args {
            continue;
        }
        if payload.file_fingerprints != current {
            continue;
        }
        return Some(ToolResult {
            task_report: None,
            tool_call_id: tool_call.id.clone(),
            content: payload.result,
        });
    }
    None
}

fn is_tool_cache_entry_fresh(entry: &AgentMemoryEntry) -> bool {
    let Ok(timestamp) = DateTime::parse_from_rfc3339(&entry.timestamp) else {
        return false;
    };
    let timestamp = timestamp.with_timezone(&Utc);
    Utc::now().signed_duration_since(timestamp) <= Duration::minutes(TOOL_CACHE_TTL_MINUTES)
}

fn store_tool_cache_result(
    session_id: &str,
    tool_call: &ToolCall,
    args: &Value,
    tool_result: &ToolResult,
    expected_fingerprints: &[CachedFileFingerprint],
) {
    if expected_fingerprints.is_empty() {
        return;
    }
    if tool_result.content.trim().is_empty() || tool_result.content.starts_with("Error:") {
        return;
    }
    // Bind the returned snapshot to both sides of execution. If a writer changed the source
    // after dispatch, a post-read digest alone could certify an older rendered result as current.
    let current = collect_tool_cache_file_fingerprints(&tool_call.function.name, args);
    if current != expected_fingerprints {
        return;
    }
    let payload = ToolCachePayload {
        tool_name: tool_call.function.name.clone(),
        args: args.clone(),
        result: tool_result.content.clone(),
        file_fingerprints: current,
    };
    let Ok(note) = serde_json::to_string(&payload) else {
        return;
    };
    // Include JSON escaping, arguments, and fingerprints in the storage budget.
    // A miss is safer than caching a shortened result or an unparseable note.
    if note.len() > MAX_NOTE_BYTES {
        return;
    }
    let cache_key = build_tool_cache_key(&tool_call.function.name, args);
    let entry = AgentMemoryEntry {
        id: None,
        timestamp: Local::now().to_rfc3339(),
        category: "tool_cache".to_string(),
        note,
        tags: vec![tool_call.function.name.clone(), cache_key],
        source: Some(format!("session:{session_id}")),
        distilled: None,
        priority: Some(80),
        owner_pid: None,
        owner_pgid: None,
        image_path: None,
        // Tool outputs cached verbatim; no model produced this content.
        model: None,
    };
    let store = MemoryStore::from_env_or_config();
    let _ = store.append(&entry);
    store.maintain_after_append();
}

/// Name-based eligibility for the `read_file` result cache only.
///
/// Do not reuse this for retry or parallel policy: side effects are not
/// encoded in tool names. Those decisions live in explicit registry metadata.
fn is_cacheable_tool_name(name: &str) -> bool {
    if builtin_tools::registry::common::irreversible_tool(name).is_some() {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    let mutating = [
        "create",
        "delete",
        "remove",
        "update",
        "write",
        "save",
        "append",
        "insert",
        "rename",
        "move",
        "install",
        "run",
        "execute",
        "oauth",
        "open_browser",
        "report_event",
        "memory",
        "kill_terminal",
        "edit",
        "apply_patch",
    ];
    if mutating.iter().any(|needle| lower.contains(needle)) {
        return false;
    }
    let reusable = [
        "search", "find", "read", "get", "list", "view", "fetch", "export",
    ];
    reusable.iter().any(|needle| lower.contains(needle))
}

fn should_store_or_load_tool_cache(tool_name: &str, args: &Value) -> bool {
    if !is_cacheable_tool_name(tool_name) {
        return false;
    }
    // Only read_file has verifiable source content. Search, directory, and MCP results
    // depend on external state and cannot be replayed without their own validation contract.
    tool_cache_file_path(tool_name, args)
        .and_then(|path| fs::metadata(path).ok())
        .is_some_and(|metadata| metadata.is_file())
}

fn build_tool_cache_key(name: &str, args: &Value) -> String {
    use sha2::{Digest, Sha256};
    let args_json = serde_json::to_string(args).unwrap_or_else(|_| args.to_string());
    let digest = Sha256::digest(format!("{name}\n{args_json}").as_bytes());
    let mut s = String::with_capacity(32);
    for b in &digest[..16] {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

#[cfg(test)]
fn tool_cache_validation_matches(payload: &ToolCachePayload) -> bool {
    let current = collect_tool_cache_file_fingerprints(&payload.tool_name, &payload.args);
    !current.is_empty() && current == payload.file_fingerprints
}

fn collect_tool_cache_file_fingerprints(
    tool_name: &str,
    args: &Value,
) -> Vec<CachedFileFingerprint> {
    if !should_store_or_load_tool_cache(tool_name, args) {
        return Vec::new();
    }
    tool_cache_file_path(tool_name, args)
        .and_then(|path| cached_file_fingerprint_for_path(&path, args))
        .into_iter()
        .collect()
}

fn tool_cache_file_path(tool_name: &str, args: &Value) -> Option<PathBuf> {
    let path = match tool_name {
        TOOL_CACHE_READ_FILE_TOOL => args
            .get("file_path")
            .or_else(|| args.get("path"))
            .and_then(Value::as_str),
        _ => None,
    };
    let store = builtin_tools::storage::file_store::FileStore::new(PathBuf::from(path?));
    store.validate_read_access().ok()?;
    Some(store.path().to_path_buf())
}

fn cached_file_fingerprint_for_path(path: &Path, args: &Value) -> Option<CachedFileFingerprint> {
    use builtin_tools::service::file::{FULL_READ_MAX_BYTES, WINDOW_READ_CHUNK_BYTES};
    use sha2::{Digest, Sha256};

    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let modified_ms = meta
        .modified()
        .ok()
        .and_then(|mtime| mtime.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis().min(u64::MAX as u128) as u64);

    // Small reads render exact totals, so their entire source influences the result. Large
    // reads only depend on the prefix through the requested window plus a continuation probe.
    // Hash those bytes with the reader's shared bounds to retain stable large-file cache reuse
    // without allocating the whole source or scanning an unrelated multi-GB tail.
    let mut remaining_lines = (meta.len() > FULL_READ_MAX_BYTES).then(|| {
        let offset = args["offset"].as_u64().unwrap_or(1) as usize;
        let limit = args["limit"].as_u64().unwrap_or(200) as usize;
        offset.saturating_sub(1).saturating_add(limit)
    });
    let mut file = fs::File::open(path).ok()?;
    let mut buffer = vec![0; WINDOW_READ_CHUNK_BYTES];
    let mut digest = Sha256::new();
    let mut validated_bytes = 0u64;
    let mut probe = false;
    loop {
        // Fill the chunk even when read returns short: service ranges use byte boundaries,
        // and validating less than its last chunk could miss bytes that affect UTF-8 decoding.
        let mut filled = 0;
        while filled < buffer.len() {
            let read = file.read(&mut buffer[filled..]).ok()?;
            if read == 0 {
                break;
            }
            filled += read;
        }
        if filled == 0 {
            break;
        }
        let bytes = &buffer[..filled];
        digest.update(bytes);
        validated_bytes += filled as u64;
        if probe {
            break;
        }
        if let Some(lines) = remaining_lines.as_mut() {
            *lines = lines.saturating_sub(bytes.iter().filter(|&&byte| byte == b'\n').count());
            probe = *lines == 0;
        }
    }
    let current_meta = fs::metadata(path).ok()?;
    if current_meta.len() != meta.len() || current_meta.modified().ok() != meta.modified().ok() {
        return None;
    }
    let content_sha256 = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Some(CachedFileFingerprint {
        path: path.display().to_string(),
        size: meta.len(),
        modified_ms,
        content_sha256: Some(content_sha256),
        validated_bytes,
    })
}

#[cfg(test)]
mod tests;
