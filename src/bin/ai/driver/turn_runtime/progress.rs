// Tool-result classification, target tracking, and progress fingerprints.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ToolResultProgressStatus {
    Success,
    Failure,
    Running,
    Unknown,
    DedupOnly,
    BlockedOutsideWorkspace(String),
}

/// Strip tool-owned notes before interpreting the command result envelope.
/// Stop at the first payload line so stdout cannot impersonate session metadata.
fn command_result_payload(mut text: &str) -> &str {
    text = text.trim_start();
    while text.starts_with("Note:") {
        text = text
            .split_once('\n')
            .map_or("", |(_, rest)| rest)
            .trim_start();
    }
    text
}

pub(in crate::ai::driver::turn_runtime) fn command_session_result(
    text: &str,
) -> Option<(Option<&str>, ToolResultProgressStatus)> {
    // Registry check recording and dispatcher persistence wrap Err bodies.
    // Keep session identity available for failures with unread buffered output.
    let text = text.trim_start();
    let text = text
        .strip_prefix("Error: execute_command failed: ")
        .or_else(|| text.strip_prefix("Error: command_session failed: "))
        .or_else(|| text.strip_prefix("Error: "))
        .unwrap_or(text);
    let mut lines = command_result_payload(text).lines();
    let mut header = lines.next()?;
    let failed_exit = header.starts_with("Exit code:");
    if failed_exit {
        header = lines.next()?;
    }
    let id = header
        .strip_prefix("[session ")
        .and_then(|id| id.strip_suffix(']'));
    let status = if id.is_some() {
        lines.next().unwrap_or_default()
    } else {
        header
    };
    let outcome = if failed_exit {
        ToolResultProgressStatus::Failure
    } else if status == "[command session running]" {
        ToolResultProgressStatus::Running
    } else if status == "[command session exited: exit code 0]" {
        ToolResultProgressStatus::Success
    } else if status.starts_with("[command session exited:") {
        ToolResultProgressStatus::Failure
    } else if id.is_some() {
        ToolResultProgressStatus::Unknown
    } else {
        return None;
    };
    Some((id, outcome))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_status_dispatcher_errors_preserve_session_identity() {
        for prefix in [
            "Error: execute_command failed: ",
            "Error: command_session failed: ",
            "Error: ",
        ] {
            let text = format!(
                "{prefix}Note: command guidance\n\
                 Exit code: 7\n[session cmd-failed]\n\
                 [command session exited: exit code 7]\nstdout:\npartial\n\
                 [session exited; more buffered output pending; poll again]\n"
            );
            assert_eq!(
                command_session_result(&text),
                Some((Some("cmd-failed"), ToolResultProgressStatus::Failure))
            );
            assert_eq!(
                classify_tool_result_progress(&text),
                ToolResultProgressStatus::Failure
            );

            let blocked = format!("{prefix}Command blocked: timeout");
            assert_eq!(command_session_result(&blocked), None);
            assert_eq!(
                classify_tool_result_progress(&blocked),
                ToolResultProgressStatus::Failure
            );
            assert_eq!(
                command_session_result(&format!("stdout:\n{text}")),
                None,
                "stdout must not impersonate a dispatcher envelope"
            );
        }
    }
}

pub(crate) fn classify_tool_result_progress(text: &str) -> ToolResultProgressStatus {
    let text = command_result_payload(text);
    if let Some(path) = blocked_outside_workspace_path(text) {
        return ToolResultProgressStatus::BlockedOutsideWorkspace(path);
    }
    if let Some(path) = write_blocked_outside_root_path(text) {
        return ToolResultProgressStatus::BlockedOutsideWorkspace(path);
    }
    if is_dedup_only_tool_result(text) {
        return ToolResultProgressStatus::DedupOnly;
    }
    if let Some((_, status)) = command_session_result(text) {
        return status;
    }
    if text.starts_with("Error:") || text.starts_with("Exit code:") {
        return ToolResultProgressStatus::Failure;
    }
    ToolResultProgressStatus::Success
}

pub(super) fn is_dedup_only_tool_result(text: &str) -> bool {
    let text = text.trim_start();
    text.starts_with("[deduped:") || text.starts_with("[overlap dedup:")
}

/// Parses the rejected target path from a sandbox out-of-bounds rejection message from `write_file` / `apply_patch`.
///
/// The message looks like `... Write blocked: path '/abs/path' is outside the allowed write
/// directory ...`. Parallel to `blocked_outside_workspace_path` (the command-level
/// rejection for execute_command): normalize "repeatedly writing the same rejected path" into a stable target so the target-repeat loop
/// guard catches it within a few rounds instead of letting the model retry the same path indefinitely.
pub(super) fn write_blocked_outside_root_path(text: &str) -> Option<String> {
    let marker = "Write blocked: path '";
    let rest = text.split_once(marker)?.1;
    let path = rest.split_once('\'').map(|(path, _)| path)?.trim();
    (!path.is_empty()).then(|| normalize_path_like_token(path))
}

pub(super) fn blocked_outside_workspace_path(text: &str) -> Option<String> {
    let marker = "Command blocked: command references path ";
    let rest = text.split_once(marker)?.1;
    if let Some((_, after_resolves)) = rest.split_once(" (resolves to ") {
        let resolved = after_resolves
            .split_once(") which is outside")
            .map(|(path, _)| path)
            .or_else(|| after_resolves.split_once(')').map(|(path, _)| path))?
            .trim();
        if !resolved.is_empty() {
            return Some(normalize_path_like_token(resolved));
        }
    }

    let original = rest
        .split_once(" which is outside")
        .map(|(path, _)| path)
        .unwrap_or(rest)
        .trim();
    (!original.is_empty()).then(|| normalize_path_like_token(original))
}

/// Extracts the set of "target resources" touched in the latest round: file paths / search patterns / command coarse
/// targets. Ordinary failed requests (especially typos in paths) must not count as information gain, otherwise the model could keep generating
/// new invalid arguments to evade convergence; but out-of-sandbox path rejections normalize into a stable target, specifically for detecting
/// loops that repeatedly read the same forbidden path.
pub(super) fn extract_round_targets(messages: &[crate::ai::history::Message]) -> Vec<String> {
    extract_round_targets_inner(messages, true, TargetGranularity::Exact)
}

/// Resource-level targets for progress and breadth accounting. Query attributes (`pattern`,
/// `query`) and grep/rg search patterns describe how a resource is probed, not a new resource,
/// so re-querying one large file many ways still counts as one target. Exact probe targets
/// (used by loop and target-repeat detection) keep the full query identity.
pub(super) fn extract_round_resource_targets(
    messages: &[crate::ai::history::Message],
) -> Vec<String> {
    extract_round_targets_inner(messages, true, TargetGranularity::Resource)
}

pub(super) fn extract_round_probe_targets(messages: &[crate::ai::history::Message]) -> Vec<String> {
    extract_round_targets_inner(messages, false, TargetGranularity::Exact)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TargetGranularity {
    Exact,
    Resource,
}

pub(super) fn extract_round_targets_inner(
    messages: &[crate::ai::history::Message],
    include_direct_file_mutations: bool,
    granularity: TargetGranularity,
) -> Vec<String> {
    use serde_json::Value;
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return Vec::new();
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return Vec::new();
    };
    let results_by_call_id: FxHashMap<&str, ToolResultProgressStatus> = messages
        .iter()
        .filter(|message| message.role == "tool")
        .filter_map(|message| {
            let call_id = message.tool_call_id.as_deref()?;
            let text = message.content.as_str().unwrap_or_default();
            Some((call_id, classify_tool_result_progress(text)))
        })
        .collect();

    let mut targets = Vec::new();
    for tc in tool_calls.iter() {
        // Keep blocked direct writes as stable probe targets even when mutations are
        // excluded; otherwise repeated attempts at the same denied path escape tracking.
        if is_direct_file_mutation_tool(&tc.function.name) {
            if let Some(ToolResultProgressStatus::BlockedOutsideWorkspace(path)) =
                results_by_call_id.get(tc.id.as_str())
            {
                targets.push(format!("{}:blocked-outside-root:{path}", tc.function.name));
                continue;
            }
        }
        if !include_direct_file_mutations && is_direct_file_mutation_tool(&tc.function.name) {
            continue;
        }
        match results_by_call_id.get(tc.id.as_str()) {
            Some(ToolResultProgressStatus::Success) | None => {}
            Some(ToolResultProgressStatus::BlockedOutsideWorkspace(path))
                if tc.function.name == "execute_command" =>
            {
                targets.push(format!("execute_command:blocked-outside-workspace:{path}"));
                continue;
            }
            Some(
                ToolResultProgressStatus::BlockedOutsideWorkspace(_)
                | ToolResultProgressStatus::Failure
                | ToolResultProgressStatus::Running
                | ToolResultProgressStatus::Unknown
                | ToolResultProgressStatus::DedupOnly,
            ) => continue,
        }
        let Ok(args) = serde_json::from_str::<Value>(tc.function.arguments.as_str()) else {
            continue;
        };
        let Some(map) = args.as_object() else {
            continue;
        };
        // Browser tools identify page state with URLs and selectors rather than paths.
        // Track those targets so browsing new pages or regions counts as progress.
        for key in ["path", "file_path", "pattern", "query", "url", "selector"] {
            if granularity == TargetGranularity::Resource && matches!(key, "pattern" | "query") {
                continue;
            }
            if let Some(s) = map.get(key).and_then(|v| v.as_str()) {
                let target = if matches!(key, "path" | "file_path") {
                    normalize_path_like_token(s)
                } else {
                    s.trim().to_string()
                };
                targets.push(format!("{}:{key}:{target}", tc.function.name));
            }
        }
        let command = if tc.function.name == "execute_command" {
            crate::ai::tools::service::execute_command_arg(&args)
        } else {
            map.get("command").and_then(Value::as_str)
        };
        if let Some(cmd) = command {
            // Coarse signatures group repeated Git inspections of the same evidence
            // into one target, so changing subcommands cannot reset loop detection.
            // Unparseable commands retain the existing fallback to their original text.
            match granularity {
                TargetGranularity::Exact => {
                    let target = coarse_execute_command_signature(cmd);
                    targets.push(format!("{}:{}", tc.function.name, target));
                }
                TargetGranularity::Resource => {
                    for target in coarse_execute_command_resource_signatures(cmd) {
                        targets.push(format!("{}:{}", tc.function.name, target));
                    }
                }
            }
        }
    }
    targets
}

/// Stable 64-bit content fingerprint (used to decide whether reasoning / results changed substantively).
pub(super) fn content_fingerprint(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = rustc_hash::FxHasher::default();
    s.trim().hash(&mut hasher);
    hasher.finish()
}

/// Extracts the reasoning fingerprint of the latest assistant round (if any). After a soft hint, a changed reasoning fingerprint
/// counts as "a new reason was given" and triggers a grace period.
pub(super) fn extract_round_reasoning_fingerprint(
    messages: &[crate::ai::history::Message],
) -> Option<u64> {
    let last_assistant = messages.iter().rev().find(|m| m.role == "assistant")?;
    let reasoning = last_assistant.reasoning_content.as_ref()?;
    if reasoning.trim().is_empty() {
        return None;
    }
    Some(content_fingerprint(reasoning))
}

/// Only successful command output is evidence, not its session id, status, or projection label.
fn command_evidence_payload(text: &str) -> Option<&str> {
    let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
    let text = if first.starts_with("[reference: session-history - ") && first.ends_with(']') {
        rest
    } else {
        text
    };
    let text = command_result_payload(text);
    if classify_tool_result_progress(text) != ToolResultProgressStatus::Success {
        return None;
    }
    let text = if let Some((_, ToolResultProgressStatus::Success)) = command_session_result(text) {
        let (_, body) = text.split_once("[command session exited: exit code 0]")?;
        let body = body.trim();
        let body = body
            .strip_suffix("\n[session closed; start a new command to continue]")
            .or_else(|| {
                body.strip_suffix("\n[session exited; more buffered output pending; poll again]")
            })
            .unwrap_or(body)
            .trim_end();
        // A whitespace-only stdout buffer renders an empty section before stderr.
        let body = body
            .strip_prefix("stdout:\n\n")
            .filter(|rest| rest.lines().next() == Some("stderr:"))
            .unwrap_or(body);
        body.strip_prefix("stdout:\n")
            .or_else(|| body.strip_prefix("stderr:\n"))?
    } else {
        text
    };
    let text = text.trim();
    (!text.is_empty() && text != "(command succeeded with exit code 0 and produced no output)")
        .then_some(text)
}

/// Fingerprint observed content, not the command or target that produced it. New evidence
/// resets the evidence stall without making a command safe to replay or exempting it from
/// mutation accounting.
pub(super) fn extract_round_evidence_fingerprints(
    messages: &[crate::ai::history::Message],
) -> Vec<u64> {
    use serde_json::Value;

    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return Vec::new();
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return Vec::new();
    };
    let calls_by_id: FxHashMap<&str, (&str, &str)> = tool_calls
        .iter()
        .map(|tc| {
            (
                tc.id.as_str(),
                (tc.function.name.as_str(), tc.function.arguments.as_str()),
            )
        })
        .collect();

    let mut fingerprints = Vec::new();
    for message in messages.iter().filter(|message| message.role == "tool") {
        let Some(call_id) = message.tool_call_id.as_deref() else {
            continue;
        };
        let Some((tool_name, arguments)) = calls_by_id.get(call_id).copied() else {
            continue;
        };
        let text = message.content.as_str().unwrap_or_default().trim();
        let normalized;
        let payload = if tool_name == "execute_command" {
            let Some(payload) = command_evidence_payload(text) else {
                continue;
            };
            let Ok(args) = serde_json::from_str::<Value>(arguments) else {
                continue;
            };
            let Some(command) = crate::ai::tools::service::execute_command_arg(&args) else {
                continue;
            };
            if command_is_low_information_probe(command) {
                continue;
            }
            if command_is_cargo_verify(command) {
                normalized = normalize_verify_output(payload);
                normalized.trim()
            } else {
                payload
            }
        } else {
            if MUTATION_TOOL_NAMES.contains(&tool_name)
                || classify_tool_result_progress(text) != ToolResultProgressStatus::Success
            {
                continue;
            }
            text
        };
        if !payload.is_empty() {
            fingerprints.push(content_fingerprint(&format!("{tool_name}\0{payload}")));
        }
    }
    fingerprints.sort_unstable();
    fingerprints.dedup();
    fingerprints
}

/// Normalizes volatile parts of verification command output: drop compile progress/run lines (Compiling/Checking/
/// Finished/Running/Blocking, etc.) and flatten the `finished in 0.01s` duration suffix so that
/// "same source, same verification result" yields the same fingerprint. Stable information lines such as test results are kept.
pub(super) fn normalize_verify_output(text: &str) -> String {
    text.lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            !(trimmed.starts_with("Compiling ")
                || trimmed.starts_with("Checking ")
                || trimmed.starts_with("Building ")
                || trimmed.starts_with("Finished ")
                || trimmed.starts_with("Running ")
                || trimmed.starts_with("Doc-tests ")
                || trimmed.starts_with("Blocking ")
                || trimmed.starts_with("Updating ")
                || trimmed.starts_with("Downloading ")
                || trimmed.starts_with("Removing "))
        })
        .map(|line| {
            if let Some(idx) = line.rfind(" finished in ") {
                let tail = &line[idx..];
                if tail.trim_end().ends_with('s') {
                    return line[..idx].trim_end().to_string();
                }
            }
            line.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Normalize a rescan target path by stripping a leading `./` so target
/// extraction and rescan accounting compare the same normalized form.
pub(crate) fn normalize_rescan_path(path: &str) -> String {
    normalize_path_like_token(path.strip_prefix("./").unwrap_or(path))
}

/// Whether a shell command's visible output starts at the beginning of the
/// file: a full read or a page starting at line/byte 1. A pipeline stage that
/// skips the start of the stream (for example
/// `nl -ba file | sed -n '560,660p'`) makes this a windowed read instead.
pub(super) fn command_reads_from_top(cmd: &str) -> bool {
    let cmd = cmd.trim_start();
    if !command_starts_from_top(cmd) {
        return false;
    }
    !pipeline_skips_stream_start(cmd)
}

/// Whether the leading command reads its file from the beginning.
fn command_starts_from_top(cmd: &str) -> bool {
    for prefix in ["cat ", "head ", "less ", "more ", "view ", "nl "] {
        if cmd.starts_with(prefix) {
            return true;
        }
    }
    // tail -c +1 / tail -n +1 starts at the beginning; tail -c +2401 does not.
    if let Some(rest) = cmd.strip_prefix("tail ") {
        let mut tokens = rest.split_whitespace();
        if matches!(tokens.next(), Some("-c") | Some("-n")) && tokens.next() == Some("+1") {
            return true;
        }
    }
    // sed -n '1,40p' / sed -n "1,40p" / sed -n 1,40p starts at line 1.
    if let Some(rest) = cmd.strip_prefix("sed ") {
        if let Some(expr) = rest.trim_start().strip_prefix("-n ") {
            let expr = expr.trim_start();
            let expr = expr
                .strip_prefix('\'')
                .or_else(|| expr.strip_prefix('"'))
                .unwrap_or(expr);
            return expr.starts_with("1,") || expr.starts_with("1;");
        }
    }
    false
}

/// Split a command on unquoted single `|` pipeline operators. `||` stays in
/// the same segment because it separates alternative commands, not pipeline
/// stages.
fn split_shell_pipeline(command: &str) -> Vec<&str> {
    let mut stages = Vec::new();
    let mut start = 0;
    let mut chars = command.char_indices().peekable();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    while let Some((idx, ch)) = chars.next() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if !in_single => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '|' if !in_single && !in_double => {
                if chars.peek().is_some_and(|(_, next)| *next == '|') {
                    chars.next();
                } else {
                    stages.push(&command[start..idx]);
                    start = idx + ch.len_utf8();
                }
            }
            _ => {}
        }
    }
    stages.push(&command[start..]);
    stages
}

/// Whether a downstream pipeline stage drops the beginning of its input stream.
fn pipeline_skips_stream_start(command: &str) -> bool {
    split_shell_pipeline(command)
        .iter()
        .skip(1)
        .any(|stage| pipeline_stage_skips_stream_start(stage))
}

fn pipeline_stage_skips_stream_start(stage: &str) -> bool {
    let tokens = tokenize_shell_words_for_coarse(stage);
    let Some(program) = tokens.first().map(String::as_str) else {
        return false;
    };
    match program {
        "sed" => sed_stage_skips_stream_start(&tokens),
        "tail" => tail_stage_skips_stream_start(&tokens),
        _ => false,
    }
}

fn sed_stage_skips_stream_start(tokens: &[String]) -> bool {
    let mut silent = false;
    let mut expr = None;
    let mut iter = tokens.iter().skip(1);
    while let Some(token) = iter.next() {
        match token.as_str() {
            "-n" => silent = true,
            "-e" | "--expression" => {
                expr = iter.next().map(String::as_str);
                break;
            }
            "--" => {
                expr = iter.next().map(String::as_str);
                break;
            }
            token if token.starts_with("--") => {}
            token if token.starts_with('-') => {
                if token[1..].contains('n') {
                    silent = true;
                }
            }
            _ => {
                expr = Some(token.as_str());
                break;
            }
        }
    }
    if !silent {
        return false;
    }
    let Some(expr) = expr.map(str::trim_start) else {
        return false;
    };
    !(expr.starts_with("1,") || expr.starts_with("1;"))
}

fn tail_stage_skips_stream_start(tokens: &[String]) -> bool {
    let mut iter = tokens.iter().skip(1);
    while let Some(token) = iter.next() {
        let count = match token.as_str() {
            "-n" | "-c" => iter.next().map(String::as_str),
            _ if token.starts_with("-n") && token.len() > 2 => Some(&token[2..]),
            _ if token.starts_with("-c") && token.len() > 2 => Some(&token[2..]),
            _ if token.starts_with("--lines=") || token.starts_with("--bytes=") => {
                token.split_once('=').map(|(_, value)| value)
            }
            _ => continue,
        };
        return count != Some("+1");
    }
    true
}

/// First path token in a command, used to identify the from-top read target.
pub(super) fn first_path_token(cmd: &str) -> Option<String> {
    cmd.split_whitespace()
        .find(|token| looks_like_path_token(token) || token.contains('.'))
        .map(|token| token.trim_matches(['\'', '"', '`']).to_string())
}

/// Extract the from-top read targets of the latest round: `read_file` calls
/// with omitted/0/1 offset, and `execute_command` calls whose output starts at
/// the file top (`cat`/`head`/`less`/`more`/`view`/`nl`/`tail -c +1`/
/// `sed -n 1,` and similar, excluding pipeline stages that skip the start).
pub(crate) fn extract_round_from_top_read_targets(
    messages: &[crate::ai::history::Message],
) -> Vec<String> {
    use crate::ai::tools::service::file::{READ_FILE_DEFAULT_OFFSET, parse_read_file_window_args};
    use serde_json::Value;
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return Vec::new();
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return Vec::new();
    };
    // Failed or blocked calls cannot establish a rescan target. Other outcomes
    // still use argument-based detection; exact returned coverage is handled
    // separately by `extract_round_read_windows`.
    let results_by_call_id: FxHashMap<&str, ToolResultProgressStatus> = messages
        .iter()
        .filter(|message| message.role == "tool")
        .filter_map(|message| {
            let call_id = message.tool_call_id.as_deref()?;
            let text = message.content.as_str().unwrap_or_default();
            Some((call_id, classify_tool_result_progress(text)))
        })
        .collect();
    let mut out = Vec::new();
    for call in tool_calls.iter() {
        if matches!(
            results_by_call_id.get(call.id.as_str()),
            Some(ToolResultProgressStatus::Failure)
                | Some(ToolResultProgressStatus::BlockedOutsideWorkspace(_))
        ) {
            continue;
        }
        let Ok(args) = serde_json::from_str::<Value>(call.function.arguments.as_str()) else {
            continue;
        };
        match call.function.name.as_str() {
            "read_file" => {
                let Ok(read_args) = parse_read_file_window_args(&args) else {
                    continue;
                };
                if read_args.offset <= READ_FILE_DEFAULT_OFFSET {
                    out.push(normalize_rescan_path(read_args.file_path));
                }
            }
            "execute_command" => {
                let Some(command) = crate::ai::tools::service::execute_command_arg(&args) else {
                    continue;
                };
                if command_reads_from_top(command) {
                    if let Some(path) = first_path_token(command) {
                        out.push(normalize_rescan_path(&path));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Path arguments declared by direct mutation calls, used for rescan resets.
/// Failed calls are included; paths embedded in `apply_patch` text are not parsed.
pub(super) fn extract_round_mutated_targets(
    messages: &[crate::ai::history::Message],
) -> Vec<String> {
    use serde_json::Value;
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return Vec::new();
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for call in tool_calls.iter() {
        if !is_direct_file_mutation_tool(&call.function.name) {
            continue;
        }
        let Ok(args) = serde_json::from_str::<Value>(call.function.arguments.as_str()) else {
            continue;
        };
        let Some(map) = args.as_object() else {
            continue;
        };
        for key in ["file_path", "path"] {
            if let Some(path) = map.get(key).and_then(|v| v.as_str()) {
                out.push(normalize_rescan_path(path));
            }
        }
    }
    out
}

/// A line window that `read_file` actually returned to the model this round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReadWindow {
    pub(crate) target: String,
    /// 1-based first line of the window.
    pub(crate) start: usize,
    /// Exact content fingerprints of the complete lines returned, without display line numbers.
    pub(crate) line_fingerprints: Vec<[u8; 32]>,
    /// A partial line or ambiguous raw notice may contain evidence outside the complete lines.
    pub(crate) has_partial_line: bool,
}

/// Bind coverage to the returned snapshot, never a later stat/read of the file. A command or
/// background writer may already have changed the file again when this result is observed.
fn rendered_read_line_fingerprints(
    text: &str,
    start: usize,
    use_line_numbers: bool,
) -> (Vec<[u8; 32]>, bool) {
    use sha2::{Digest, Sha256};

    // The renderer appends truncation notices at the end. A bare `... [` in source is content;
    // even a complete notice-shaped source line in the middle cannot hide subsequent lines.
    let mut lines: Vec<&str> = text.lines().collect();
    let notice = lines.last().copied().filter(|line| {
        line.starts_with("... [truncated: ")
            && line.ends_with(']')
            && (line.contains(". Continue: offset=")
                || line.contains("truncated mid-line. Continue same line: offset="))
    });
    let has_partial_line =
        notice.is_some_and(|line| line.contains("truncated mid-line. Continue same line: offset="));
    if notice.is_some() {
        lines.pop();
    }
    if has_partial_line {
        lines.pop();
    }
    // Ordinary paging notices leave every displayed line complete. Strip only the exact
    // expected display layer, and keep raw reads (including their whitespace) byte-sensitive.
    let numbered = use_line_numbers
        && lines
            .iter()
            .enumerate()
            .all(|(i, line)| line.starts_with(&format!("{:>6}\t", start.saturating_add(i))));
    let fingerprints = lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            let content = if numbered {
                line.strip_prefix(&format!("{:>6}\t", start.saturating_add(i)))
                    .unwrap_or(line)
            } else {
                line
            };
            Sha256::digest(content.as_bytes()).into()
        })
        .collect();
    // Raw suffixes lack the display-layer provenance of numbered output. If the omitted
    // notice might be source text, matching the remaining lines cannot prove redundancy.
    (
        fingerprints,
        has_partial_line || (notice.is_some() && !numbered),
    )
}

/// Extract the line windows `read_file` actually returned this round. Failed, blocked, running,
/// unknown, and dedup-only calls are skipped: only a successful read hands the model the lines, so
/// only it can establish coverage or prove a later window redundant. The window ends at the
/// rendered line count, not the requested `limit`, because the character cap can stop rendering
/// early.
pub(crate) fn extract_round_read_windows(
    messages: &[crate::ai::history::Message],
) -> Vec<ReadWindow> {
    use crate::ai::tools::service::file::{READ_FILE_DEFAULT_OFFSET, parse_read_file_window_args};
    use serde_json::Value;
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return Vec::new();
    };
    let Some(tool_calls) = last_assistant.tool_calls.as_ref() else {
        return Vec::new();
    };
    let results_by_call_id: FxHashMap<&str, (&str, ToolResultProgressStatus)> = messages
        .iter()
        .filter(|message| message.role == "tool")
        .filter_map(|message| {
            let call_id = message.tool_call_id.as_deref()?;
            let text = message.content.as_str().unwrap_or_default();
            Some((call_id, (text, classify_tool_result_progress(text))))
        })
        .collect();
    let mut out = Vec::new();
    for call in tool_calls.iter() {
        if call.function.name != "read_file" {
            continue;
        }
        let Some((text, status)) = results_by_call_id.get(call.id.as_str()) else {
            continue;
        };
        if !matches!(status, ToolResultProgressStatus::Success) {
            continue;
        }
        let Ok(args) = serde_json::from_str::<Value>(call.function.arguments.as_str()) else {
            continue;
        };
        let Ok(read_args) = parse_read_file_window_args(&args) else {
            continue;
        };
        // Offset 0 is treated as the first line, matching the handler's saturating start.
        let Ok(start) = usize::try_from(read_args.offset.max(READ_FILE_DEFAULT_OFFSET)) else {
            continue;
        };
        // A char-offset continuation pages inside one line; line coverage cannot express which
        // characters it returned, so it proves nothing about later line windows.
        if read_args.char_offset > 0 {
            continue;
        }
        let (line_fingerprints, has_partial_line) =
            rendered_read_line_fingerprints(text, start, read_args.use_line_numbers);
        if line_fingerprints.is_empty() {
            continue;
        }
        out.push(ReadWindow {
            target: normalize_rescan_path(read_args.file_path),
            start,
            line_fingerprints,
            has_partial_line,
        });
    }
    out
}

/// Whether the last assistant message in this round calls a direct file-mutation tool. Detection is
/// by tool name on purpose: `apply_patch` accepts patch text without a `file_path` argument, so a
/// target-based check misses those edits and would leave read coverage describing pre-edit bytes.
pub(super) fn round_has_direct_mutation_tool(messages: &[crate::ai::history::Message]) -> bool {
    let Some(last_assistant) = messages.iter().rev().find(|m| m.role == "assistant") else {
        return false;
    };
    last_assistant.tool_calls.as_ref().is_some_and(|calls| {
        calls
            .iter()
            .any(|call| is_direct_file_mutation_tool(&call.function.name))
    })
}

/// Keep the no-progress threshold stable after the free-exploration window.
/// Longer turns do not lower it: exact/coarse repetition has separate detectors.
pub(super) fn no_progress_soft_threshold(iteration: usize, free_explore_rounds: usize) -> usize {
    if iteration <= free_explore_rounds {
        return usize::MAX;
    }
    5
}

pub(super) fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out = String::new();
    for ch in s.chars().take(max_chars.saturating_sub(1)) {
        out.push(ch);
    }
    out.push('…');
    out
}
