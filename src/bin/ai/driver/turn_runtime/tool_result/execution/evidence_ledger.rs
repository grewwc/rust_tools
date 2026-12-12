//! Bounded per-turn evidence ledger.
//!
//! The ledger records only what the runtime directly observed from structured
//! tool-call outcomes: a successful file mutation, and commands that ran after
//! the first mutation of the turn. It is an index, not a claim verifier: a
//! missing outcome is reported as `unknown`, never as success, and nothing is
//! inferred from tool result prose.
//!
//! The note is injected into the live request projection only, never into
//! canonical turn history, and only when the round produced new evidence. It is
//! therefore not resident context: read-only rounds and later turns never see
//! it.

use super::*;
use crate::ai::history::ToolExecutionOutcome;
use crate::ai::tools::{apply_patch_target_paths_from_patch, split_unified_diff_by_file};

pub(in crate::ai::driver::turn_runtime) const EVIDENCE_LEDGER_PREFIX: &str = "[turn-evidence-v1]";

/// Hard bounds for one note. The ledger is an attention aid, not a log; a note
/// that cannot fit is dropped rather than allowed to grow.
const MAX_LINES: usize = 6;
const MAX_CHARS: usize = 480;
const MAX_COMMAND_CHARS: usize = 96;
const MAX_PATH_CHARS: usize = 140;
/// Whole-turn budget. A long turn must not accumulate one note per round: the
/// ledger is an index for the model's attention, not a complete log.
const MAX_TURN_LINES: usize = 10;

/// Turn-local ledger state. It lives with the turn's execution state and is
/// dropped at turn end; nothing here is persisted.
#[derive(Debug, Default)]
pub(in crate::ai::driver::turn_runtime) struct TurnEvidenceLedger {
    mutation_seen: bool,
    emitted_lines: usize,
    reported_paths: FastSet<String>,
    reported_commands: FastSet<String>,
}

impl TurnEvidenceLedger {
    /// Observe one executed round. `outcomes[i]` belongs to `tool_calls[i]`;
    /// `None` means the runtime has no structured outcome for that call.
    ///
    /// Returns a bounded note only when this round adds evidence that was not
    /// reported before.
    pub(in crate::ai::driver::turn_runtime) fn observe_round(
        &mut self,
        tool_calls: &[ToolCall],
        outcomes: &[Option<ToolExecutionOutcome>],
    ) -> Option<String> {
        let mut candidates: Vec<(EntryKind, String, String)> = Vec::new();
        let mut seen_paths = FastSet::default();
        let mut seen_commands = FastSet::default();

        for (call, outcome) in tool_calls.iter().zip(outcomes.iter()) {
            match call.function.name.as_str() {
                "apply_patch" | "write_file" => {
                    if !outcome.as_ref().is_some_and(|outcome| outcome.succeeded) {
                        continue;
                    }
                    if call.function.name == "write_file" && file_tool_is_temp(call) {
                        // `temp=true` writes into the session temp directory, not the
                        // workspace: naming the raw argument as a changed project file
                        // would be false evidence.
                        continue;
                    }
                    self.mutation_seen = true;
                    let paths = if call.function.name == "apply_patch" {
                        patch_mutation_targets(call)
                    } else {
                        file_tool_target_path(call).into_iter().collect()
                    };
                    for path in paths {
                        let path = path.display().to_string();
                        if self.reported_paths.contains(&path) || !seen_paths.insert(path.clone()) {
                            continue;
                        }
                        candidates.push((
                            EntryKind::Mutation,
                            path.clone(),
                            format!(
                                "changed: {} ({})",
                                clamp_path(&path),
                                call.function.name
                            ),
                        ));
                    }
                }
                "execute_command" if self.mutation_seen => {
                    let command = command_label(call);
                    let key = format!("{command} => {}", command_status(call, outcome));
                    if self.reported_commands.contains(&key) || !seen_commands.insert(key.clone())
                    {
                        continue;
                    }
                    candidates.push((
                        EntryKind::Command,
                        key.clone(),
                        format!("after change: {key}"),
                    ));
                }
                "command_session" if self.mutation_seen => {
                    let Some(args) = call_args(call) else {
                        continue;
                    };
                    let Some(session_id) = args.get("session_id").and_then(serde_json::Value::as_str)
                    else {
                        continue;
                    };
                    let action = args
                        .get("action")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default();
                    let Some(status) = session_status(action, outcome) else {
                        continue;
                    };
                    let key = format!("session {session_id} => {status}");
                    if self.reported_commands.contains(&key) || !seen_commands.insert(key.clone())
                    {
                        continue;
                    }
                    candidates.push((
                        EntryKind::Command,
                        key.clone(),
                        format!("after change: {key}"),
                    ));
                }
                _ => {}
            }
        }

        let line_budget = MAX_LINES.min(MAX_TURN_LINES.saturating_sub(self.emitted_lines));
        if line_budget == 0 {
            return None;
        }
        let mut note = String::from(EVIDENCE_LEDGER_PREFIX);
        let mut rendered = 0usize;
        for (kind, key, line) in candidates {
            if rendered >= line_budget
                || note.chars().count() + 1 + line.chars().count() > MAX_CHARS
            {
                // Leave unreported entries out of the dedupe sets: a later round
                // may still have room to report them.
                break;
            }
            note.push('\n');
            note.push_str(&line);
            rendered += 1;
            match kind {
                EntryKind::Mutation => {
                    self.reported_paths.insert(key);
                }
                EntryKind::Command => {
                    self.reported_commands.insert(key);
                }
            }
        }

        self.emitted_lines += rendered;
        (rendered > 0).then_some(note)
    }
}

#[derive(Clone, Copy)]
enum EntryKind {
    Mutation,
    Command,
}

/// One-line command label from the structured arguments, bounded so a long
/// shell command cannot dominate the note.
fn command_label(call: &ToolCall) -> String {
    let command = serde_json::from_str::<serde_json::Value>(&call.function.arguments)
        .ok()
        .and_then(|args| {
            args.get("command")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| format!("<{}>", call.function.name));
    let command = command.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&command, MAX_COMMAND_CHARS)
}

fn call_args(call: &ToolCall) -> Option<serde_json::Value> {
    serde_json::from_str(&call.function.arguments).ok()
}

fn file_tool_is_temp(call: &ToolCall) -> bool {
    call_args(call)
        .and_then(|args| args.get("temp").and_then(serde_json::Value::as_bool))
        .unwrap_or(false)
}

/// Status of one command call. A command started with `yield_time_ms` returns
/// success while its process may still be running, so success there proves only
/// that a session started; a failure is terminal either way.
fn command_status(call: &ToolCall, outcome: &Option<ToolExecutionOutcome>) -> &'static str {
    let started_session = call_args(call)
        .is_some_and(|args| args.get("yield_time_ms").and_then(serde_json::Value::as_u64).is_some());
    match outcome {
        Some(outcome) if outcome.succeeded && started_session => "started",
        Some(outcome) if outcome.succeeded => "ok",
        Some(_) => "failed",
        None => "unknown",
    }
}

/// Status a `command_session` outcome can prove. Only the control operation is
/// reported: a failed poll/write/close says that call failed, not that the
/// process exited unsuccessfully (a stdin write can fail while the process
/// keeps running). A successful poll/write cannot tell "still running" from
/// "exited zero", so neither is claimed.
fn session_status(action: &str, outcome: &Option<ToolExecutionOutcome>) -> Option<&'static str> {
    match outcome {
        Some(outcome) if !outcome.succeeded => Some(match action {
            "poll" => "poll failed",
            "write" => "write failed",
            "close" => "close failed",
            _ => "control failed",
        }),
        Some(outcome) if outcome.succeeded && action == "close" => Some("closed"),
        _ => None,
    }
}

/// Paths an `apply_patch` call actually targets. The executor ignores a
/// redundant `file_path` for `*** Begin Patch` envelopes and for multi-file
/// unified diffs, using each section's declared path instead; a single-file
/// patch uses `file_path` (and rejects it when it conflicts with the header).
fn patch_mutation_targets(call: &ToolCall) -> Vec<PathBuf> {
    let Some(args) = call_args(call) else {
        return Vec::new();
    };
    let patch = args.get("patch").and_then(serde_json::Value::as_str);
    if patch.is_none() && args.get("patch_file").is_some() {
        // The patch body lives in an external file; its targets are unknown here.
        return Vec::new();
    }
    let patch = patch.unwrap_or_default();
    let header_paths = apply_patch_target_paths_from_patch(patch);
    let multi_section_diff = split_unified_diff_by_file(patch)
        .map(|sections| sections.len() > 1)
        .unwrap_or(false);
    if patch.contains("*** Begin Patch") || multi_section_diff || header_paths.len() > 1 {
        let paths = extract_apply_patch_target_paths_from_patch(patch);
        if !paths.is_empty() {
            return paths;
        }
    }
    patch_target_paths(call)
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out = text.chars().take(max.saturating_sub(1)).collect::<String>();
    out.push('…');
    out
}

/// Keep the informative tail of a path (file name and its nearest directories)
/// so one deep path cannot crowd the remaining entries out of the note budget.
fn clamp_path(path: &str) -> String {
    if path.chars().count() <= MAX_PATH_CHARS {
        return path.to_string();
    }
    let tail = path
        .chars()
        .rev()
        .take(MAX_PATH_CHARS.saturating_sub(1))
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    format!("…{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::types::FunctionCall;

    fn call(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: name.to_string(),
                arguments: args.to_string(),
            },
        }
    }

    fn outcome(id: &str, succeeded: bool) -> ToolExecutionOutcome {
        ToolExecutionOutcome {
            tool_call_id: id.to_string(),
            execution_signature: format!("{id}:sig"),
            succeeded,
        }
    }

    fn patch(id: &str, path: &str) -> ToolCall {
        call(
            id,
            "apply_patch",
            serde_json::json!({"file_path": path, "patch": "@@ -1 +1 @@\n-a\n+b"}),
        )
    }

    fn command(id: &str, command: &str) -> ToolCall {
        call(id, "execute_command", serde_json::json!({"command": command}))
    }

    #[test]
    fn read_only_round_emits_nothing() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [call("c1", "read_file", serde_json::json!({"file_path": "/tmp/a.rs"}))];
        let outcomes = [Some(outcome("c1", true))];
        assert_eq!(ledger.observe_round(&calls, &outcomes), None);
    }

    #[test]
    fn mutation_is_reported_once() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [patch("c1", "/tmp/a.rs")];
        let outcomes = [Some(outcome("c1", true))];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.starts_with(EVIDENCE_LEDGER_PREFIX));
        assert!(note.contains("changed: /tmp/a.rs (apply_patch)"));
        assert_eq!(ledger.observe_round(&calls, &outcomes), None);
    }

    #[test]
    fn failed_mutation_is_not_reported() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [patch("c1", "/tmp/a.rs")];
        let outcomes = [Some(outcome("c1", false))];
        assert_eq!(ledger.observe_round(&calls, &outcomes), None);
    }

    #[test]
    fn command_before_any_mutation_is_not_reported() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [command("c1", "cargo test")];
        let outcomes = [Some(outcome("c1", true))];
        assert_eq!(ledger.observe_round(&calls, &outcomes), None);
    }

    #[test]
    fn post_mutation_command_reports_status() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [patch("c1", "/tmp/a.rs"), command("c2", "cargo test --bin a")];
        let outcomes = [Some(outcome("c1", true)), Some(outcome("c2", false))];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("after change: cargo test --bin a => failed"));
    }

    #[test]
    fn missing_command_outcome_is_unknown() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [patch("c1", "/tmp/a.rs"), command("c2", "cargo test")];
        let outcomes = [Some(outcome("c1", true)), None];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("after change: cargo test => unknown"));
    }

    #[test]
    fn note_is_bounded() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = (0..12)
            .map(|index| patch(&format!("c{index}"), &format!("/tmp/file{index}.rs")))
            .collect::<Vec<_>>();
        let outcomes = (0..12)
            .map(|index| Some(outcome(&format!("c{index}"), true)))
            .collect::<Vec<_>>();
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.lines().count() <= MAX_LINES + 1);
        assert!(note.chars().count() <= MAX_CHARS);
    }

    #[test]
    fn whole_turn_budget_is_bounded_across_rounds() {
        let mut ledger = TurnEvidenceLedger::default();
        let mut total_lines = 0usize;
        for round in 0..6 {
            let calls = (0..4)
                .map(|index| patch(&format!("r{round}c{index}"), &format!("/tmp/r{round}{index}.rs")))
                .collect::<Vec<_>>();
            let outcomes = (0..4)
                .map(|index| Some(outcome(&format!("r{round}c{index}"), true)))
                .collect::<Vec<_>>();
            if let Some(note) = ledger.observe_round(&calls, &outcomes) {
                total_lines += note.lines().count() - 1;
            }
        }
        assert!(total_lines <= MAX_TURN_LINES);
    }

    #[test]
    fn long_path_keeps_its_tail_and_stays_within_budget() {
        let mut ledger = TurnEvidenceLedger::default();
        let long_path = format!("/tmp/{}/src/bin/ai/serve/app.html", "deep/".repeat(40));
        let calls = [patch("c1", &long_path)];
        let outcomes = [Some(outcome("c1", true))];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("src/bin/ai/serve/app.html"));
        assert!(!note.contains(&"deep/".repeat(40)));
        assert!(note.chars().count() <= MAX_CHARS);
    }

    #[test]
    fn yielded_command_is_started_not_ok() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [
            patch("c1", "/tmp/a.rs"),
            call(
                "c2",
                "execute_command",
                serde_json::json!({"command": "cargo test", "yield_time_ms": 1000}),
            ),
        ];
        let outcomes = [Some(outcome("c1", true)), Some(outcome("c2", true))];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("cargo test => started"));
        assert!(!note.contains("cargo test => ok"));
    }

    #[test]
    fn failed_command_session_is_reconciled() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [
            patch("c1", "/tmp/a.rs"),
            call(
                "c2",
                "command_session",
                serde_json::json!({"session_id": "cmd-1-2", "action": "poll"}),
            ),
            call(
                "c3",
                "command_session",
                serde_json::json!({"session_id": "cmd-1-3", "action": "poll"}),
            ),
        ];
        let outcomes = [
            Some(outcome("c1", true)),
            Some(outcome("c2", false)),
            Some(outcome("c3", true)),
        ];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("session cmd-1-2 => poll failed"));
        assert!(!note.contains("cmd-1-3"));
    }

    #[test]
    fn failed_session_write_names_the_operation_not_process_failure() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [
            patch("c1", "/tmp/a.rs"),
            call(
                "c2",
                "command_session",
                serde_json::json!({"session_id": "cmd-9-1", "action": "write", "input": "x"}),
            ),
        ];
        let outcomes = [Some(outcome("c1", true)), Some(outcome("c2", false))];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("session cmd-9-1 => write failed"));
        assert!(!note.contains("cmd-9-1 => failed"));
    }

    #[test]
    fn multi_file_unified_diff_reports_section_targets_not_file_path() {
        let mut ledger = TurnEvidenceLedger::default();
        let patch_text = "--- a/b.rs\n+++ b/b.rs\n@@ -1 +1 @@\n-a\n+b\n\
                          --- a/c.rs\n+++ b/c.rs\n@@ -1 +1 @@\n-a\n+b\n";
        let calls = [call(
            "c1",
            "apply_patch",
            serde_json::json!({"file_path": "a.rs", "patch": patch_text}),
        )];
        let outcomes = [Some(outcome("c1", true))];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("b.rs"));
        assert!(note.contains("c.rs"));
        assert!(!note.contains("a.rs"));
    }

    #[test]
    fn envelope_patch_reports_section_targets_not_file_path() {
        let mut ledger = TurnEvidenceLedger::default();
        let patch_text = "*** Begin Patch\n*** Update File: b.rs\n@@\n-a\n+b\n\
                          *** Update File: c.rs\n@@\n-a\n+b\n*** End Patch";
        let calls = [call(
            "c1",
            "apply_patch",
            serde_json::json!({"file_path": "a.rs", "patch": patch_text}),
        )];
        let outcomes = [Some(outcome("c1", true))];
        let note = ledger.observe_round(&calls, &outcomes).expect("note");
        assert!(note.contains("b.rs"));
        assert!(note.contains("c.rs"));
        assert!(!note.contains("a.rs"));
    }

    #[test]
    fn temp_write_is_not_a_workspace_mutation() {
        let mut ledger = TurnEvidenceLedger::default();
        let calls = [
            call(
                "c1",
                "write_file",
                serde_json::json!({"file_path": "fixture.rs", "content": "x", "temp": true}),
            ),
            command("c2", "cargo test"),
        ];
        let outcomes = [Some(outcome("c1", true)), Some(outcome("c2", true))];
        assert_eq!(ledger.observe_round(&calls, &outcomes), None);
    }
}
