//! Tool group folding.
//!
//! Fold earlier `assistant(tool_calls) + accompanying tool` groups in the message
//! sequence into one `internal_note` stub per group, keeping recent groups verbatim.

use crate::ai::history::session_snapshot::SessionSnapshotCalls;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use std::path::Path;

use crate::ai::types::ToolCall;

use super::super::types::{Message, ROLE_INTERNAL_NOTE, ROLE_SYSTEM, retained_turn_start};
use super::overflow_sink::{ArchivedNoteWindowPlan, plan_compressed_tool_evidence_window};
use super::text_utils::truncate_to_chars;
use super::tool_overflow::{
    build_tool_overflow_recall_lines, is_non_compressible_tool, is_preserved_tool_overflow_stub,
    is_preserved_user_or_image_stub, is_task_evidence_review_line,
    plan_noncompressible_tool_result_for_fold, stub_archive_display_path, tool_result_can_fold,
};
use super::{
    COMPRESSED_TOOL_EVIDENCE_MARKER, CharBudget, PlannedArchiveWrite, RecentDialogue,
    content_sha256_hex, is_archive_note_message, is_compressed_tool_evidence_note,
    is_context_checkpoint_marker, is_persisted_reasoning_replay, is_side_note_message,
    is_summary_message, keep_recent_user_turns_when_trimming_with_budget, normalize_whitespace,
    value_to_string,
};

pub(super) const FOLDED_TOOL_GROUP_ARCHIVE_DIR: &str = "folded-tool-groups";

/// Header of the folded-group archive file. The archived JSON is a verbatim
/// copy of the messages folded out of the *request projection*, not of the
/// canonical history: high-precision tool results (tools that forbid lossy
/// compression, e.g. read_file / execute_command / apply_patch / task results)
/// appear either as spill stubs (when a prior stage already spilled them,
/// carrying `original_file_path` / `archive_file_path`) or as their full text
/// (when still verbatim at fold time - protected by the recent-window until
/// this fold, or below the spill threshold); lossy-compressible results (e.g.
/// plan, tree) may have been reduced to a summary before folding. Stating this
/// in the header keeps a model reading the archive from expecting the original
/// full tool output inside it. Historical recovery only reads saved content;
/// observing the current target is a separate action.
const FOLDED_GROUP_ARCHIVE_HEADER: &str = "\
# Folded tool group (request-projection copy)

This JSON is a verbatim copy of the messages folded out of the request \
projection, not the canonical history. High-precision tool results (tools that
forbid lossy compression, e.g. read_file / execute_command / apply_patch / task
results) appear here either as spill stubs carrying `original_file_path` /
`archive_file_path` (when a prior stage already spilled them to
`tool-overflow-compressed/`) or as their full text (when they were still
verbatim at fold time - protected by the recent-window until this fold, or
below the spill threshold). Lossy-compressible tool results (e.g. plan, tree)
may have been reduced to a structured summary before folding; when they were,
only the summary is archived here. Results that survived summarization
(recent-window protection or small output) are kept verbatim in this file. Read
this file for the exact archived content and follow existing spill pointers
to their saved results. Historical recovery is read-only: never replay tools
or commands to reconstruct earlier output. Missing historical detail remains
unknown; observing current state is a separate action, not historical evidence.

raw_message_json:
```json
";

pub(super) struct ToolGroupFoldPlan {
    messages: Vec<Message>,
    folded_groups: usize,
    archives: Vec<PlannedArchiveWrite>,
    evidence_window: Option<ArchivedNoteWindowPlan>,
}

impl ToolGroupFoldPlan {
    fn unchanged(messages: &[Message]) -> Self {
        Self {
            messages: messages.to_vec(),
            folded_groups: 0,
            archives: Vec::new(),
            evidence_window: None,
        }
    }

    pub(super) fn messages(&self) -> &[Message] {
        self.evidence_window
            .as_ref()
            .map_or(&self.messages, ArchivedNoteWindowPlan::messages)
    }

    pub(super) fn with_capped_evidence(mut self, overflow_dir: Option<&Path>) -> Self {
        // Without a sink, keep the notes inline; the regular trimming path
        // reports MissingArchiveSink rather than assuming demotion succeeded.
        if self.folded_groups > 0
            && let Ok(plan) = plan_compressed_tool_evidence_window(&self.messages, overflow_dir)
        {
            self.evidence_window = plan;
        }
        self
    }

    pub(super) fn folded_groups(&self) -> usize {
        self.folded_groups
    }

    #[cfg(test)]
    pub(super) fn planned_archives(&self) -> Vec<(String, String)> {
        let mut archives = self
            .archives
            .iter()
            .map(|archive| {
                (
                    archive.path().to_string_lossy().to_string(),
                    archive.content().to_string(),
                )
            })
            .collect::<Vec<_>>();
        archives.sort();
        archives
    }

    pub(super) fn commit(&self) -> bool {
        self.archives.iter().all(PlannedArchiveWrite::commit)
            && self
                .evidence_window
                .as_ref()
                .is_none_or(ArchivedNoteWindowPlan::commit)
    }

    pub(super) fn into_result(self) -> (Vec<Message>, usize) {
        let messages = match self.evidence_window {
            Some(plan) => plan.into_messages(),
            None => self.messages,
        };
        (messages, self.folded_groups)
    }
}

pub(super) fn first_trim_candidate(messages: &[Message], budget: usize) -> Option<usize> {
    first_trim_candidate_with_budget(messages, budget, CharBudget::Payload)
}

pub(super) fn first_trim_candidate_with_budget(
    messages: &[Message],
    budget: usize,
    char_budget: CharBudget,
) -> Option<usize> {
    let keep_recent_user_turns =
        keep_recent_user_turns_when_trimming_with_budget(messages, budget, char_budget);
    let protected_tail_start = retained_turn_start(messages, keep_recent_user_turns);
    let dialogue = RecentDialogue::new_with_budget(messages, budget, char_budget);

    // Skip head-protected system-like messages: the real system prompt, history
    // summaries, archive pointers, and checkpoints. Do not blanket-protect all
    // internal_note messages: compressed_tool_round is also an internal_note, and
    // if one sits at the head of the persisted history it becomes untrimmable
    // noise that keeps eating context.
    // The old implementation only skipped entries prefixed with "conversation
    // summary / history summary", treating an ordinary system prompt as trimmable
    // and triggering "replies cut off abruptly after context compression".
    // Also treat the entire tail window starting from the most recent N user
    // turns as protected, so a multi-stage task's previous subgoal is not split
    // from the current one.
    let mut index = 0usize;
    while index < messages.len() && is_protected_leading_system_like_message(&messages[index]) {
        index += 1;
    }

    while index < protected_tail_start {
        let message = &messages[index];

        // The checkpoint body is already on disk; the short marker is the only
        // way back to it. It must not be trimmed by the fallback merely for
        // appearing early in the conversation.
        if dialogue.contains(index)
            || is_context_checkpoint_marker(message)
            || is_side_note_message(message)
        {
            index += 1;
            continue;
        }

        // Keep spilled user/image pointers so archived originals remain locatable.
        // This selector may return ordinary user content; the caller chooses
        // removal with archiving and an optional summary, or offloading only.
        if is_preserved_user_or_image_stub(&value_to_string(&message.content)) {
            index += 1;
            continue;
        }

        // tool messages are never deleted alone: that could break the
        // assistant(tool_calls) ↔ tool pairing.
        if message.role == "tool" {
            index += 1;
            continue;
        }

        // Assistants carrying tool_calls are never deleted alone: preserves
        // protocol pairing consistency.
        if message.role == "assistant"
            && message
                .tool_calls
                .as_ref()
                .map(|calls| !calls.is_empty())
                .unwrap_or(false)
        {
            index += 1;
            continue;
        }

        return Some(index);
    }

    None
}

pub(super) fn is_protected_leading_system_like_message(message: &Message) -> bool {
    if message.role == ROLE_SYSTEM {
        return true;
    }
    if message.role != ROLE_INTERNAL_NOTE {
        return false;
    }
    if is_compressed_tool_evidence_note(message) {
        return false;
    }
    is_summary_message(message)
        || is_archive_note_message(message)
        || is_context_checkpoint_marker(message)
}

/// Plan folding one `(assistant tool_calls + accompanying tool results)` group
/// into a single `internal_note`. This only produces the deterministic path and
/// content to write; no file I/O is performed.
fn plan_tool_call_group_fold(
    messages: &[Message],
    group: &[usize],
    overflow_dir: Option<&Path>,
    session_calls: &SessionSnapshotCalls,
    char_budget: CharBudget,
) -> Option<(Message, Vec<PlannedArchiveWrite>)> {
    if group.is_empty() {
        return None;
    }
    let assistant_idx = group[0];
    let assistant = messages.get(assistant_idx)?;
    let tool_calls = assistant.tool_calls.as_ref()?;
    if tool_calls.is_empty() {
        return None;
    }
    // The spill floor protects individual results, not the assistant's replay
    // state or arguments. A group archive lets small results remain verbatim
    // inline while reclaiming that assistant bulk. Without it, retain the
    // original group whenever short raw results or exact replay need recovery.
    if overflow_dir.is_none() {
        let has_replay = assistant
            .reasoning_content
            .as_deref()
            .is_some_and(is_persisted_reasoning_replay);
        let has_short_raw_result = group.iter().skip(1).any(|idx| {
            let message = &messages[*idx];
            let Some(call) = tool_calls
                .iter()
                .find(|call| message.tool_call_id.as_deref() == Some(call.id.as_str()))
            else {
                return false;
            };
            let text = value_to_string(&message.content);
            if session_calls
                .get(message)
                .and_then(|call| call.snapshot(&text))
                .is_some()
            {
                return true;
            }
            let already_summarized = !is_non_compressible_tool(&call.function.name)
                && text.starts_with("tool_output_lines: ");
            !text.trim().is_empty()
                && !is_preserved_tool_overflow_stub(&text)
                && !already_summarized
                && !tool_result_can_fold(&call.function.name, &text)
        });
        // A dedup stub carries the only inline copy of a repeated result's
        // excerpt. Without a group archive, folding it would replace that
        // excerpt with a summary the model cannot read back.
        let has_dedup_stub = group.iter().skip(1).any(|idx| {
            messages.get(*idx).is_some_and(|message| {
                // Match the recall branch, which detects the stub in the
                // stringified content: structured tool results are not `as_str`.
                super::dedup::is_dedup_stub_text(&value_to_string(&message.content))
            })
        });
        if has_replay || has_short_raw_result || has_dedup_stub {
            return None;
        }
    }
    let original_chars = group
        .iter()
        .map(|idx| char_budget.message_chars(&messages[*idx]))
        .sum::<usize>();

    let mut archives = Vec::new();
    let archive_file_path = if let Some(dir) = overflow_dir {
        let group_messages = group
            .iter()
            .filter_map(|idx| messages.get(*idx))
            .collect::<Vec<_>>();
        let raw_messages = serde_json::to_string_pretty(&group_messages).ok()?;
        let content = format!("{FOLDED_GROUP_ARCHIVE_HEADER}{raw_messages}\n```\n");
        let digest = content_sha256_hex(content.as_bytes());
        // 24 hex chars (96 bits) keep the name short for model transcription;
        // the full digest is unnecessary here because nothing derives content
        // identity back from the file name (fold provenance hashes the note
        // body, not the archive file).
        let path = dir
            .join(FOLDED_TOOL_GROUP_ARCHIVE_DIR)
            .join(format!("{}.md", &digest[..24]));
        archives.push(PlannedArchiveWrite::new(path.clone(), content));
        Some(path.to_string_lossy().to_string())
    } else {
        None
    };

    let mut lines = Vec::with_capacity(tool_calls.len() + 8);
    lines.push(format!(
        "compressed_tool_round: {} tool calls (folded for context budget)",
        tool_calls.len()
    ));
    lines.push("context_budget_note: folded for budget; not a file/command limit.".to_string());
    lines.push(
        "recovery_guidance: historical recovery is read-only; read saved archives, never replay tools/commands. Missing detail stays unknown; current-state observation is separate.".to_string(),
    );
    lines.push(COMPRESSED_TOOL_EVIDENCE_MARKER.to_string());
    if let Some(path) = archive_file_path.as_deref() {
        lines.push(format!(
            "- archive_file_path: {}",
            stub_archive_display_path(Path::new(path))
        ));
        lines.push("- archive_scope: folded_tool_group_projection_messages".to_string());
    }

    // Checkpoints use only the user-visible assistant body. Hidden
    // reasoning_content may be unverified intermediate inference and must not be
    // promoted to persisted fact during compression; when the body is empty,
    // rebuild tool activity from the structured calls. Completed wording requires
    // a persisted result for every call.
    let assistant_content = match &assistant.content {
        Value::Null => String::new(),
        content => value_to_string(content),
    };
    let assistant_text = normalize_whitespace(assistant_content.trim());
    let all_calls_answered = tool_calls.iter().all(|call| {
        group
            .iter()
            .skip(1)
            .any(|idx| messages[*idx].tool_call_id.as_deref() == Some(call.id.as_str()))
    });
    let checkpoint = if !assistant_text.is_empty() {
        assistant_text
    } else {
        reconstructed_tool_call_checkpoint(tool_calls, all_calls_answered)
    };
    lines.push(format!(
        "assistant_checkpoint: {}",
        truncate_to_chars(&checkpoint, 720)
    ));
    lines.push("evidence:".to_string());

    let source_insert_at = lines.len() - 2;
    let mut session_sources = Vec::new();
    let mut omitted = 0usize;
    for (index, tc) in tool_calls.iter().enumerate() {
        let result = group.iter().skip(1).find_map(|idx| {
            let m = messages.get(*idx)?;
            if m.tool_call_id.as_deref() == Some(tc.id.as_str()) {
                Some(m)
            } else {
                None
            }
        });
        let result_text = result
            .map(|message| value_to_string(&message.content))
            .unwrap_or_default();
        if let Some(call) = result.and_then(|message| session_calls.get(message))
            && let Some(source) =
                super::tool_overflow::session_snapshot_source_line(call, &result_text)
        {
            if !session_sources.contains(&source) {
                session_sources.push(source);
            }
            if !is_preserved_tool_overflow_stub(&result_text) {
                // The group archive contains the serialized read-only tool result.
                // Its inline metadata carries the source without quoting a fragment.
                continue;
            }
        }
        // Task recovery locators and modest results remain inline beyond the
        // ordinary recall limit; the group archive retains other omitted output.
        let retain_short_result =
            archive_file_path.is_some() && !tool_result_can_fold(&tc.function.name, &result_text);
        if index >= 8
            && !retain_short_result
            && !is_preserved_tool_overflow_stub(&result_text)
            && crate::ai::tools::tool_history_policy(&tc.function.name).prune_policy()
                != crate::ai::tools::registry::common::ToolPrunePolicy::AfterIntegration
        {
            omitted += 1;
            continue;
        }
        let recall = if result.is_none() {
            "no tool result was persisted (interrupted or unanswered)".to_string()
        } else {
            tool_result_recall_text(
                tc,
                &result_text,
                overflow_dir,
                archive_file_path.is_some(),
                &mut archives,
            )?
        };
        let invocation = tool_call_invocation_recall(tc);
        let target = tool_call_target_recall(tc);
        lines.push(format!(
            "- {}{}{} => {}",
            tc.function.name, target, invocation, recall
        ));
    }
    if omitted > 0 {
        lines.push(format!("- ... ({omitted} more tools omitted)"));
    }
    lines.splice(source_insert_at..source_insert_at, session_sources);
    // Distinguish saved results from the fold-time projection, which may already
    // contain lossy summaries. Neither missing detail nor an unreadable archive
    // authorizes replaying historical tools; new observations are separate work.
    let has_recoverable_result = tool_calls
        .iter()
        .any(|tool_call| is_non_compressible_tool(&tool_call.function.name))
        || group.iter().skip(1).any(|idx| {
            messages.get(*idx).is_some_and(|message| {
                is_preserved_tool_overflow_stub(&value_to_string(&message.content))
            })
        });
    if has_recoverable_result {
        lines.push("compression_decision: reuse the evidence above; recover exact historical text only by reading its saved source. If recovery fails, missing detail stays unknown; do not replay the original action.".to_string());
    } else if archive_file_path.is_some() {
        lines.push("compression_decision: `archive_file_path` holds the fold-time projection - full text if it survived lossy summarization, else only a summary. Read it for saved historical content; missing detail stays unknown, never reconstruct it by replaying tools.".to_string());
    } else {
        lines.push("compression_decision: no archive was written for this fold (overflow disabled); the evidence above is the only inline record. Omitted historical detail is unknown; do not replay tools to recover it. The original is unavailable in this fold; do not reconstruct or guess its contents.".to_string());
    }

    let mut note = Message {
        role: ROLE_INTERNAL_NOTE.to_string(),
        content: Value::String(lines.join("\n")),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    super::folded_prune::attach_provenance(
        &mut note,
        messages,
        group,
        archive_file_path.as_deref(),
    );
    // Account for all fields, including the note's provenance. Reject plans
    // that merely exchange a small group for larger recovery boilerplate.
    if char_budget.message_chars(&note) >= original_chars {
        return None;
    }
    Some((note, archives))
}

fn parsed_tool_args(tool_call: &ToolCall) -> Option<Value> {
    serde_json::from_str::<Value>(&tool_call.function.arguments).ok()
}

fn reconstructed_tool_call_checkpoint(tool_calls: &[ToolCall], all_calls_answered: bool) -> String {
    let mut calls = Vec::new();
    for tool_call in tool_calls.iter().take(4) {
        let target = tool_call_target_recall(tool_call);
        let invocation = tool_call_invocation_recall(tool_call);
        let detail = format!("{target}{invocation}");
        calls.push(format!("{}{}", tool_call.function.name, detail));
    }
    if tool_calls.len() > 4 {
        calls.push(format!("... {} more tool calls", tool_calls.len() - 4));
    }
    let activity = if all_calls_answered {
        "reconstructed completed tool activity"
    } else {
        "reconstructed interrupted tool activity (not all tool calls have persisted results)"
    };
    format!(
        "no assistant narration was persisted; {activity}: {}",
        calls.join("; ")
    )
}

fn arg_string(args: &Value, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| args.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToString::to_string)
}

fn arg_u64(args: &Value, key: &str) -> Option<u64> {
    args.get(key)
        .and_then(|value| value.as_u64().or_else(|| value.as_str()?.parse().ok()))
}

fn tool_call_target_recall(tool_call: &ToolCall) -> String {
    let Some(args) = parsed_tool_args(tool_call) else {
        return String::new();
    };
    let mut fields = Vec::new();
    match tool_call.function.name.as_str() {
        "read_file" => {
            if let Some(path) = arg_string(&args, &["file_path", "path", "filePath"]) {
                fields.push(format!(
                    "file: {}",
                    truncate_to_chars(&normalize_whitespace(&path), 240)
                ));
            }
            if let Some(offset) = arg_u64(&args, "offset") {
                if let Some(limit) = arg_u64(&args, "limit") {
                    fields.push(format!(
                        "range: lines={}..{}",
                        offset,
                        offset.saturating_add(limit.saturating_sub(1))
                    ));
                } else {
                    fields.push(format!("range: offset={offset}"));
                }
            } else if let Some(limit) = arg_u64(&args, "limit") {
                fields.push(format!("range: first {limit} lines"));
            }
        }
        "tree" => {
            if let Some(path) = arg_string(&args, &["path"]) {
                fields.push(format!(
                    "path: {}",
                    truncate_to_chars(&normalize_whitespace(&path), 160)
                ));
            }
        }
        "write_file" | "create_file" | "edit_file" => {
            if let Some(path) = arg_string(&args, &["file_path", "path", "filePath"]) {
                fields.push(format!(
                    "file: {}",
                    truncate_to_chars(&normalize_whitespace(&path), 240)
                ));
            }
        }
        _ => {}
    }

    if fields.is_empty() {
        String::new()
    } else {
        format!(" [{}]", fields.join("; "))
    }
}

/// An `execute_command` result by itself cannot say which question it answered.
/// Tool group folding removes the original tool_call, so the command and cwd must
/// stay in the recall text; otherwise multiple indistinguishable "successful but
/// empty" git logs would degrade into records the model treats as never run and
/// starts investigating again.
fn tool_call_invocation_recall(tool_call: &ToolCall) -> String {
    if tool_call.function.name != "execute_command" {
        return String::new();
    }

    let args = serde_json::from_str::<Value>(&tool_call.function.arguments).ok();
    let command = args
        .as_ref()
        .and_then(crate::ai::tools::service::execute_command_arg)
        .map(|command| truncate_to_chars(&normalize_whitespace(command), 720));
    let cwd = args
        .as_ref()
        .and_then(|args| args.get("cwd"))
        .and_then(Value::as_str)
        .filter(|cwd| !cwd.trim().is_empty())
        .map(|cwd| truncate_to_chars(&normalize_whitespace(cwd), 240));

    let mut fields = Vec::with_capacity(2);
    if let Some(command) = command.filter(|command| !command.is_empty()) {
        fields.push(format!("command: {command}"));
    }
    if let Some(cwd) = cwd.filter(|cwd| !cwd.is_empty()) {
        fields.push(format!("cwd: {cwd}"));
    }
    if fields.is_empty() {
        String::new()
    } else {
        format!(" [{}]", fields.join("; "))
    }
}

#[cfg(test)]
mod cmd_alias_tests {
    use super::*;

    #[test]
    fn cmd_alias_history_recall_preserves_command_and_canonical_precedence() {
        let call = |args: Value| ToolCall {
            id: "alias-recall".to_string(),
            tool_type: "function".to_string(),
            function: crate::ai::types::FunctionCall {
                name: "execute_command".to_string(),
                arguments: args.to_string(),
            },
        };
        let canonical = call(serde_json::json!({"command": "cat src/alias.txt"}));
        for args in [
            serde_json::json!({"cmd": "cat src/alias.txt"}),
            serde_json::json!({"command": "cat src/alias.txt", "cmd": "touch src/wrong.txt"}),
        ] {
            let alias = call(args);
            assert_eq!(
                tool_call_invocation_recall(&alias),
                " [command: cat src/alias.txt]"
            );
            assert_eq!(
                super::super::tool_overflow::build_tool_overflow_recall_lines(
                    "execute_command",
                    &alias.function.arguments
                ),
                super::super::tool_overflow::build_tool_overflow_recall_lines(
                    "execute_command",
                    &canonical.function.arguments
                )
            );
        }
        let unrelated = super::super::tool_overflow::build_tool_overflow_recall_lines(
            "shell",
            r#"{"cmd":"cat src/alias.txt"}"#,
        );
        assert!(unrelated.is_empty());
    }
}

/// Plan recovery text and archive writes for tool group folding. Return `None`
/// when high-precision evidence cannot be made recoverable, so the caller keeps
/// the whole group. The fold plan commits writes only after acceptance.
fn tool_result_recall_text(
    tool_call: &ToolCall,
    result_text: &str,
    overflow_dir: Option<&Path>,
    group_archived: bool,
    archives: &mut Vec<PlannedArchiveWrite>,
) -> Option<String> {
    let tool_name = tool_call.function.name.as_str();
    if super::dedup::is_dedup_stub_text(result_text) {
        // A dedup stub is already a pointer plus a bounded excerpt. Embedding it
        // whole made the fold note no smaller than the stubs it replaced, so the
        // net-growth guard refused the fold and duplicates kept full stub size.
        //
        // The short line is a locator, not the evidence: it drops the stub's raw
        // excerpt. Use it only when the group archive keeps the full stub
        // reachable; otherwise keep the stub verbatim so the projection retains
        // the original path and excerpt.
        if group_archived {
            return Some(super::dedup::dedup_stub_fold_recall_line(result_text));
        }
        return Some(append_original_recall_lines(
            result_text.to_string(),
            tool_call,
            result_text,
        ));
    }
    // Existing spill stubs already name the saved historical result. Keep that
    // exact locator for every policy, rather than summarizing the stub into its
    // original target or spilling the stub itself as if it were the result.
    if is_preserved_tool_overflow_stub(result_text) {
        let Some(archive_path_line) = preserved_archive_file_path_line(result_text) else {
            // Pointerless stubs can carry canonical-history/task recovery. Do
            // not replace that recovery contract with a guessed archive path.
            return Some(result_text.to_string());
        };
        if tool_name == "read_file" {
            return Some(precision_grounding_tool_recall(
                tool_call,
                result_text,
                Some(archive_path_line),
            ));
        }
        let recall = if tool_name == "execute_command" {
            preserved_file_path_line(result_text).unwrap_or(archive_path_line)
        } else {
            archive_path_line
        };
        return Some(append_original_recall_lines(recall, tool_call, result_text));
    }
    // Keep modest results (including generic truncation stubs) byte-exact in
    // the evidence note. The group archive recovers the original protocol and
    // assistant state, so no per-result spill or second stub is needed.
    if group_archived && !tool_result_can_fold(tool_name, result_text) {
        return Some(append_original_recall_lines(
            result_text.to_string(),
            tool_call,
            result_text,
        ));
    }
    if !is_non_compressible_tool(tool_name) || result_text.trim().is_empty() {
        return Some(tool_result_recall_one_liner(result_text));
    }

    let original_recall_lines =
        build_tool_overflow_recall_lines(&tool_call.function.name, &tool_call.function.arguments);
    let (preserved, archive) = plan_noncompressible_tool_result_for_fold(
        overflow_dir,
        &tool_call.id,
        tool_name,
        result_text,
        &original_recall_lines,
    )?;
    if let Some(archive) = archive {
        archives.push(archive);
    }
    let file_path_line = preserved_file_path_line(&preserved);
    let archive_path_line = preserved_archive_file_path_line(&preserved);

    if tool_name == "execute_command" {
        let full_output_hint = file_path_line
            .clone()
            .or_else(|| archive_path_line.clone())
            .unwrap_or_else(|| {
                "Historical log locator unavailable; missing detail is unknown.".to_string()
            });

        let recall = command_result_recall(result_text);
        let recall_lower = recall.to_ascii_lowercase();
        let has_error_signal = recall_lower.contains("error")
            || recall_lower.contains("failed")
            || recall_lower.contains("panic")
            || recall_lower.contains("blocked")
            || recall_lower.contains("aborting")
            || recall_lower.contains("could not compile");
        if has_error_signal {
            return Some(append_original_recall_lines(
                format!(
                    "{}\n  {}\n  - Error signals were observed; read the saved `file_path` for exact historical diagnostics, never replay the command for recovery.",
                    recall, full_output_hint
                ),
                tool_call,
                &preserved,
            ));
        }
        return Some(append_original_recall_lines(
            format!("{}\n  {}", recall, full_output_hint),
            tool_call,
            &preserved,
        ));
    }

    if tool_name == "read_file" {
        return Some(precision_grounding_tool_recall(
            tool_call,
            &preserved,
            archive_path_line,
        ));
    }

    Some(append_original_recall_lines(
        archive_path_line.unwrap_or_else(|| {
            "Historical result locator unavailable; missing detail is unknown.".to_string()
        }),
        tool_call,
        &preserved,
    ))
}

/// Tool group folding is the second compression level: the `original_*` call
/// anchors in first-level stubs must not be dropped a second time.
///
/// Rebuild them from ToolCall arguments that are still present; fall back to the
/// anchors already in the stub when the format is old or argument parsing fails.
/// That way, even when history retains only internal archive paths, the model
/// still knows what the original file, command, or search was.
fn append_original_recall_lines(
    mut recall: String,
    tool_call: &ToolCall,
    preserved: &str,
) -> String {
    for line in collect_original_recall_lines(tool_call, preserved) {
        recall.push_str("\n  ");
        recall.push_str(&line);
    }
    recall
}

fn collect_original_recall_lines(tool_call: &ToolCall, preserved: &str) -> Vec<String> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    let from_call =
        build_tool_overflow_recall_lines(&tool_call.function.name, &tool_call.function.arguments);
    let from_preserved = preserved.lines().filter_map(|line| {
        let line = line.trim();
        (line.starts_with("- original_") || is_task_evidence_review_line(line)).then_some(line)
    });

    for line in from_call.iter().map(String::as_str).chain(from_preserved) {
        if seen.insert(line.to_string()) {
            out.push(line.to_string());
        }
    }
    out
}

fn preserved_file_path_value(preserved: &str) -> Option<String> {
    preserved
        .lines()
        .map(str::trim)
        .find_map(|line| {
            line.strip_prefix("- file_path: ")
                .or_else(|| line.strip_prefix("file_path:"))
                .map(str::trim)
        })
        .filter(|path| !path.is_empty())
        // Recovery locators are opaque paths, not display prose. Truncation or
        // whitespace normalization can make the only historical source unreadable.
        .map(|path| stub_archive_display_path(Path::new(path)))
}

fn preserved_file_path_line(preserved: &str) -> Option<String> {
    preserved_file_path_value(preserved).map(|path| format!("- file_path: {path}"))
}

/// Distinguish the archived historical result from the invocation's original
/// target. Reading the latter observes current state rather than recovering it.
fn preserved_archive_file_path_line(preserved: &str) -> Option<String> {
    preserved_file_path_value(preserved).map(|path| format!("- archive_file_path: {path}"))
}

/// First-level overflow stubs already carry head/tail previews; keep a few
/// previews during second-level tool-group folding too, so the history does not
/// degrade into just the two path entries `original_file_path`/`archive_file_path`,
/// leaving the model without the state of "what was seen in the file" after
/// compression.
fn preserved_preview_recall(preserved: &str, max_lines: usize) -> Option<String> {
    let mut in_preview = false;
    let mut lines = Vec::new();
    for line in preserved.lines() {
        let trimmed = line.trim();
        if !in_preview {
            if trimmed.starts_with("Preview (") {
                in_preview = true;
            }
            continue;
        }
        if trimmed.is_empty()
            || (trimmed.starts_with("... [") && trimmed.contains("omitted"))
            || trimmed.starts_with("[[")
        {
            continue;
        }
        let normalized = truncate_to_chars(&normalize_whitespace(trimmed), 180);
        if normalized.is_empty() {
            continue;
        }
        lines.push(normalized);
        if lines.len() >= max_lines {
            break;
        }
    }

    (!lines.is_empty()).then(|| format!("preview: {}", lines.join(" | ")))
}

fn precision_grounding_tool_recall(
    tool_call: &ToolCall,
    preserved: &str,
    archive_path_line: Option<String>,
) -> String {
    let mut lines = Vec::new();
    if let Some(preview) = preserved_preview_recall(preserved, 12) {
        lines.push(preview);
    }
    lines.extend(collect_original_recall_lines(tool_call, preserved));
    if let Some(archive_path_line) = archive_path_line {
        lines.push(archive_path_line);
    }

    match tool_call.function.name.as_str() {
        "read_file" => lines.push(
            "Use preview and original invocation anchors for recall; read `archive_file_path` for exact historical content. Reading `original_file_path` observes current state, not the saved result.".to_string(),
        ),
        _ => {}
    }

    if lines.is_empty() {
        "Historical source unavailable; missing detail is unknown.".to_string()
    } else {
        lines.join("\n  ")
    }
}

/// Select the first output line, diagnostic lines, and a tail line if the signal
/// limit allows. The caller plans the full-output archive; this bounded recall
/// helps the model choose its next step without re-running the command.
fn command_result_recall(result_text: &str) -> String {
    const MAX_SIGNALS: usize = 5;
    const MAX_CHARS: usize = 720;

    let lines = result_text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    if lines.is_empty() {
        return "command produced no output".to_string();
    }

    let mut signals = Vec::with_capacity(MAX_SIGNALS + 2);
    push_command_signal(&mut signals, lines[0]);
    for line in &lines {
        let lower = line.to_ascii_lowercase();
        let diagnostic = lower.contains("error")
            || lower.contains("failed")
            || lower.contains("panic")
            || lower.contains("test result:")
            || lower.contains("failures:")
            || lower.contains("could not compile")
            || lower.contains("aborting due to");
        if diagnostic {
            push_command_signal(&mut signals, line);
            if signals.len() >= MAX_SIGNALS {
                break;
            }
        }
    }
    if signals.len() < MAX_SIGNALS {
        push_command_signal(&mut signals, lines[lines.len() - 1]);
    }

    truncate_to_chars(&signals.join(" | "), MAX_CHARS)
}

fn push_command_signal(signals: &mut Vec<String>, line: &str) {
    let line = truncate_to_chars(&normalize_whitespace(line), 220);
    if !line.is_empty() && !signals.iter().any(|existing| existing == &line) {
        signals.push(line);
    }
}

/// Keep recent tool groups verbatim within the current user turn during the
/// LLM-summary fallback. Earlier same-turn groups may become evidence notes so
/// compression can reclaim bulk without a cross-turn boundary.
pub(super) const MID_TURN_LLM_SUMMARY_KEEP_RECENT_TOOL_GROUPS: usize = 4;

/// Return the message indices of all tool results in the most recent
/// `keep_recent_groups` groups with matching tool results.
///
/// One assistant(tool_calls) may issue any number of parallel calls. The
/// protection window must be computed per atomic group, not cut by tool message
/// count; otherwise a batch could end up with some results still in context and
/// others already offloaded/deduped, forcing the model to re-read the missing
/// files.
pub(super) fn recent_tool_group_message_indices(
    messages: &[Message],
    keep_recent_groups: usize,
) -> FxHashSet<usize> {
    recent_tool_group_message_indices_from(messages.iter(), keep_recent_groups)
}

/// Borrowing variant of [`recent_tool_group_message_indices`] for callers that
/// hold messages in a container other than a plain slice.
pub(super) fn recent_tool_group_message_indices_from<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
    keep_recent_groups: usize,
) -> FxHashSet<usize> {
    recent_tool_result_groups_from(messages, keep_recent_groups)
        .into_iter()
        .flatten()
        .collect()
}

/// Indices of every message in the most recent `keep_recent_groups` groups:
/// the assistant anchor that carries the narration plus its tool results.
pub(super) fn recent_tool_group_member_indices_from<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
    keep_recent_groups: usize,
) -> FxHashSet<usize> {
    recent_tool_groups_with_anchors(messages, keep_recent_groups)
        .into_iter()
        .flat_map(|(anchor, results)| std::iter::once(anchor).chain(results))
        .collect()
}

/// Return the tool result indices of the most recent `keep_recent_groups` groups
/// with matching results, preserving group boundaries even for partial batches.
pub(super) fn recent_tool_result_groups(
    messages: &[Message],
    keep_recent_groups: usize,
) -> Vec<Vec<usize>> {
    recent_tool_result_groups_from(messages.iter(), keep_recent_groups)
}

fn recent_tool_result_groups_from<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
    keep_recent_groups: usize,
) -> Vec<Vec<usize>> {
    recent_tool_groups_with_anchors(messages, keep_recent_groups)
        .into_iter()
        .map(|(_, results)| results)
        .collect()
}

/// Most recent tool groups as `(assistant anchor index, tool result indices)`,
/// newest first, preserving group boundaries even for partial batches.
fn recent_tool_groups_with_anchors<'a>(
    messages: impl IntoIterator<Item = &'a Message>,
    keep_recent_groups: usize,
) -> Vec<(usize, Vec<usize>)> {
    if keep_recent_groups == 0 {
        return Vec::new();
    }
    let messages: Vec<&Message> = messages.into_iter().collect();

    let mut groups = Vec::<(usize, Vec<usize>)>::new();
    for (anchor, assistant) in messages.iter().enumerate() {
        if assistant.role != "assistant" {
            continue;
        }
        let Some(calls) = assistant
            .tool_calls
            .as_ref()
            .filter(|calls| !calls.is_empty())
        else {
            continue;
        };
        let call_ids: FxHashSet<&str> = calls.iter().map(|call| call.id.as_str()).collect();
        let mut result_indices = Vec::new();
        // Producers currently keep tool results adjacent to their assistant
        // anchor. A non-tool message ends this span: later matching results
        // would lose retention protection (or the whole group if the note comes
        // first). If internal/side notes may be interleaved here, skip those
        // notes explicitly without crossing a real protocol boundary.
        for (idx, message) in messages.iter().enumerate().skip(anchor + 1) {
            if message.role != "tool" {
                break;
            }
            match message.tool_call_id.as_deref() {
                Some(id) if call_ids.contains(id) => result_indices.push(idx),
                _ => break,
            }
        }
        if !result_indices.is_empty() {
            groups.push((anchor, result_indices));
        }
    }

    groups.into_iter().rev().take(keep_recent_groups).collect()
}

/// Build a bounded recall anchor, preferring `original_*`, then
/// `archive_file_path`, then `file_path` pointers before falling back to the
/// first non-empty result line.
fn tool_result_recall_one_liner(result_text: &str) -> String {
    if let Some(original_line) = result_text
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("- original_"))
    {
        return truncate_to_chars(&normalize_whitespace(original_line), 220);
    }
    if let Some(path_line) = result_text
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("- archive_file_path:"))
    {
        return truncate_to_chars(&normalize_whitespace(path_line), 220);
    }
    if let Some(path_line) = result_text
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("- file_path:") || line.starts_with("file_path:"))
    {
        return truncate_to_chars(&normalize_whitespace(path_line), 200);
    }
    let first_meaningful = result_text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    truncate_to_chars(&normalize_whitespace(first_meaningful), 160)
}

/// Extract `file_path` (or the compatible `path`) from a tool call's JSON
/// `arguments`. `apply_patch` may also write the target inside the `patch` body's
/// `*** Update File: <path>` / `*** Add File: <path>` / `*** Delete File: <path>` /
/// `*** Replace in line: <path>` envelopes; parse those as a fallback.
fn extract_file_path_args(arguments: &str) -> Vec<String> {
    let Ok(v) = serde_json::from_str::<Value>(arguments) else {
        return Vec::new();
    };
    if let Some(p) = v.get("file_path").and_then(|x| x.as_str()) {
        return vec![p.to_string()];
    }
    if let Some(p) = v.get("path").and_then(|x| x.as_str()) {
        return vec![p.to_string()];
    }
    if let Some(patch) = v.get("patch").and_then(|x| x.as_str()) {
        return patch
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim_start();
                trimmed
                    .strip_prefix("*** Update File:")
                    .or_else(|| trimmed.strip_prefix("*** Add File:"))
                    .or_else(|| trimmed.strip_prefix("*** Delete File:"))
                    .or_else(|| trimmed.strip_prefix("*** Replace in line:"))
                    .map(|rest| rest.trim().to_string())
            })
            .collect();
    }
    Vec::new()
}

/// Scan the whole message stream for the set of target file paths whose most
/// recent `apply_patch` failed with no later success on the same path.
///
/// When the folder hits a tool group that reads these paths via `read_file`, it
/// skips folding so the model can still see the original file content to construct
/// exact patch context. Rule: record, in message order, the most recent
/// `apply_patch` result per path; a result content starting with `Successfully
/// patched` counts as success, anything else as failure. Only paths whose final
/// state is "failed" are kept — a later successful patch on the same path lifts
/// the protection automatically. Once the failed `apply_patch` call itself is
/// compressed out of history, the path disappears with it, so the protection scope
/// is naturally bounded (usually 1–3 files).
fn collect_pending_patch_paths(messages: &[Message]) -> FxHashSet<String> {
    // Collect apply_patch targets first so histories without apply_patch calls
    // never materialize any tool result content; only results matching a patch
    // call id are stringified below.
    let mut patch_calls: Vec<(&str, Vec<String>)> = Vec::new();
    for m in messages {
        if m.role != "assistant" {
            continue;
        }
        let Some(tcs) = m.tool_calls.as_ref() else {
            continue;
        };
        for tc in tcs {
            if tc.function.name != "apply_patch" {
                continue;
            }
            let paths = extract_file_path_args(&tc.function.arguments);
            if paths.is_empty() {
                continue;
            }
            patch_calls.push((tc.id.as_str(), paths));
        }
    }
    if patch_calls.is_empty() {
        return FxHashSet::default();
    }
    let wanted_ids: FxHashSet<&str> = patch_calls.iter().map(|(id, _)| *id).collect();
    // tool_call_id → tool result text (later duplicate rows overwrite earlier ones)
    let mut result_by_id: FxHashMap<&str, String> = FxHashMap::default();
    for m in messages {
        if m.role != "tool" {
            continue;
        }
        let Some(id) = m.tool_call_id.as_deref() else {
            continue;
        };
        if wanted_ids.contains(id) {
            result_by_id.insert(id, value_to_string(&m.content));
        }
    }
    // path → whether the most recent apply_patch succeeded
    let mut last_state: FxHashMap<String, bool> = FxHashMap::default();
    for (id, paths) in patch_calls {
        let result = result_by_id.get(id).map(String::as_str).unwrap_or("");
        let succeeded = result.trim_start().starts_with("Successfully patched");
        for path in paths {
            last_state.insert(path, succeeded);
        }
    }
    last_state
        .into_iter()
        .filter(|(_, ok)| !*ok)
        .map(|(p, _)| p)
        .collect()
}

/// Cached fold output for one assistant tool group. The stub and archives are
/// pure functions of the unchanged group messages, overflow sink, protected
/// call ids, and char budget, so progressive keep windows can reuse them
/// instead of re-planning the same group once per window.
#[derive(Clone)]
struct CachedGroupFold {
    stub: Message,
    archives: Vec<PlannedArchiveWrite>,
}

/// Reuses invariant fold inputs and per-group fold plans across the
/// progressive keep windows planned over one unchanged message snapshot.
pub(super) struct ToolGroupFoldPlanner<'a> {
    messages: &'a [Message],
    overflow_dir: Option<&'a Path>,
    protected_tool_call_ids: &'a FxHashSet<String>,
    char_budget: CharBudget,
    group_anchors: Vec<usize>,
    // Invariant inputs and per-group results are derived lazily: windows that
    // return before folding must not pay for retention, pending-patch, or
    // session-snapshot scans that they never use.
    answered_group_anchors: Option<Vec<usize>>,
    pending_patch_paths: Option<FxHashSet<String>>,
    session_calls: Option<SessionSnapshotCalls>,
    group_plans: FxHashMap<usize, Option<CachedGroupFold>>,
}

impl<'a> ToolGroupFoldPlanner<'a> {
    pub(super) fn new(
        messages: &'a [Message],
        overflow_dir: Option<&'a Path>,
        protected_tool_call_ids: &'a FxHashSet<String>,
        char_budget: CharBudget,
    ) -> Self {
        // Locate the start of every assistant(tool_calls) message as a tool group anchor.
        let group_anchors: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| {
                let has_calls = m
                    .tool_calls
                    .as_ref()
                    .map(|calls| !calls.is_empty())
                    .unwrap_or(false);
                (m.role == "assistant" && has_calls).then_some(idx)
            })
            .collect();
        Self {
            messages,
            overflow_dir,
            protected_tool_call_ids,
            char_budget,
            group_anchors,
            answered_group_anchors: None,
            pending_patch_paths: None,
            session_calls: None,
            group_plans: FxHashMap::default(),
        }
    }

    fn cached_group_fold(&mut self, anchor: usize, group: &[usize]) -> Option<CachedGroupFold> {
        if let Some(cached) = self.group_plans.get(&anchor) {
            return cached.clone();
        }
        let messages = self.messages;
        // Keep reads of pending patch targets verbatim so retries can reconstruct
        // exact patch context. Protection ends when a later patch succeeds or the
        // relevant call leaves the projection.
        let pending_patch_paths = self
            .pending_patch_paths
            .get_or_insert_with(|| collect_pending_patch_paths(messages));
        let session_calls = self
            .session_calls
            .get_or_insert_with(|| SessionSnapshotCalls::new(messages));
        let fold = if group_reads_pending_patch_target(messages, group, &*pending_patch_paths) {
            None
        } else {
            plan_tool_call_group_fold(
                messages,
                group,
                self.overflow_dir,
                &*session_calls,
                self.char_budget,
            )
            .map(|(stub, archives)| CachedGroupFold { stub, archives })
        };
        self.group_plans.insert(anchor, fold.clone());
        fold
    }

    pub(super) fn plan(&mut self, keep_recent_groups: usize) -> ToolGroupFoldPlan {
        if self.group_anchors.len() <= keep_recent_groups {
            return ToolGroupFoldPlan::unchanged(self.messages);
        }
        // When keep_recent_groups=0, fold all tool groups (fold_before_anchor takes
        // the end of the messages). Otherwise stop at the oldest protected answered
        // group; if fewer answers than the window exist, protect all of them.
        let fold_before_anchor = if keep_recent_groups == 0 {
            self.messages.len()
        } else {
            // Count only answered groups toward retention, matching the protection
            // used by result compression. Unanswered anchors before the boundary
            // may still fold, but their checkpoints must not describe completed
            // activity.
            let messages = self.messages;
            let answered_group_anchors = self.answered_group_anchors.get_or_insert_with(|| {
                recent_tool_groups_with_anchors(messages, messages.len())
                    .into_iter()
                    .rev()
                    .map(|(anchor, _)| anchor)
                    .collect()
            });
            if answered_group_anchors.is_empty() {
                return ToolGroupFoldPlan::unchanged(self.messages);
            }
            let boundary = answered_group_anchors
                .len()
                .saturating_sub(keep_recent_groups);
            answered_group_anchors[boundary]
        };

        let mut out: Vec<Message> = Vec::with_capacity(self.messages.len());
        let mut folded_groups = 0usize;
        let mut archives = Vec::new();
        let mut idx = 0usize;
        while idx < self.messages.len() {
            let message = &self.messages[idx];
            let has_calls = message
                .tool_calls
                .as_ref()
                .map(|calls| !calls.is_empty())
                .unwrap_or(false);
            // Only assistant(tool_calls) groups inside the fold region (earlier than
            // the recent retention window) are folded.
            if idx < fold_before_anchor && message.role == "assistant" && has_calls {
                let tool_call_ids: FxHashSet<&str> = message
                    .tool_calls
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|tc| tc.id.as_str())
                    .collect();
                if tool_call_ids
                    .iter()
                    .any(|id| self.protected_tool_call_ids.contains(*id))
                {
                    out.push(message.clone());
                    idx += 1;
                    continue;
                }
                // Collect matching consecutive responses without crossing a protocol boundary.
                let mut group = vec![idx];
                let mut cursor = idx + 1;
                while cursor < self.messages.len() && self.messages[cursor].role == "tool" {
                    match self.messages[cursor].tool_call_id.as_deref() {
                        Some(id) if tool_call_ids.contains(id) => group.push(cursor),
                        _ => break,
                    }
                    cursor += 1;
                }
                if let Some(fold) = self.cached_group_fold(idx, &group) {
                    out.push(fold.stub);
                    archives.extend(fold.archives);
                    folded_groups += 1;
                    idx = cursor;
                    continue;
                }
                // read_file groups targeting pending-patch paths and groups whose
                // planned fold is rejected stay verbatim; advance past the whole
                // group in one step, matching the per-message push order.
                for &gi in &group {
                    out.push(self.messages[gi].clone());
                }
                idx = cursor;
                continue;
            }
            out.push(message.clone());
            idx += 1;
        }
        ToolGroupFoldPlan {
            messages: out,
            folded_groups,
            archives,
            evidence_window: None,
        }
    }
}

pub(super) fn plan_early_tool_groups_with_budget(
    messages: &[Message],
    keep_recent_groups: usize,
    overflow_dir: Option<&Path>,
    protected_tool_call_ids: &FxHashSet<String>,
    char_budget: CharBudget,
) -> ToolGroupFoldPlan {
    ToolGroupFoldPlanner::new(messages, overflow_dir, protected_tool_call_ids, char_budget)
        .plan(keep_recent_groups)
}

/// Whether this tool group contains a `read_file` call whose `file_path` is
/// exactly a not-yet-successful `apply_patch` target. If so, the folder should
/// skip folding to preserve the original file content the model needs to retry
/// the patch.
fn group_reads_pending_patch_target(
    messages: &[Message],
    group: &[usize],
    pending_paths: &FxHashSet<String>,
) -> bool {
    let Some(assistant) = messages.get(group[0]) else {
        return false;
    };
    let Some(tcs) = assistant.tool_calls.as_ref() else {
        return false;
    };
    tcs.iter().any(|tc| {
        tc.function.name == "read_file"
            && extract_file_path_args(&tc.function.arguments)
                .into_iter()
                .any(|p| pending_paths.contains(&p))
    })
}

/// Fold earlier `assistant(tool_calls) + accompanying tool` groups in the message
/// sequence into one `internal_note` stub per group, keeping the most recent
/// `keep_recent_groups` groups verbatim plus all non-tool-group messages
/// (user / system / internal_note / plain-text assistant).
///
/// Key invariant: folding replaces the assistant and all of its tool responses
/// **as one whole group** with a single stub, so the pairing breakage of "keeping
/// assistant.tool_calls while dropping the accompanying tool responses" can never
/// happen (the OpenAI protocol requires the two to be paired). Groups containing
/// precision tools can be folded once their results stay inline or recoverable
/// through archives.
///
/// Returns the purely in-memory [`ToolGroupFoldPlan`]; the caller must explicitly
/// `commit` after deciding to adopt the candidate.
pub(super) fn plan_early_tool_groups(
    messages: &[Message],
    keep_recent_groups: usize,
    overflow_dir: Option<&Path>,
    protected_tool_call_ids: &FxHashSet<String>,
) -> ToolGroupFoldPlan {
    plan_early_tool_groups_with_budget(
        messages,
        keep_recent_groups,
        overflow_dir,
        protected_tool_call_ids,
        CharBudget::Payload,
    )
}

/// Number of `assistant(tool_calls)` group anchors, matching the collection in
/// [`plan_early_tool_groups`]. Lets ladder callers skip planning (and the
/// whole-history clone it performs) for windows that cannot fold anything.
pub(super) fn count_tool_group_anchors(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|m| {
            let has_calls = m
                .tool_calls
                .as_ref()
                .map(|calls| !calls.is_empty())
                .unwrap_or(false);
            m.role == "assistant" && has_calls
        })
        .count()
}

/// Convenience entry point for non-speculative calls: commit immediately after a
/// successful plan; if archiving fails, keep the original messages and never
/// produce a folded stub pointing at nonexistent evidence.
pub(super) fn fold_early_tool_groups(
    messages: &[Message],
    keep_recent_groups: usize,
    overflow_dir: Option<&Path>,
    protected_tool_call_ids: &FxHashSet<String>,
) -> (Vec<Message>, usize) {
    let plan = plan_early_tool_groups(
        messages,
        keep_recent_groups,
        overflow_dir,
        protected_tool_call_ids,
    );
    if !plan.commit() {
        return (messages.to_vec(), 0);
    }
    plan.into_result()
}
