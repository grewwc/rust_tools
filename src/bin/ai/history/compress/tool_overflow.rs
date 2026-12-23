//! Tool overflow handling and persisted summary construction.
//!
//! - `prepare_tool_messages_structured`: structurally trims tool messages
//! - `build_persisted_summary_text` / `build_persisted_summary_text_with_app`: builds the
//!   persisted summary
//! - `write_preserved_tool_overflow_file` and friends: write overflow content to archive files
//! - `structured_tool_output_summary`: structured summary of tool results
//! - `is_non_compressible_tool` / `is_preserved_user_or_image_stub`: tool classification helpers

use std::path::{Path, PathBuf};

use crate::ai::history::session_snapshot::{
    SOURCE_PREFIX, SessionSnapshot, SessionSnapshotCall, SessionSnapshotCalls,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;

use crate::ai::files::{
    diff_line_tags, extract_key_lines, preview_anchor, split_line_number_prefix,
};
use crate::ai::tools::task_tools::task_evidence_recovery_hint;
use crate::ai::{
    history::HistoryMessageSummarizer,
    tools::{
        storage::file_store::{FileStore, is_bare_file_name, session_asset_for_alias},
        tool_history_policy,
    },
};

use super::super::types::{Message, ROLE_INTERNAL_NOTE, is_system_like_role, retained_turn_start};
#[cfg(test)]
use super::keep_recent_user_turns_when_trimming;
use super::persisted::{
    ARCHIVE_DIRECTORY_PATH_PREFIX, ARCHIVE_FILE_PATH_PREFIX, archive_directory_path_from_line,
    archive_file_path_from_line,
};
use super::prune_authorization::referenced_task_ids;
use super::text_utils::{keep_ends_by_chars, summarize_text, truncate_to_chars};
use super::tool_groups::{recent_tool_group_message_indices, recent_tool_result_groups};
use super::{
    CharBudget, IMAGE_OVERFLOW_SPILL_MIN_CHARS, KEEP_RECENT_TOOL_GROUPS,
    KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MAX, KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MIN,
    KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS, PRESERVED_CONTENT_STUB_PREFIX,
    PRESERVED_IMAGE_OVERFLOW_DIR, PRESERVED_TOOL_OVERFLOW_DIR, PRESERVED_USER_OVERFLOW_DIR,
    PlannedArchiveWrite, RecentDialogue, SESSION_ASSET_ALIAS_DIRS, USER_OVERFLOW_SPILL_MIN_CHARS,
    automatic_summary_body, content_sha256_hex, keep_recent_user_turns_when_trimming_with_budget,
    message_contains_image, normalize_whitespace, redact_images_except_last,
    strip_nested_prior_summary_prefixes, tool_message_indices, value_to_string,
};

pub(super) const PRESERVED_TOOL_OVERFLOW_STUB_PREFIX: &str = "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]";
const PRESERVED_TOOL_OVERFLOW_HISTORY_RECOVERY_LINE: &str =
    "- recovery: canonical history; locate the full result using the retained task ids.";
const PRESERVED_TOOL_OVERFLOW_NO_ARCHIVE_WARNING: &str = "No archive file was written; the inline body is omitted, but canonical-history recovery above may still provide the full result. If that source is unavailable, do not reconstruct or guess omitted details.";
/// Automatic lossless folding must leave modest results readable inline.
pub(super) const TOOL_RESULT_FOLD_MIN_CHARS: usize = 4_096;
const LEGACY_PRESERVED_TOOL_OVERFLOW_STUB_PREFIX: &str =
    "Output preserved for non-compressible tool `";

/// Size eligibility is shared across tools; callers check policy and stub protection.
pub(super) fn tool_result_can_fold(_tool_name: &str, text: &str) -> bool {
    text.chars().count() > TOOL_RESULT_FOLD_MIN_CHARS
}

fn task_evidence_recall_lines(tool_name: &str, content: &str) -> Vec<String> {
    if tool_name != "task_evidence_read"
        && tool_history_policy(tool_name).prune_policy()
            != crate::ai::tools::registry::common::ToolPrunePolicy::AfterIntegration
    {
        return Vec::new();
    }
    task_evidence_review_lines(content)
}

fn task_evidence_object<'a>(value: &'a Value, task_id: &str) -> Option<&'a Value> {
    match value {
        Value::Object(object) => {
            if ["task_id", "runtime_task_id", "pool_task_id"]
                .into_iter()
                .any(|key| object.get(key).and_then(Value::as_str) == Some(task_id))
            {
                Some(value)
            } else {
                object
                    .values()
                    .find_map(|value| task_evidence_object(value, task_id))
            }
        }
        Value::Array(values) => values
            .iter()
            .find_map(|value| task_evidence_object(value, task_id)),
        _ => None,
    }
}

/// Keep task identity, reported state, and a bounded excerpt together with the
/// evidence source locator, even when a generic budget backstop runs later.
///
/// The review block is appended to preserved stubs, which bypass the physical
/// tool-result cap, and a result may name arbitrarily many task ids. Aggregation
/// therefore stops at the first of these bounds and records how many tasks were
/// left out. The character bound leaves room for the stub header, fingerprint,
/// and preview under the raw-result cap.
const TASK_EVIDENCE_REVIEW_MAX_TASKS: usize = 16;
const TASK_EVIDENCE_REVIEW_MAX_LINES: usize = 3 * TASK_EVIDENCE_REVIEW_MAX_TASKS;
const TASK_EVIDENCE_REVIEW_MAX_CHARS: usize = 8 * 1024;

#[cfg(test)]
#[path = "tool_overflow_contract_tests.rs"]
mod compression_contract_tests;

pub(super) fn task_evidence_review_lines(content: &str) -> Vec<String> {
    let envelope = serde_json::from_str::<Value>(content).ok();
    let mut task_ids = referenced_task_ids(content);
    let total_tasks = task_ids.len();
    task_ids.truncate(TASK_EVIDENCE_REVIEW_MAX_TASKS);
    let mut lines = Vec::new();
    let mut used_chars = 0usize;
    let mut processed_tasks = 0usize;
    for task_id in &task_ids {
        let mut task_lines = Vec::new();
        'task: {
            let review_field = |prefix: &str| {
                let prefix = format!("{prefix}task_id={task_id}; ");
                content
                    .lines()
                    .find_map(|line| line.trim_start().strip_prefix(&prefix))
            };
            let review_status = review_field("- task_status: ");
            let review_conclusion = review_field("- task_conclusion: ");
            if review_status.is_some() || review_conclusion.is_some() {
                // Review fields already bind each excerpt to its task. Preserve that
                // binding and its existing recovery source instead of parsing the
                // first status token or inventing a delivered-evidence locator.
                for prefix in [
                    "- task_evidence: ",
                    "- task_status: ",
                    "- task_conclusion: ",
                ] {
                    if let Some(value) = review_field(prefix) {
                        task_lines.push(format!("{prefix}task_id={task_id}; {value}"));
                    }
                }
                break 'task;
            }
            let record = envelope
                .as_ref()
                .and_then(|value| task_evidence_object(value, task_id));
            let marker = format!("[task_id={task_id}]");
            let body = content
                .split_once(&marker)
                .map(|(_, rest)| rest.split("[task_id=").next().unwrap_or(rest).trim())
                .unwrap_or(content);
            let status = record
                .and_then(|value| {
                    ["terminal_status", "status", "state"]
                        .into_iter()
                        .find_map(|key| value.get(key).and_then(Value::as_str))
                })
                .map(str::to_string)
                .or_else(|| {
                    body.lines().find_map(|line| {
                        line.trim_start()
                            .strip_prefix("[Task: ")?
                            .rsplit_once("] ")?
                            .1
                            .split_once(" after ")
                            .map(|(status, _)| status.trim().to_ascii_lowercase())
                    })
                })
                .or_else(|| {
                    [
                        "status=",
                        "\"terminal_status\":",
                        "\"status\":",
                        "\"state\":",
                    ]
                    .into_iter()
                    .find_map(|marker| {
                        let rest = body.split_once(marker)?.1.trim_start_matches([' ', '"']);
                        let token = rest
                            .split(|ch: char| !ch.is_ascii_alphabetic() && ch != '_')
                            .next()?;
                        (!token.is_empty()).then(|| token.to_string())
                    })
                });
            let excerpt = record
                .and_then(|value| value.get("payload").or_else(|| value.get("output")))
                .map(value_to_string)
                .unwrap_or_else(|| body.to_string());
            let excerpt = excerpt
                .trim_end_matches(crate::ai::tools::task_tools::SUBAGENT_PARENT_SUMMARY_REMINDER)
                .trim();
            let source = record
                .and_then(|value| value.get("source"))
                .or_else(|| envelope.as_ref().and_then(|value| value.get("source")))
                .and_then(Value::as_str)
                .filter(|source| matches!(*source, "progress" | "delivered"))
                .unwrap_or_else(|| {
                    // Older persisted progress snapshots predate the source field.
                    if record.is_some_and(|value| {
                        value.get("phase").is_some() && value.get("timeline").is_some()
                    }) {
                        "progress"
                    } else {
                        "delivered"
                    }
                });
            task_lines.push(format!(
                "- task_evidence: task_id={task_id}; {}",
                task_evidence_recovery_hint(task_id, source)
            ));
            // Missing state is explicit rather than inferring successful completion.
            task_lines.push(format!(
                "- task_status: task_id={task_id}; status={}",
                truncate_to_chars(
                    &normalize_whitespace(status.as_deref().unwrap_or("unknown")),
                    32
                )
            ));
            task_lines.push(format!(
                "- task_conclusion: task_id={task_id}; {}",
                keep_ends_by_chars(&normalize_whitespace(excerpt), 360)
            ));
        }
        let task_chars: usize = task_lines.iter().map(|line| line.chars().count() + 1).sum();
        if lines.len() + task_lines.len() > TASK_EVIDENCE_REVIEW_MAX_LINES
            || used_chars + task_chars > TASK_EVIDENCE_REVIEW_MAX_CHARS
        {
            break;
        }
        used_chars += task_chars;
        lines.extend(task_lines);
        processed_tasks += 1;
    }
    if processed_tasks < total_tasks {
        lines.push(format!(
            "- review lines truncated: {} more task(s)",
            total_tasks - processed_tasks
        ));
    }
    lines
}

/// Only complete model success authorizes an asynchronous summary candidate.
/// The caller prepares and segments fresh input before invoking this port.
pub(super) async fn build_persisted_summary_text_with_app(
    app: &(impl HistoryMessageSummarizer + ?Sized),
    messages: &[Message],
    max_chars: usize,
) -> Option<String> {
    if messages.is_empty() || max_chars == 0 {
        return None;
    }
    let summary = app.summarize_history_messages(messages, max_chars).await?;
    // Keep section boundaries for the incremental-memory record builder.
    let summary = summary.trim();
    (!summary.is_empty()).then(|| summary.to_string())
}

/// Preserve the row count so segmentation can retain original archive lines.
/// All lossy preparation stays speculative until the source-bound plan commits.
pub(super) fn prepare_persisted_summary_messages(messages: &mut [Message]) {
    prepare_tool_messages_structured(
        messages,
        360,
        // The shared size floor still applies without an overflow sink.
        0,
        KEEP_RECENT_TOOL_GROUPS,
        None,
        None,
        &FxHashSet::default(),
    );
    redact_images_except_last(messages, 0);
}

pub(super) fn normalize_internal_notes_for_summary_model(messages: &mut Vec<Message>) {
    // Prior model-authored memories never become input evidence for a new
    // increment. Their existing notes or archive pointers remain with callers.
    *messages = super::summary_delta_messages(messages);
}

/// Attempt structured summaries for eligible results that allow lossy compression.
/// Non-compressible results outside the protected windows may spill as preview
/// stubs when they exceed the shared floor and `max_chars_per_msg` and reach
/// `spill_min_chars`.
///
/// `spill_min_chars = 0` uses the shared per-result floor. Large task evidence
/// keeps its delivery locator and review excerpt in the replacement stub.
pub(super) fn prepare_tool_messages_structured(
    messages: &mut [Message],
    max_chars_per_msg: usize,
    spill_min_chars: usize,
    keep_recent_groups: usize,
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
    protected_tool_call_ids: &FxHashSet<String>,
) {
    let id_to_tool_name = build_tool_call_name_index(messages);
    let id_to_tool_args = build_tool_call_arguments_index(messages);
    let session_calls = SessionSnapshotCalls::new(messages);
    let indices = tool_message_indices(messages);
    let protected_indices = recent_tool_group_message_indices(messages, keep_recent_groups);
    let mut archive_index = overflow_dir.map(CommandArchiveIndex::new);
    // Older byte-identical copies are left for the dedup back-reference pass:
    // spilling them first replaces the content with an archive stub, and dedup
    // refuses to fold an already-archived stub, so the "reuse the canonical
    // full result" pointer the model needs would never be written.
    let mut newest_identical: rustc_hash::FxHashMap<u64, usize> = rustc_hash::FxHashMap::default();
    // Protected results still serve as canonical copies for older byte-identical
    // results, so they must participate in this index.
    for (idx, message) in messages.iter().enumerate() {
        if message.role != "tool" {
            continue;
        }
        let text = value_to_string(&message.content);
        if text.trim().is_empty() {
            continue;
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&text, &mut hasher);
        newest_identical.insert(std::hash::Hasher::finish(&hasher), idx);
    }
    for &idx in &indices {
        let text = value_to_string(&messages[idx].content);
        if text.trim().is_empty() {
            continue;
        }
        let identical_to_newer = {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&text, &mut hasher);
            newest_identical
                .get(&std::hash::Hasher::finish(&hasher))
                .copied()
                .is_some_and(|newest| {
                    newest != idx && value_to_string(&messages[newest].content) == text
                })
        };
        let message = &mut messages[idx];
        // Already-spilled precision tool results are stable pointers; a stub
        // must not be spilled again as if it were the original result.
        // Otherwise every compaction round would write a new `stub -> stub`
        // file, leaking disk space and forcing the model to follow layers of
        // pointers to reach the original evidence.
        if is_preserved_tool_overflow_stub(&text)
            || session_calls
                .get(message)
                .and_then(|call| call.snapshot(&text))
                .is_some()
        {
            continue;
        }

        let tool_name = message
            .tool_call_id
            .as_deref()
            .and_then(|id| id_to_tool_name.get(id))
            .map(|s| s.as_str());
        if !tool_result_can_fold(tool_name.unwrap_or("unknown_tool"), &text) {
            continue;
        }
        if let Some(name) = tool_name
            && is_non_compressible_tool(name)
        {
            // Results in the protected recent-group window are not spilled: files and
            // retrieval results read just now must remain fully visible in the
            // next request, otherwise the model sees an "evicted, please
            // re-read" stub and immediately re-issues the same read_file —
            // manifesting as endless re-reading when the session exceeds the
            // soft threshold and compaction runs every round. Only older
            // precision results outside the protected tail window are
            // zero-compression spilled to disk.
            let is_explicitly_protected = message
                .tool_call_id
                .as_ref()
                .is_some_and(|id| protected_tool_call_ids.contains(id));
            if !is_explicitly_protected
                && !identical_to_newer
                && !super::dedup::is_dedup_tool_stub(&message.content)
                && !protected_indices.contains(&idx)
                && text.chars().count() > max_chars_per_msg
                && text.chars().count() >= spill_min_chars
            {
                // When reading back an asset already archived for this session,
                // reuse the existing file so "spill → read-back → spill again"
                // does not mint a new file every time (consistent with Path C's
                // reuse logic).
                let existing_asset_path = overflow_dir.and_then(|dir| {
                    let archive_index = archive_index.as_mut()?;
                    message
                        .tool_call_id
                        .as_deref()
                        .and_then(|id| id_to_tool_args.get(id))
                        .and_then(|args| {
                            preserved_tool_overflow_path_in_arguments(
                                name,
                                args,
                                dir,
                                cwd,
                                &text,
                                archive_index,
                            )
                        })
                });
                let reused_existing = existing_asset_path.is_some();
                if let Some(path) = existing_asset_path.or_else(|| {
                    overflow_dir.and_then(|dir| {
                        write_preserved_tool_overflow_file(
                            dir,
                            message.tool_call_id.as_deref(),
                            name,
                            &text,
                        )
                    })
                }) {
                    if !reused_existing && let Some(index) = archive_index.as_mut() {
                        index.note_written(&path);
                    }
                    let recall_lines = message
                        .tool_call_id
                        .as_deref()
                        .and_then(|id| id_to_tool_args.get(id))
                        .map(|args| build_tool_overflow_recall_lines(name, args))
                        .unwrap_or_default();
                    let stub = profile_compression_stage!(
                        "prepare_preserved_stub",
                        build_preserved_tool_overflow_stub(&path, name, &text, &recall_lines)
                    );
                    // Keep the original text if its stub would not shrink it.
                    // An asset reused from the invocation may back another message's
                    // stub, so rejecting this replacement must not delete that asset.
                    if stub.chars().count() >= text.chars().count() {
                        if !reused_existing {
                            let _ = std::fs::remove_file(&path);
                            if let Some(index) = archive_index.as_mut() {
                                index.note_removed(&path);
                            }
                        }
                    } else {
                        message.content = Value::String(stub);
                    }
                }
            }
            continue;
        }

        if protected_indices.contains(&idx) {
            // Ordinary tool results in the protected recent-group window keep
            // their full text, avoiding damage to near-end context.
            continue;
        }

        let summary = profile_compression_stage!(
            "prepare_structured_summary",
            structured_tool_output_summary(&text, max_chars_per_msg)
        );
        if !summary.is_empty() && summary != text {
            message.content = Value::String(summary);
        }
    }
}

/// Spills older tool results that exceed the physical request-context cap.
///
/// The canonical history always keeps the original text; only the request-side
/// copy is modified here. The protected recent-group window stays raw even
/// above the cap. Older results spill only above both the cap and the shared
/// size floor, including results replayed after the SQLite snapshot watermark.
pub(in crate::ai) fn cap_oversized_tool_results_for_context(
    messages: &mut [Message],
    hard_cap_chars: usize,
    keep_recent_groups: usize,
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> usize {
    if hard_cap_chars == 0 {
        return 0;
    }
    // The protected tail window (most recent groups with results) stays raw
    // even when a result exceeds the inline cap; only older results spill.
    let protected = recent_tool_group_message_indices(messages, keep_recent_groups);

    // Cheap pre-scan (no index building, no string cloning): if no unprotected
    // result exceeds the cap there is nothing to do. This keeps the per-request
    // spill pass O(messages) instead of O(total argument bytes) for ordinary
    // sessions. The main loop separately excludes preserved stubs: exceeding a
    // caller's size cap must not turn an archive pointer into new evidence.
    let mut has_oversized = false;
    for idx in tool_message_indices(messages) {
        if keep_recent_groups > 0 && protected.contains(&idx) {
            continue;
        }
        if content_char_len(&messages[idx].content) > hard_cap_chars.max(TOOL_RESULT_FOLD_MIN_CHARS)
        {
            has_oversized = true;
            break;
        }
    }
    if !has_oversized {
        return 0;
    }

    // Built only when at least one result actually spills.
    let id_to_tool_name = build_tool_call_name_index(messages);
    let id_to_tool_args = build_tool_call_arguments_index(messages);
    let session_calls = SessionSnapshotCalls::new(messages);
    let mut archive_index = overflow_dir.map(CommandArchiveIndex::new);
    let mut capped = 0;
    for idx in tool_message_indices(messages) {
        if keep_recent_groups > 0 && protected.contains(&idx) {
            continue;
        }
        // Fast length gate without cloning; only oversized results pay the
        // value_to_string allocation.
        if content_char_len(&messages[idx].content)
            <= hard_cap_chars.max(TOOL_RESULT_FOLD_MIN_CHARS)
        {
            continue;
        }
        let text = value_to_string(&messages[idx].content);
        if is_preserved_tool_overflow_stub(&text) {
            continue;
        }

        let tool_call_id = messages[idx].tool_call_id.as_deref();
        let tool_name = tool_call_id
            .and_then(|id| id_to_tool_name.get(id))
            .map(String::as_str)
            .unwrap_or("unknown_tool");
        let recall_lines = tool_call_id
            .and_then(|id| id_to_tool_args.get(id))
            .map(|args| build_tool_overflow_recall_lines(tool_name, args))
            .unwrap_or_default();
        // When reading back an asset already archived for this session
        // (read_file / execute_command cat pointing at a direct child of
        // tool-overflow-compressed/), reuse the existing file instead of
        // writing another copy — otherwise "spill → read-back →
        // spill again" would generate a new archive on every read-back, with
        // the model forever re-reading along new pointers: an unbounded chain.
        // Consistent with Path C's reuse logic.
        let existing_asset_path = overflow_dir.and_then(|dir| {
            let archive_index = archive_index.as_mut()?;
            tool_call_id
                .and_then(|id| id_to_tool_args.get(id))
                .and_then(|args| {
                    preserved_tool_overflow_path_in_arguments(
                        tool_name,
                        args,
                        dir,
                        cwd,
                        &text,
                        archive_index,
                    )
                })
        });
        let wrote_new_archive = existing_asset_path.is_none();
        let archived = existing_asset_path.or_else(|| {
            overflow_dir.and_then(|dir| {
                write_preserved_tool_overflow_file(dir, tool_call_id, tool_name, &text)
            })
        });
        let snapshot = session_calls
            .get(&messages[idx])
            .and_then(|call| call.snapshot(&text));
        // A failed or ineligible archive write must retain the raw result. A
        // preview without an archive locator would otherwise discard the only
        // request-side copy of evidence that canonical history cannot restore
        // to this projection.
        let Some(path) = archived else { continue };
        if wrote_new_archive && let Some(index) = archive_index.as_mut() {
            index.note_written(&path);
        }
        let replacement = if let Some(snapshot) = snapshot {
            build_session_snapshot_pointer(&path, &snapshot)
        } else {
            build_preserved_tool_overflow_stub(&path, tool_name, &text, &recall_lines)
        };
        // Spilling must strictly free space. Keep the original when the
        // generated pointer or preview would be no smaller than its payload.
        // A reused asset may back another message's stub, so only remove an
        // archive written speculatively for this rejected replacement.
        if replacement.chars().count() >= text.chars().count() {
            if wrote_new_archive {
                let _ = std::fs::remove_file(&path);
                if let Some(index) = archive_index.as_mut() {
                    index.note_removed(&path);
                }
            }
            continue;
        }
        messages[idx].content = Value::String(replacement);
        capped += 1;
    }
    capped
}

/// The newest parallel batch may alone exceed the context window. Group-level
/// judgment still applies, but results registered as high-precision grounding
/// get an inline cap: results over budget are zero-compression spilled while
/// keeping a recallable stub. Aggregate results such as `task` / `task_wait`
/// do not register that flag and never crowd out the budget of evidence like
/// read_file.
pub(super) fn enforce_protected_precision_group_budget(
    messages: &mut [Message],
    keep_recent_groups: usize,
    inline_budget: usize,
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
    protected_tool_call_ids: &FxHashSet<String>,
    allow_overflow_protected: bool,
) {
    let Some(overflow_dir) = overflow_dir else {
        return;
    };
    let id_to_tool_name = build_tool_call_name_index(messages);
    let id_to_tool_args = build_tool_call_arguments_index(messages);
    let mut archive_index = CommandArchiveIndex::new(overflow_dir);

    for group in recent_tool_result_groups(messages, keep_recent_groups) {
        let mut precision_results: Vec<(usize, String, usize, bool)> = group
            .into_iter()
            .filter_map(|idx| {
                let tool_name = messages[idx]
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| id_to_tool_name.get(id))?;
                if !tool_history_policy(tool_name).counts_toward_precision_inline_budget() {
                    return None;
                }
                let text = value_to_string(&messages[idx].content);
                let chars = text.chars().count();
                let billable = !text.trim().is_empty() && !is_preserved_tool_overflow_stub(&text);
                Some((idx, tool_name.clone(), chars, billable))
            })
            .collect();

        // Results already spilled into stubs / empty text no longer count
        // toward the available budget: they are occupied by fixed protocol
        // text, and counting them would inflate total_chars and cause extra
        // spills of other results in the same group.
        let mut total_chars = precision_results
            .iter()
            .filter(|(_, _, _, billable)| *billable)
            .map(|(_, _, chars, _)| *chars)
            .sum::<usize>();
        precision_results.sort_unstable_by_key(|(_, _, chars, _)| std::cmp::Reverse(*chars));

        // Spill the largest results first, freeing enough space with the fewest
        // stubs; the rest of the group's evidence stays fully visible.
        for (idx, tool_name, _, _) in precision_results {
            if total_chars <= inline_budget {
                break;
            }
            let text = value_to_string(&messages[idx].content);
            if !tool_result_can_fold(&tool_name, &text) || is_preserved_tool_overflow_stub(&text) {
                continue;
            }
            // protected (current-turn) results stay as-is by default to remain
            // in context; only Path C's fallback allows a zero-compression
            // spill to an asset, so the original is recoverable instead of
            // being lost to later lossy truncation.
            if !allow_overflow_protected
                && messages[idx]
                    .tool_call_id
                    .as_ref()
                    .is_some_and(|id| protected_tool_call_ids.contains(id))
            {
                continue;
            }
            let text_len = text.chars().count();
            // When reading back an asset already archived for this session
            // (read_file pointing at a direct child of
            // tool-overflow-compressed/), reuse the existing file instead of
            // writing another copy — otherwise "spill → read-back
            // → spill again" would generate a new archive on every read-back,
            // forming an unbounded chain where the model never gets stable
            // content. Consistent with Path C's reuse logic.
            let tool_call_id = messages[idx].tool_call_id.as_deref();
            let existing_asset_path = tool_call_id
                .and_then(|id| id_to_tool_args.get(id))
                .and_then(|args| {
                    preserved_tool_overflow_path_in_arguments(
                        &tool_name,
                        args,
                        overflow_dir,
                        cwd,
                        &text,
                        &mut archive_index,
                    )
                });
            let (path, wrote_new) = if let Some(path) = existing_asset_path {
                (path, false)
            } else {
                let Some(path) = write_preserved_tool_overflow_file(
                    overflow_dir,
                    tool_call_id,
                    &tool_name,
                    &text,
                ) else {
                    continue;
                };
                (path, true)
            };
            if wrote_new {
                archive_index.note_written(&path);
            }
            let recall_lines = messages[idx]
                .tool_call_id
                .as_deref()
                .and_then(|id| id_to_tool_args.get(id))
                .map(|args| build_tool_overflow_recall_lines(&tool_name, args))
                .unwrap_or_default();
            let stub = build_preserved_tool_overflow_stub(&path, &tool_name, &text, &recall_lines);
            // Spilling must strictly free space: swapping a small result for a
            // larger stub is bloat, not compression — it inflates budget usage
            // and hides the real result from the model (an amplifying factor in
            // loops). On bloat, delete the just-written file and keep the
            // original text. An asset reused from the invocation may back
            // another message's stub, so rejecting this replacement must not
            // delete that asset.
            let stub_chars = stub.chars().count();
            if stub_chars >= text_len {
                if wrote_new {
                    let _ = std::fs::remove_file(&path);
                    archive_index.note_removed(&path);
                }
                continue;
            }
            messages[idx].content = Value::String(stub);
            // Accounting must include the stub's own size: subtracting only the
            // original underestimates remaining usage and skews budget
            // decisions.
            total_chars = total_chars
                .saturating_sub(text_len)
                .saturating_add(stub_chars);
        }
    }
}

/// Path C's global fallback: collect all protected results that forbid lossy
/// compression across tool groups and spill the largest originals first, until
/// the whole request returns to the hard target or no spillable candidates
/// remain. Candidates are widened to `!allows_lossy_compress()` (not just
/// high-precision inline-budget tools) so aggregate but non-compressible large
/// results like `task_wait` also take the lossless spill + file-pointer path
/// instead of being silently dropped by later lossy truncation.
pub(super) fn spill_protected_precision_to_fit(
    messages: &mut [Message],
    hard_target_chars: usize,
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
    protected_tool_call_ids: &FxHashSet<String>,
) -> usize {
    let Some(overflow_dir) = overflow_dir else {
        return 0;
    };
    let id_to_tool_name = build_tool_call_name_index(messages);
    let id_to_tool_args = build_tool_call_arguments_index(messages);
    let mut archive_index = CommandArchiveIndex::new(overflow_dir);
    let mut candidates = messages
        .iter()
        .enumerate()
        .filter_map(|(idx, message)| {
            let id = message.tool_call_id.as_ref()?;
            if !protected_tool_call_ids.contains(id) {
                return None;
            }
            let tool_name = id_to_tool_name.get(id)?;
            let text = value_to_string(&message.content);
            if !tool_result_can_fold(tool_name, &text) || is_preserved_tool_overflow_stub(&text) {
                return None;
            }
            // If the current turn reads this session's archive directly, Path C
            // must not copy the original again. Reusing the original asset's
            // pointer both preserves the hard target and avoids the "spill →
            // read-back → spill again" cycle.
            let existing_asset_path = id_to_tool_args.get(id).and_then(|args| {
                preserved_tool_overflow_path_in_arguments(
                    &tool_name,
                    args,
                    overflow_dir,
                    cwd,
                    &text,
                    &mut archive_index,
                )
            });
            (!text.trim().is_empty()
                && !is_preserved_tool_overflow_stub(&text)
                && !tool_history_policy(tool_name).allows_lossy_compress())
            .then(|| {
                (
                    idx,
                    tool_name.clone(),
                    existing_asset_path,
                    text.chars().count(),
                )
            })
        })
        .collect::<Vec<_>>();
    candidates.sort_unstable_by_key(|(_, _, _, chars)| std::cmp::Reverse(*chars));

    // Running total maintained incrementally instead of re-scanning the whole
    // sequence per candidate: the only mutation inside this loop is the content
    // swap on a single message (`messages[idx].content`), so the authoritative
    // `messages_total_chars` sum changes by exactly that message's billable
    // delta.
    let mut total = super::messages_total_chars(messages);
    let mut spilled = 0usize;
    for (idx, tool_name, existing_asset_path, _) in candidates {
        if total <= hard_target_chars {
            break;
        }
        let text = value_to_string(&messages[idx].content);
        let (path, wrote_new_archive) = if let Some(path) = existing_asset_path {
            (path, false)
        } else {
            let Some(path) = write_preserved_tool_overflow_file(
                overflow_dir,
                messages[idx].tool_call_id.as_deref(),
                &tool_name,
                &text,
            ) else {
                continue;
            };
            (path, true)
        };
        if wrote_new_archive {
            archive_index.note_written(&path);
        }
        let recall_lines = messages[idx]
            .tool_call_id
            .as_deref()
            .and_then(|id| id_to_tool_args.get(id))
            .map(|args| build_tool_overflow_recall_lines(&tool_name, args))
            .unwrap_or_default();
        let full_stub = build_preserved_tool_overflow_stub(&path, &tool_name, &text, &recall_lines);
        let replacement = if full_stub.chars().count() < text.chars().count() {
            full_stub
        } else if let Some(pointer_stub) = minimize_overflow_stub_to_pointer(&full_stub) {
            if pointer_stub.chars().count() < text.chars().count() {
                pointer_stub
            } else {
                if wrote_new_archive {
                    let _ = std::fs::remove_file(&path);
                    archive_index.note_removed(&path);
                }
                continue;
            }
        } else {
            if wrote_new_archive {
                let _ = std::fs::remove_file(&path);
                archive_index.note_removed(&path);
            }
            continue;
        };
        let before_billable = super::message_billable_chars(&messages[idx]);
        messages[idx].content = Value::String(replacement);
        let after_billable = super::message_billable_chars(&messages[idx]);
        total = total
            .saturating_sub(before_billable)
            .saturating_add(after_billable);
        // Debug-only oracle: the incremental total must always equal a full
        // rescan; compiles away in release builds.
        debug_assert_eq!(total, super::messages_total_chars(messages));
        spilled += 1;
    }
    spilled
}

/// Measure raw string or text-array payload size without allocating a `String`.
/// Text fields are counted before whitespace normalization; rendered separators
/// and attachment markers from `value_to_string` are excluded. Other values use
/// the same compact JSON rendering as `value_to_string`, streamed into a counter
/// so imported object-shaped tool results cannot bypass the cap.
fn content_char_len(content: &Value) -> usize {
    if let Some(s) = content.as_str() {
        return s.chars().count();
    }
    if let Some(arr) = content.as_array() {
        let mut total = 0usize;
        for item in arr {
            if let Some(obj) = item.as_object() {
                if obj.get("type").and_then(|t| t.as_str()) == Some("text") {
                    if let Some(t) = obj.get("text").and_then(|t| t.as_str()) {
                        total = total.saturating_add(t.chars().count());
                    }
                }
            }
        }
        return total;
    }

    struct CharCounter(usize);
    impl std::io::Write for CharCounter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            // serde_json emits valid UTF-8; count leading bytes rather than
            // allocating a serialized copy or counting UTF-8 bytes as chars.
            self.0 = self.0.saturating_add(
                bytes
                    .iter()
                    .filter(|byte| **byte & 0b1100_0000 != 0b1000_0000)
                    .count(),
            );
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut counter = CharCounter(0);
    serde_json::to_writer(&mut counter, content)
        .expect("serializing a JSON value into a character counter cannot fail");
    counter.0
}

pub(super) fn build_tool_call_name_index(messages: &[Message]) -> FxHashMap<String, String> {
    let mut out = FxHashMap::default();
    for message in messages {
        let Some(tool_calls) = &message.tool_calls else {
            continue;
        };
        for tool_call in tool_calls {
            out.insert(tool_call.id.clone(), tool_call.function.name.clone());
        }
    }
    out
}

pub(super) fn build_tool_call_arguments_index(messages: &[Message]) -> FxHashMap<String, String> {
    let mut out = FxHashMap::default();
    for message in messages {
        let Some(tool_calls) = &message.tool_calls else {
            continue;
        };
        for tool_call in tool_calls {
            out.insert(tool_call.id.clone(), tool_call.function.arguments.clone());
        }
    }
    out
}

/// Returns the tool-overflow archive path of this session read directly by
/// `read_file`.
///
/// Ordinary tool results must be persisted to disk to preserve the hard
/// target; but an archive is already a stable asset written by the runtime, and
/// copying it again would only make the model keep producing new archives when
/// reading large files back. Only direct children of
/// `tool-overflow-compressed` are reused: files like `tmp` and checkpoints
/// under the session asset root can still be written later in the same
/// session, so keeping a pointer to them would let historical results change
/// with their source. Both ends are canonicalized before the directory check
/// to keep `..` or symlinks from crossing the boundary.
fn preserved_tool_overflow_read_file_path(args: &Value, overflow_dir: &Path) -> Option<PathBuf> {
    let raw_path = value_string_from_keys(args, &["file_path", "path", "filePath"])?;
    archived_asset_path_from_raw(&raw_path, overflow_dir)
}

/// Uniformly recognizes direct file paths that "read this session's archived
/// asset", so both main paths and Path C can reuse the existing archive
/// instead of copying the content on every read-back and making the model
/// re-read endlessly along new pointers.
///
/// - `read_file`: the `file_path` / `path` / `filePath` fields;
/// - `execute_command`: archive paths embedded in the `command` string, gated
///   on the archived bytes actually equaling this result's text. A bare
///   filename match cannot distinguish `cat <archive>` from a transforming
///   pipeline (`awk`/`diff`/multi-input `cat`/pipes): reusing an input file
///   for transformed output would point the stub's "full historical result"
///   at bytes that never contained it. `read_file` needs no such gate: it
///   can only window or re-render the file itself, so its output stays
///   recoverable from the reused file (and the stub records the range).
/// Other tools return no paths because reuse semantics are not defined for them.
fn preserved_tool_overflow_path_in_arguments(
    tool_name: &str,
    arguments: &str,
    overflow_dir: &Path,
    cwd: Option<&Path>,
    result_text: &str,
    archive_index: &mut CommandArchiveIndex,
) -> Option<PathBuf> {
    let args = serde_json::from_str::<Value>(arguments).ok()?;
    match tool_name {
        "read_file" => preserved_tool_overflow_read_file_path(&args, overflow_dir),
        "execute_command" => {
            let command = crate::ai::tools::service::execute_command_arg(&args)?;
            archive_index.find_in_command(command, cwd, result_text)
        }
        _ => None,
    }
}

/// Validates that a raw path is a direct child of `tool-overflow-compressed`;
/// both ends are canonicalized.
pub(super) fn archived_asset_path_from_raw(raw_path: &str, overflow_dir: &Path) -> Option<PathBuf> {
    let preserved_dir = overflow_dir
        .join(PRESERVED_TOOL_OVERFLOW_DIR)
        .canonicalize()
        .ok()?;
    if raw_path.starts_with("session-asset:") {
        let canonical = session_asset_for_alias(raw_path, overflow_dir)?
            .canonicalize()
            .ok()?;
        return (canonical.is_file() && canonical.parent() == Some(preserved_dir.as_path()))
            .then_some(canonical);
    }
    // Must share the same relative-path resolution rules as read_file;
    // canonicalizing directly would wrongly anchor at the process cwd and
    // ignore the subagent's effective_cwd.
    let reused = FileStore::new(PathBuf::from(raw_path))
        .path()
        .canonicalize()
        .ok()
        .filter(|source| source.is_file() && source.parent() == Some(preserved_dir.as_path()));
    if reused.is_some() {
        return reused;
    }
    // Shortened stubs carry only the archive file name (no session directory
    // prefix). Resolve it directly under this session's overflow dir with the
    // same canonicalization + direct-child checks as the absolute path above.
    archived_asset_bare_name_from_raw(raw_path, &preserved_dir)
}

/// Short display form for the archive path carried by an overflow stub.
///
/// Archive files are direct children of a `<session>.assets/<dir>/` directory
/// with content-addressed unique names, so the directory prefix repeats verbatim
/// across hundreds of stubs while carrying no per-stub information. Emit a
/// typed session-asset reference so callers do not mistake it for a cwd-relative
/// path. `read_file`, compression reuse, and the recall sampler resolve it
/// against this session's assets. The accepted directories are the shared
/// `SESSION_ASSET_ALIAS_DIRS` registry; other layouts keep the full path and
/// legacy bare names remain readable.
///
/// The mapping is idempotent: an already-aliased `session-asset:<dir>/<name>`
/// value round-trips to itself, so stub normalization can rebuild old absolute
/// pointers into aliases without a session directory at hand.
pub(super) fn stub_archive_display_path(path: &Path) -> String {
    let alias_dir = path
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        .filter(|dir| SESSION_ASSET_ALIAS_DIRS.contains(dir));
    if let Some(dir) = alias_dir
        && let Some(name) = path.file_name().and_then(|name| name.to_str())
    {
        return format!("session-asset:{dir}/{name}");
    }
    path.to_string_lossy().into_owned()
}

/// Resolves a bare archive file name (emitted by shortened stubs) against an
/// already-canonicalized `tool-overflow-compressed` dir. The single-component
/// guard rules out `..`/separators, and the canonical parent check keeps
/// symlinks from crossing the boundary — same guarantees as the absolute path
/// above. Returns `None` for anything else, preserving the old behavior.
fn archived_asset_bare_name_from_raw(raw_path: &str, preserved_dir: &Path) -> Option<PathBuf> {
    if !is_bare_file_name(raw_path) {
        return None;
    }
    let canonical = preserved_dir.join(raw_path).canonicalize().ok()?;
    if !canonical.is_file() || canonical.parent() != Some(preserved_dir) {
        return None;
    }
    Some(canonical)
}

/// Cached view of `tool-overflow-compressed/` shared by every archive lookup
/// within one compression pass. Directory scanning and `file_type` probing are
/// paid once; newly written or rolled-back archives keep the view current.
struct CommandArchiveIndex {
    preserved_dir: PathBuf,
    loaded: bool,
    entries: Vec<CommandArchiveEntry>,
    seen_paths: FxHashSet<PathBuf>,
}

struct CommandArchiveEntry {
    path: PathBuf,
    file_name: Option<String>,
    regular_file: bool,
}

impl CommandArchiveIndex {
    fn new(overflow_dir: &Path) -> Self {
        Self {
            preserved_dir: overflow_dir.join(PRESERVED_TOOL_OVERFLOW_DIR),
            loaded: false,
            entries: Vec::new(),
            seen_paths: FxHashSet::default(),
        }
    }

    fn ensure_loaded(&mut self) {
        if self.loaded {
            return;
        }
        let Ok(preserved_dir) = self.preserved_dir.canonicalize() else {
            return;
        };
        self.preserved_dir = preserved_dir;
        let Ok(read_dir) = std::fs::read_dir(&self.preserved_dir) else {
            return;
        };
        self.loaded = true;
        for entry in read_dir.flatten() {
            let path = entry.path();
            let file_name = entry.file_name().to_str().map(str::to_owned);
            let regular_file = entry.file_type().is_ok_and(|kind| kind.is_file());
            self.seen_paths.insert(path.clone());
            self.entries.push(CommandArchiveEntry {
                path,
                file_name,
                regular_file,
            });
        }
    }

    /// Registers an archive written during this pass so a later read-back can
    /// reuse it without rescanning the directory.
    fn note_written(&mut self, path: &Path) {
        if !self.loaded {
            return;
        }
        let Ok(canonical) = path.canonicalize() else {
            return;
        };
        if let Some(parent) = canonical.parent() {
            self.preserved_dir = parent.to_path_buf();
        }
        if !self.seen_paths.insert(canonical.clone()) {
            return;
        }
        let file_name = canonical
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned);
        self.entries.push(CommandArchiveEntry {
            path: canonical,
            file_name,
            regular_file: true,
        });
    }

    /// Removes a speculative archive that was rejected after being written.
    fn note_removed(&mut self, path: &Path) {
        if !self.loaded {
            return;
        }
        let Some(name) = path.file_name() else {
            return;
        };
        self.entries
            .retain(|entry| entry.path.file_name() != Some(name));
        self.seen_paths
            .retain(|seen| seen.file_name() != Some(name));
    }

    /// Recognizes paths that "read this session's archived asset" inside the
    /// `command` string of execute_command. Matches absolute paths of archive
    /// direct children, paths relative to effective_cwd, or bare file names.
    ///
    /// A filename match alone only proves the command *mentioned* the archive,
    /// not that the result *is* the archive: `awk`/`diff`/multi-input `cat` and
    /// pipes transform their inputs, and pointing such a result at one input
    /// file mislabels it as the full historical output. Reuse therefore also
    /// requires the archived bytes to equal `expected_output` (edge-whitespace
    /// insensitive: command results are stored trimmed, so a pure `cat` matches
    /// while any transformed or multi-input result falls through to a fresh
    /// content-addressed archive). Keep directory order when choosing the first
    /// byte-identical match; unmentioned regular files need no canonicalization.
    fn find_in_command(
        &mut self,
        command: &str,
        cwd: Option<&Path>,
        expected_output: &str,
    ) -> Option<PathBuf> {
        #[cfg(test)]
        let _stage = super::cpu_profile_tests::StageTimer::start("archive_command_lookup");
        self.ensure_loaded();
        let expected_output = expected_output.trim();
        for entry in &self.entries {
            // A regular direct child's canonical path retains its entry name. Any
            // mentioned absolute or nonempty relative path must contain that name.
            // Symlinks may resolve to a different name, so keep the original checks
            // for them, unknown file types, and non-UTF-8 names. A cwd equal to this
            // file makes the relative path empty (which every command contains).
            if let Some(name) = entry.file_name.as_deref()
                && !command.contains(name)
                && entry.regular_file
                && cwd.is_none_or(|cwd| cwd != entry.path.as_path())
            {
                continue;
            }
            let path = &entry.path;
            if !path.is_file() {
                continue;
            }
            let Ok(canonical) = path.canonicalize() else {
                continue;
            };
            // Consistent with the read_file path (archived_asset_path_from_raw):
            // reject symlink targets pointing outside the
            // `tool-overflow-compressed` directory.
            if !canonical.is_file() || canonical.parent() != Some(self.preserved_dir.as_path()) {
                continue;
            }
            let abs = canonical.to_string_lossy();
            let mentioned = command.contains(abs.as_ref())
                || cwd
                    .and_then(|cwd| canonical.strip_prefix(cwd).ok())
                    .and_then(|rel| rel.to_str())
                    .is_some_and(|rel_str| command.contains(rel_str))
                || canonical
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| command.contains(name));
            // Mentioned but not byte-identical: a transformed or multi-input
            // result. Keep scanning (another archive may match) instead of
            // mislabeling this input as the full historical output.
            if mentioned
                && std::fs::read_to_string(&canonical)
                    .is_ok_and(|archived| archived.trim() == expected_output)
            {
                return Some(canonical);
            }
        }
        None
    }
}

#[cfg(test)]
fn archived_asset_path_in_command(
    command: &str,
    overflow_dir: &Path,
    cwd: Option<&Path>,
    expected_output: &str,
) -> Option<PathBuf> {
    let mut index = CommandArchiveIndex::new(overflow_dir);
    index.find_in_command(command, cwd, expected_output)
}

/// Whether the tool's registered history policy forbids lossy compression.
/// Unregistered tools use the default `Allow` policy.
///
/// Lossless archiving and byte-identical deduplication remain possible, keeping
/// expensive read/retrieval output recoverable without repeating the tool.
/// Pruning uses the independent prune policy in `llm_prune.rs`.
pub(super) fn is_non_compressible_tool(tool_name: &str) -> bool {
    !crate::ai::tools::registry::common::tool_history_policy(tool_name).allows_lossy_compress()
}

/// Plans a deterministic asset and a stable stub carrying `file_path` for
/// high-precision tool results not yet spilled.
///
/// This function only produces [`PlannedArchiveWrite`] and never touches the
/// filesystem. The caller commits the whole fold plan together after deciding
/// to adopt it, so a rejected speculative fold leaves no disk side effects.
/// Existing stubs are reused directly and produce no new writes.
pub(super) fn plan_noncompressible_tool_result_for_fold(
    overflow_dir: Option<&Path>,
    tool_call_id: &str,
    tool_name: &str,
    content: &str,
    recall_lines: &[String],
) -> Option<(String, Option<PlannedArchiveWrite>)> {
    if is_preserved_tool_overflow_stub(content) {
        return Some((content.to_string(), None));
    }
    if !tool_result_can_fold(tool_name, content) {
        return None;
    }
    let overflow_dir = overflow_dir?;
    let path = overflow_dir
        .join(PRESERVED_TOOL_OVERFLOW_DIR)
        .join(tool_result_archive_filename(
            "folded",
            tool_call_id,
            tool_name,
            content,
        ));
    let stub = build_preserved_tool_overflow_stub(&path, tool_name, content, recall_lines);
    Some((
        stub,
        Some(PlannedArchiveWrite::new(path, content.to_string())),
    ))
}

/// A stable archive name keeps the same recall pointer across request rebuilds.
pub(super) fn write_preserved_tool_overflow_file_stable(
    overflow_dir: &Path,
    tool_call_id: &str,
    tool_name: &str,
    content: &str,
) -> Option<PathBuf> {
    let dir = overflow_dir.join(PRESERVED_TOOL_OVERFLOW_DIR);
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join(tool_result_archive_filename(
        "pruned",
        tool_call_id,
        tool_name,
        content,
    ));
    // The writer verifies existing bytes before this path can back a recall stub.
    if PlannedArchiveWrite::new(path.clone(), content.to_string()).commit() {
        Some(path)
    } else {
        None
    }
}

fn tool_result_archive_filename(prefix: &str, id: &str, tool: &str, content: &str) -> String {
    let tool = sanitize_overflow_name_component(tool);
    let digest = content_sha256_hex(format!("{id}\0{content}").as_bytes());
    if prefix == "pruned" {
        let id = sanitize_overflow_name_component(id);
        format!("{prefix}-{tool}-{id}-{}.txt", &digest[..12])
    } else {
        format!("{prefix}-{tool}-{}.txt", &digest[..24])
    }
}

/// Raw result files have no embedded tool-call ID. Require the writer's
/// call-bound name in addition to the caller's exact canonical payload check.
pub(in crate::ai) fn matches_raw_tool_result_archive(
    relative: &Path,
    id: &str,
    tool: &str,
    content: &str,
) -> bool {
    let Some(name) = relative.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let Some((prefix, _)) = name.split_once('-') else {
        return false;
    };
    relative.parent() == Some(Path::new(PRESERVED_TOOL_OVERFLOW_DIR))
        && matches!(prefix, "pruned" | "spilled" | "folded")
        && name == tool_result_archive_filename(prefix, id, tool, content)
}

/// Normalizes a tool name / id into a safe file-name fragment containing only
/// alphanumerics and `-`/`_`.
fn sanitize_overflow_name_component(raw: &str) -> String {
    raw.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect::<String>()
}

/// The immediate (non-speculative) spill path. The file name is derived
/// deterministically from `(tool_call_id, content)`, so rebuilding a projection
/// reuses the same archive and stable stub for the same canonical result.
/// Existing archives are reused only if their bytes match exactly.
/// This matches the `folded-` and `pruned-` naming schemes. Folding must instead
/// plan writes through `PlannedArchiveWrite`, committing them together only
/// once a candidate is adopted.
fn write_preserved_tool_overflow_file(
    overflow_dir: &Path,
    tool_call_id: Option<&str>,
    tool_name: &str,
    content: &str,
) -> Option<PathBuf> {
    let dir = overflow_dir.join(PRESERVED_TOOL_OVERFLOW_DIR);
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join(tool_result_archive_filename(
        "spilled",
        tool_call_id.unwrap_or(""),
        tool_name,
        content,
    ));
    if PlannedArchiveWrite::new(path.clone(), content.to_string()).commit() {
        Some(path)
    } else {
        None
    }
}

pub(super) fn build_preserved_tool_overflow_stub(
    path: &Path,
    tool_name: &str,
    full_content: &str,
    recall_lines: &[String],
) -> String {
    build_preserved_tool_overflow_stub_with_archive(
        Some(path),
        tool_name,
        full_content,
        recall_lines,
    )
}

fn preserved_tool_overflow_stub_header(
    archive_display: Option<&str>,
    tool_name: &str,
    archive_notice: bool,
) -> String {
    let notice = if archive_display.is_some() && archive_notice {
        " (context-budget fold). Full historical result saved to session asset:"
    } else {
        "."
    };
    let recovery = archive_display
        .map(|path| format!("- file_path: {path}"))
        .unwrap_or_else(|| {
            format!(
                "{PRESERVED_TOOL_OVERFLOW_HISTORY_RECOVERY_LINE}\n{PRESERVED_TOOL_OVERFLOW_NO_ARCHIVE_WARNING}"
            )
        });
    format!(
        "{PRESERVED_TOOL_OVERFLOW_STUB_PREFIX}\nOutput preserved for tool `{tool_name}`{notice}\n{recovery}"
    )
}

pub(super) fn build_preserved_tool_overflow_stub_with_archive(
    path: Option<&Path>,
    tool_name: &str,
    full_content: &str,
    recall_lines: &[String],
) -> String {
    let archive_display = path.map(stub_archive_display_path);
    // An archive-backed stub keeps a preview so the model can judge whether
    // it needs the full content before reading again. Without an archive,
    // task review anchors and canonical history provide recovery instead.
    let mut out = preserved_tool_overflow_stub_header(archive_display.as_deref(), tool_name, true);
    // Keep the legacy three-line header stable for pointer recognition.
    out.push_str(if path.is_some() {
        "\n[COMPRESSED: excerpt]\n- coverage: partial preview; file_path contains the archived historical result"
    } else {
        "\n[COMPRESSED: pointer]\n- coverage: historical output omitted; recover from canonical history"
    });
    if let Some(fingerprint) = stub_fingerprint_line(full_content) {
        out.push('\n');
        out.push_str(&fingerprint);
    }
    for line in recall_lines {
        out.push('\n');
        out.push_str(line);
    }
    for line in task_evidence_recall_lines(tool_name, full_content) {
        if !recall_lines.contains(&line) {
            out.push('\n');
            out.push_str(&line);
        }
    }
    if path.is_some() {
        out.push('\n');
        out.push_str(preserved_tool_overflow_hint(tool_name, recall_lines, true));
        out.push('\n');
        out.push_str(&build_overflow_content_preview(full_content));
    } else {
        // Archive previews refer to a file, so keep only review anchors when
        // the optional write fails. Canonical history remains the recovery source.
        out.push_str("\nOutput folded out of inline context for budget reasons; no archive file was written. Recover full historical output from canonical history or the retained task recovery instructions where available.");
    }
    out
}

pub(super) fn build_session_snapshot_pointer(
    path: &Path,
    snapshot: &SessionSnapshot<'_>,
) -> String {
    let header = preserved_tool_overflow_stub_header(
        Some(&stub_archive_display_path(path)),
        snapshot.tool(),
        false,
    );
    format!(
        "{header}\n[COMPRESSED: pointer]\n- archive_scope: quoted_session_tool_snapshot\n{}",
        snapshot.source_line()
    )
}

fn session_snapshot_pointer_source(text: &str) -> Option<&str> {
    if !has_preserved_tool_overflow_stub_header(text) {
        return None;
    }
    let mut rest = text.lines().skip(3);
    if rest.next()? != "[COMPRESSED: pointer]"
        || rest.next()? != "- archive_scope: quoted_session_tool_snapshot"
    {
        return None;
    }
    let source = rest.next()?.strip_prefix(SOURCE_PREFIX)?;
    rest.next().is_none().then_some(source)
}

pub(super) fn session_snapshot_source_line(
    call: &SessionSnapshotCall,
    text: &str,
) -> Option<String> {
    if let Some(snapshot) = call.snapshot(text) {
        return Some(snapshot.source_line());
    }
    let source = session_snapshot_pointer_source(text)?;
    let origin = serde_json::from_str(source).ok()?;
    call.matches_origin(&origin)
        .then(|| format!("{SOURCE_PREFIX}{source}"))
}

fn preserved_tool_overflow_hint(
    tool_name: &str,
    recall_lines: &[String],
    preview_inline: bool,
) -> &'static str {
    let has_original_file_path = recall_lines
        .iter()
        .any(|line| line.starts_with("- original_file_path: "));
    let has_original_command = recall_lines
        .iter()
        .any(|line| line.starts_with("- original_command: "));
    match tool_name {
        "read_file" if has_original_file_path && preview_inline => {
            "Archived snapshot of an earlier read; folded out of inline context for budget reasons, not a source-file limit. Use preview/`original_range` for navigation only. For exact historical output, including following, citing, or transforming what was read, read `file_path` or use `search_overflow`; do not substitute a new read of the original file. Only for current content that changed since this snapshot, read a smaller range of `original_file_path` and split large patches instead of re-reading the archive. Re-reading already-returned lines is billed as a redundant read and can force wrap-up. The preview is an anchor, not the content."
        }
        "read_file" if has_original_file_path => {
            "Archived snapshot of an earlier read; folded out of inline context for budget reasons, not a source-file limit. Use `original_range` for navigation only. For exact historical output, including following, citing, or transforming what was read, read `file_path` or use `search_overflow`; do not substitute a new read of the original file. Only for current content that changed since this snapshot, read a smaller range of `original_file_path` and split large patches instead of re-reading the archive. Re-reading already-returned lines is billed as a redundant read and can force wrap-up."
        }
        "read_file" if preview_inline => {
            "Archived snapshot of an earlier read; folded out of inline context for budget reasons, not a source-file limit. Use preview for navigation only. For exact historical output, including following, citing, or transforming what was read, read `file_path`; do not substitute a new read of the original file. Only for current content, locate the original source and read a small relevant range. The preview is an anchor, not the content."
        }
        "read_file" => {
            "Archived snapshot of an earlier read; folded out of inline context for budget reasons, not a source-file limit. For exact historical output, including following, citing, or transforming what was read, read `file_path`; do not substitute a new read of the original file. Only for current content, locate the original source and read a small relevant range."
        }
        "execute_command" if has_original_command => {
            "Read `file_path` for exact historical output. `original_command` / `original_cwd` identify the past invocation, not an instruction to execute it again. A new command observes new state; it cannot recover the old result."
        }
        _ => {
            "Archived output folded out of inline context for budget reasons; `file_path` holds full text. Read it only if the preview is insufficient. The preview is an anchor, not the content: if the task requires the full content, recover it before proceeding."
        }
    }
}

/// Max characters kept in the fingerprint gist; long build-log headers carry mostly
/// boilerplate past this point.
const FINGERPRINT_GIST_MAX_CHARS: usize = 72;

/// A gist qualifies only above this many distinct characters: degenerate bodies
/// (one repeated char filling an oversized command echo) carry no recall signal,
/// and padding them into every aged stub wastes bytes under tight stub budgets.
const FINGERPRINT_GIST_MIN_DISTINCT_CHARS: usize = 4;

/// How many discriminative keywords the fingerprint carries into aged stub stages.
pub(super) const FINGERPRINT_KEY_COUNT: usize = 5;

/// Build the single-line `- fingerprint:` payload from archived content.
///
/// Purely deterministic in the content (no timestamps, no RNG): reprojections
/// rebuild stubs every turn, and byte-identical stubs keep prompt caches warm.
/// Layout: `sha=<12 hex> gist="<one informative line>" keys=<k1,k2,...>`; empty
/// segments are omitted rather than rendered blank.
pub(super) fn stub_fingerprint_line(full_content: &str) -> Option<String> {
    if full_content.trim().is_empty() {
        return None;
    }
    let digest = content_sha256_hex(full_content.as_bytes());
    let mut parts = vec![format!("sha={}", &digest[..12])];
    if let Some(gist) = extract_fingerprint_gist(full_content) {
        parts.push(format!("gist=\"{gist}\""));
    }
    let keys = extract_fingerprint_keywords(full_content);
    if !keys.is_empty() {
        parts.push(format!("keys={}", keys.join(",")));
    }
    Some(format!("- fingerprint: {}", parts.join(" ")))
}

/// Pick the first head-region line with enough distinct characters as the gist,
/// whitespace-collapsed and clamped on char boundaries. Returns `None` when no
/// scanned line passes the diversity threshold.
fn extract_fingerprint_gist(content: &str) -> Option<String> {
    content
        .lines()
        .take(30)
        .find_map(|line| {
            let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
            let distinct = collapsed.chars().collect::<FxHashSet<char>>().len();
            (distinct >= FINGERPRINT_GIST_MIN_DISTINCT_CHARS).then_some(collapsed)
        })
        .map(|gist| {
            let head: String = gist.chars().take(FINGERPRINT_GIST_MAX_CHARS).collect();
            if head.len() < gist.len() {
                format!("{head}\u{2026}")
            } else {
                head
            }
        })
}

/// Hand-tuned heuristic salience for fingerprint keywords, matching what models
/// tend to recall from tool outputs: error codes, type/path identifiers, flags.
fn fingerprint_token_score(token: &str) -> i32 {
    let base = token.len().min(24) as i32;
    let digit_bonus = i32::from(token.chars().any(|c| c.is_ascii_digit())) * 4;
    let has_camel_boundary = token
        .as_bytes()
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    let structure_bonus = i32::from(token.contains('_') || has_camel_boundary) * 3;
    // Full paths rarely survive model recollection; their trailing segment usually
    // does, so whole path-shaped tokens compete with a handicap.
    let slash_handicap = i32::from(token.contains('/')) * (-base / 2 - 2);
    base + digit_bonus + structure_bonus + slash_handicap
}

/// Extract up to `FINGERPRINT_KEY_COUNT` discriminative keywords from content.
///
/// Casing is preserved verbatim: the keyword keeps the casing it had in the
/// content. `search_overflow` matches case-insensitively by default, so a casing
/// difference no longer blocks retrieval.
pub(super) fn extract_fingerprint_keywords(content: &str) -> Vec<String> {
    const MIN_TOKEN_LEN: usize = 5;
    const MAX_TOKEN_LEN: usize = 32;
    // Generic prose/log vocabulary that crowds out identifiers when left unfiltered.
    const STOP_WORDS: [&str; 14] = [
        "error", "result", "output", "content", "value", "string", "unknown", "there", "which",
        "would", "about", "failed", "success", "warning",
    ];
    let mut candidates: Vec<(String, i32)> = Vec::new();
    // Case-insensitive dedup via a membership set (not a linear scan of
    // `candidates`): this runs on the full raw overflow body during reprojection,
    // so scanning all prior candidates per token would be a hot-path cost.
    // First occurrences enter `candidates` in appearance order; the stable
    // score sort preserves that order for ties, making output deterministic.
    let mut seen: FxHashSet<String> = FxHashSet::default();
    for raw in
        content.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '/' | '.' | '-')))
    {
        let len_ok = (MIN_TOKEN_LEN..=MAX_TOKEN_LEN).contains(&raw.len());
        let wordy = raw.chars().any(|c| c.is_ascii_alphabetic());
        let diversified = !raw.chars().all(|c| c == raw.chars().next().unwrap_or('-'));
        let lowered = raw.to_ascii_lowercase();
        if !len_ok || !wordy || !diversified || STOP_WORDS.contains(&lowered.as_str()) {
            continue;
        }
        // Keep the first-seen casing; a second occurrence in any casing is skipped.
        if !seen.insert(lowered) {
            continue;
        }
        candidates.push((raw.to_string(), fingerprint_token_score(raw)));
    }
    candidates.sort_by(|a, b| b.1.cmp(&a.1));
    candidates.truncate(FINGERPRINT_KEY_COUNT);
    candidates.into_iter().map(|(token, _)| token).collect()
}

pub(super) fn build_tool_overflow_recall_lines(tool_name: &str, arguments: &str) -> Vec<String> {
    let Ok(args) = serde_json::from_str::<Value>(arguments) else {
        return Vec::new();
    };

    match tool_name {
        "read_file" => {
            let mut lines = Vec::with_capacity(2);
            if let Some(path) = value_string_from_keys(&args, &["file_path", "path", "filePath"]) {
                lines.push(format!(
                    "- original_file_path: {}",
                    truncate_to_chars(&normalize_whitespace(&path), 240)
                ));
            }

            if let Some((label, range)) = read_file_range_summary(&args) {
                lines.push(format!("- original_range: {label}={range}"));
            }
            lines
        }
        "tree" => value_string_from_keys(&args, &["path"])
            .map(|path| {
                vec![format!(
                    "- original_path: {}",
                    truncate_to_chars(&normalize_whitespace(&path), 240)
                )]
            })
            .unwrap_or_default(),
        "task_evidence_read" => args
            .get("task_id")
            .and_then(Value::as_str)
            .map(|task_id| {
                let source = args
                    .get("source")
                    .and_then(Value::as_str)
                    .unwrap_or("progress");
                vec![format!(
                    "- task_evidence: task_id={task_id}; {}",
                    task_evidence_recovery_hint(task_id, source)
                )]
            })
            .unwrap_or_default(),
        "execute_command" | "run_command" | "shell" | "bash" => {
            let mut lines = Vec::with_capacity(2);
            let command = if tool_name == "execute_command" {
                crate::ai::tools::service::execute_command_arg(&args).map(str::to_owned)
            } else {
                value_string_from_keys(&args, &["command"])
            };
            if let Some(command) = command {
                lines.push(format!(
                    "- original_command: {}",
                    truncate_to_chars(&normalize_whitespace(&command), 720)
                ));
            }
            if let Some(cwd) = value_string_from_keys(&args, &["cwd"]) {
                let cwd = normalize_whitespace(&cwd);
                if !cwd.is_empty() {
                    lines.push(format!("- original_cwd: {}", truncate_to_chars(&cwd, 240)));
                }
            }
            lines
        }
        _ => Vec::new(),
    }
}

fn value_string_from_keys(args: &Value, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| args.get(*key).and_then(Value::as_str))
        .map(|value| value.to_string())
}

fn read_file_range_summary(args: &Value) -> Option<(&'static str, String)> {
    let start_line = args.get("startLine").and_then(Value::as_u64);
    let end_line = args.get("endLine").and_then(Value::as_u64);
    if let (Some(start_line), Some(end_line)) = (start_line, end_line) {
        return Some(("lines", format!("{start_line}..{end_line}")));
    }

    let offset = args.get("offset").and_then(Value::as_u64);
    let limit = args.get("limit").and_then(Value::as_u64);
    match (offset, limit) {
        (Some(offset), Some(limit)) if limit > 0 => Some((
            "lines",
            format!(
                "{offset}..{}",
                offset.saturating_add(limit.saturating_sub(1))
            ),
        )),
        (Some(offset), _) => Some(("offset", offset.to_string())),
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn read_file_range_saturates_in_overflow_recall() {
    let recall = build_tool_overflow_recall_lines(
        "read_file",
        r#"{"file_path":"src/lib.rs","offset":5,"limit":18446744073709551615}"#,
    );
    assert_eq!(
        recall,
        [
            "- original_file_path: src/lib.rs",
            "- original_range: lines=5..18446744073709551615"
        ]
    );
}

/// Maximum character count accepted as a preserved stub. Anything larger is
/// treated as raw tool output and stays subject to
/// `cap_oversized_tool_results_for_context`; without this bound a forged
/// marker/`file_path` pair could exempt an arbitrarily large result.
const PRESERVED_TOOL_OVERFLOW_STUB_MAX_CHARS: usize = 24_000;

/// Whether `text` starts with the complete structural header emitted by
/// `preserved_tool_overflow_stub_header`: the protocol marker, the tool line
/// with one of the two known notices, and a recovery locator on the third line.
fn has_preserved_tool_overflow_stub_header(text: &str) -> bool {
    const ARCHIVE_NOTICE: &str =
        " (context-budget fold). Full historical result saved to session asset:";
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some(PRESERVED_TOOL_OVERFLOW_STUB_PREFIX) {
        return false;
    }
    let Some(tool_line) = lines.next().map(str::trim_end) else {
        return false;
    };
    let Some(rest) = tool_line.strip_prefix("Output preserved for tool `") else {
        return false;
    };
    let Some((tool_name, suffix)) = rest.split_once('`') else {
        return false;
    };
    if tool_name.is_empty() {
        return false;
    }
    let archive_notice = suffix == ARCHIVE_NOTICE;
    if suffix != "." && !archive_notice {
        return false;
    }
    let Some(locator) = lines.next().map(str::trim_start) else {
        return false;
    };
    let has_file_path = locator
        .strip_prefix("- file_path: ")
        .is_some_and(|path| !path.trim().is_empty());
    let has_history_recovery = locator == PRESERVED_TOOL_OVERFLOW_HISTORY_RECOVERY_LINE;
    // The archive notice is emitted together with an asset pointer; the plain
    // form carries either a pointer (minimized stubs) or history recovery.
    if archive_notice {
        has_file_path
    } else {
        has_file_path || has_history_recovery
    }
}

pub(super) fn is_preserved_tool_overflow_stub(text: &str) -> bool {
    let mut text = text.trim_start();
    // Recognize only the complete recovery annotation used around a stub, not
    // a quoted stub appearing after new findings or followed by more output.
    if let Some(annotated) = text.strip_prefix("Recovered tool output:\n```text\n") {
        let Some((body, suffix)) = annotated.split_once("\n```") else {
            return false;
        };
        if !suffix.trim().is_empty() {
            return false;
        }
        text = body.trim_start();
    }
    // Bound the body before validating the header so a forged header cannot
    // exempt an oversized result from the physical cap.
    if text.chars().count() > PRESERVED_TOOL_OVERFLOW_STUB_MAX_CHARS {
        return false;
    }
    if has_preserved_tool_overflow_stub_header(text) {
        return true;
    }
    // Legacy formats (older sessions):
    // - "Output preserved for non-compressible tool `..."  (pre-refactor)
    // - "Output preserved for tool `..."                   (new format)
    if (text.starts_with(LEGACY_PRESERVED_TOOL_OVERFLOW_STUB_PREFIX)
        || text.starts_with("Output preserved for tool `"))
        && text.contains("\n- file_path: ")
    {
        return true;
    }
    false
}

/// Remove an aged overflow stub's preview while retaining its recovery locator,
/// original invocation lines, task reviews, fingerprint, and read-back notice.
/// This reduces repeated preview overhead without losing the full-result pointer.
///
/// Returns `None` for unrecognized stubs, missing tool names, or stubs without a
/// `Preview (` section, so already-collapsed anchors remain unchanged.
pub(super) fn collapse_overflow_stub_to_anchor(text: &str) -> Option<String> {
    if !is_preserved_tool_overflow_stub(text) {
        return None;
    }
    // Already in anchor shape (no preview section): idempotent; returning None
    // means no rewrite is needed.
    if !text
        .lines()
        .any(|line| line.starts_with("Preview (") && line.ends_with("):"))
    {
        return None;
    }
    // Parse tool_name in both the old and new formats.
    let tool_name = text
        .split_once("non-compressible tool `")
        .and_then(|(_, rest)| rest.split_once('`'))
        .map(|(name, _)| name.to_string())
        .or_else(|| {
            text.split_once("Output preserved for tool `")
                .and_then(|(_, rest)| rest.split_once('`'))
                .map(|(name, _)| name.to_string())
        })?;
    let file_path = text
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("- file_path: "))
        .map(str::trim)
        .filter(|p| !p.is_empty());
    let recall_lines = text
        .lines()
        .map(str::trim_start)
        .filter(|line| line.starts_with("- original_") || is_task_evidence_review_line(line))
        .map(str::to_string)
        .collect::<Vec<_>>();
    let mut out = preserved_tool_overflow_stub_header(file_path, &tool_name, true);
    out.push_str("\n[COMPRESSED: pointer]\n- coverage: historical body omitted; recover the archived result if needed");
    for line in &recall_lines {
        out.push('\n');
        out.push_str(line);
    }
    if let Some(fp) = text
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("- fingerprint: "))
    {
        out.push('\n');
        out.push_str("- fingerprint: ");
        out.push_str(fp.trim());
        out.push('\n');
    }
    if file_path.is_some() {
        out.push('\n');
        out.push_str(preserved_tool_overflow_hint(
            &tool_name,
            &recall_lines,
            false,
        ));
    }
    Some(out)
}

#[test]
fn session_snapshot_trust_pointer_path_cannot_masquerade_as_preview() {
    let pointer = format!(
        "{}\n[COMPRESSED: pointer]\n- archive_scope: quoted_session_tool_snapshot\n\
         - session_snapshot_source: {{\"source_session_id\":\"session-B\",\"source_tool\":\"session_search\"}}",
        preserved_tool_overflow_stub_header(
            Some("/fixtures/Preview (asset name)/overflow.txt"),
            "session_search",
            false,
        )
    );
    assert!(is_preserved_tool_overflow_stub(&pointer));
    assert!(
        collapse_overflow_stub_to_anchor(&pointer).is_none(),
        "{pointer}"
    );
}

/// Minimize a preserved stub without losing its recovery locator. Keep the
/// protocol marker, tool name, `file_path` or canonical-history recovery line,
/// task reviews, and fingerprint; generic head+tail truncation must never cut
/// the only recovery pointer.
pub(super) fn minimize_overflow_stub_to_pointer(text: &str) -> Option<String> {
    if !is_preserved_tool_overflow_stub(text) || session_snapshot_pointer_source(text).is_some() {
        return None;
    }
    let tool_name = text
        .split_once("non-compressible tool `")
        .and_then(|(_, rest)| rest.split_once('`'))
        .map(|(name, _)| name)
        .or_else(|| {
            text.split_once("Output preserved for tool `")
                .and_then(|(_, rest)| rest.split_once('`'))
                .map(|(name, _)| name)
        })?;
    let file_path = text
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("- file_path: "))
        .map(str::trim)
        .filter(|path| !path.is_empty());
    let mut out = preserved_tool_overflow_stub_header(file_path, tool_name, false);
    out.push_str("\n[COMPRESSED: pointer]");
    for line in text
        .lines()
        .map(str::trim_start)
        .filter(|line| is_task_evidence_review_line(line))
    {
        out.push('\n');
        out.push_str(line);
    }
    // Carry the content fingerprint into the final pointer form so even the most
    // compressed stub keeps retrieval signal; legacy stubs simply omit it.
    if let Some(fp) = text
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("- fingerprint: "))
    {
        out.push_str("\n- fingerprint: ");
        out.push_str(fp.trim());
    }
    Some(out)
}

pub(super) fn is_task_evidence_review_line(line: &str) -> bool {
    [
        "- task_evidence: ",
        "- task_status: ",
        "- task_conclusion: ",
        // The truncation marker belongs to the review block so collapse and
        // pointer minimization keep reporting that tasks were omitted.
        "- review lines truncated: ",
    ]
    .into_iter()
    .any(|prefix| line.starts_with(prefix))
}

pub(super) fn minimize_overflow_stubs_for_hard_budget(messages: &mut [Message]) {
    for message in messages {
        if message.role != "tool" {
            continue;
        }
        let Value::String(text) = &message.content else {
            continue;
        };
        let Some(minimal) = minimize_overflow_stub_to_pointer(text) else {
            continue;
        };
        message.content = Value::String(minimal);
    }
}

pub(super) fn is_preserved_tool_overflow_content(content: &Value) -> bool {
    match content {
        Value::String(text) => is_preserved_tool_overflow_stub(text),
        Value::Array(_) => is_preserved_tool_overflow_stub(&value_to_string(content)),
        _ => false,
    }
}

/// Age-folds the preview body of overflow stubs "outside the protected tail
/// window" into compact recall anchors. Applies only to already-spilled tool
/// stubs (`is_preserved_tool_overflow_stub`) and never touches original tool
/// results; stubs inside the tail window keep their full head+tail preview
/// (the current work focus still needs its recall context).
///
/// Complements budget-driven group folding: even when a stub's group escapes
/// `fold_early_tool_groups` because of near-end protection, its preview body
/// still age-collapses as the conversation advances, preventing hundreds of
/// early read_file previews from accumulating monotonically in the history.
pub(super) fn age_out_overflow_stub_previews(
    messages: &mut [Message],
    keep_recent_user_turns: usize,
) {
    let protected_tail_start = retained_turn_start(messages, keep_recent_user_turns);
    for message in messages.iter_mut().take(protected_tail_start) {
        if message.role != "tool" {
            continue;
        }
        let Value::String(text) = &message.content else {
            continue;
        };
        if let Some(anchor) = collapse_overflow_stub_to_anchor(text) {
            message.content = Value::String(anchor);
        }
    }
}

/// Generate a bounded preview for spilled content. Short content keeps every
/// line with a per-line length limit; longer content adds head/tail lines,
/// structural key lines, and middle probes with an omitted-line count.
pub(super) fn build_overflow_content_preview(content: &str) -> String {
    // Kept small on purpose: the stub is only a recall anchor (line numbers
    // come from key_lines below); the full text stays in the archive.
    const HEAD_LINES: usize = 4;
    const TAIL_LINES: usize = 2;
    const MAX_LINE_CHARS: usize = 200;
    const MAX_KEY_LINES: usize = 20;
    // Line-numbered probes spread over the omitted middle. They assume no
    // format at all, so documents, logs and data dumps stay locatable even
    // when the structural key_lines index finds nothing.
    const MID_PROBES: usize = 8;

    let truncate_line = |line: &str| -> String {
        if line.chars().count() > MAX_LINE_CHARS {
            let kept: String = line.chars().take(MAX_LINE_CHARS).collect();
            format!("{kept} …")
        } else {
            line.to_string()
        }
    };

    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    let tags = diff_line_tags(content);
    // Real line numbers exist only when the archived text carries `read_file`'s
    // `{:>6}\t` prefix. Otherwise the anchors are 0-based indexes into this output,
    // and are labeled as such rather than as addresses they cannot resolve.
    let has_line_numbers = content
        .lines()
        .any(|line| split_line_number_prefix(line.trim()).is_some());
    let mut out = String::from("Preview (for recall; not exhaustive):\n");
    // Large source/text results: attach a structural index with line-numbered
    // heads (key lines like fn/struct/impl/use/errors), aligned with the
    // capture-time overflow stub's key_lines. After the compression spill the
    // model can still locate the target region by line number and re-read only
    // the needed range, instead of blindly re-reading the middle of a
    // multi-thousand-line file.
    let key_lines = extract_key_lines(content, MAX_KEY_LINES);
    if !key_lines.is_empty() {
        out.push_str(&format!("- key_lines ({}):\n", key_lines.len()));
        for line in &key_lines {
            out.push_str("  ");
            out.push_str(line);
            out.push('\n');
        }
    }
    if total <= HEAD_LINES + TAIL_LINES {
        for line in &lines {
            out.push_str(&truncate_line(line));
            out.push('\n');
        }
    } else {
        for line in &lines[..HEAD_LINES] {
            out.push_str(&truncate_line(line));
            out.push('\n');
        }
        out.push_str(&format!(
            "... [{} line(s) omitted; read the file above for full content] ...\n",
            total - HEAD_LINES - TAIL_LINES
        ));
        // Probe the omitted middle instead of leaving it invisible: the first
        // and last omitted lines are included, with probes spaced evenly
        // between them.
        let middle_start = HEAD_LINES;
        let middle_end = total - TAIL_LINES;
        let middle_len = middle_end - middle_start;
        let probes = MID_PROBES.min(middle_len);
        out.push_str(&if has_line_numbers {
            format!("- middle_samples ({probes} line-numbered probes across the omitted middle):\n")
        } else {
            format!(
                "- middle_samples ({probes} probes across the omitted middle; labels are 0-based indexes into the archived output):\n"
            )
        });
        for k in 0..probes {
            let idx = if probes == 1 {
                middle_start
            } else {
                middle_start + k * (middle_len - 1) / (probes - 1)
            };
            let anchor = preview_anchor(idx, lines[idx], tags.get(idx).copied().flatten());
            // Key lines and probes share anchor prefixes; a probe that would
            // duplicate one adds nothing.
            let anchor_prefix = format!("  {}", anchor.prefix);
            if out.contains(&anchor_prefix) {
                continue;
            }
            out.push_str(&anchor_prefix);
            out.push_str(&truncate_line(&anchor.body));
            out.push('\n');
        }
        for line in &lines[total - TAIL_LINES..] {
            out.push_str(&truncate_line(line));
            out.push('\n');
        }
    }
    out.trim_end().to_string()
}

const PRESERVED_MESSAGE_POINTER_PREFIX: &str = "[preserved-message-pointer-v2]";
const PRESERVED_MESSAGES_POINTER_PREFIX: &str = "[preserved-messages-pointer-v2]";
const PRESERVED_IMAGE_PAYLOAD_REFERENCE_KIND: &str = "archived_image_payload";
const PRESERVED_IMAGE_PAYLOAD_POINTER_PREFIX: &str = "[preserved-image-payload-pointer-v1]";
const PRESERVED_CONTENT_KIND_PREFIX: &str = "content_kind: ";
const ARCHIVED_MESSAGE_COUNT_PREFIX: &str = "archived_message_count: ";
const PRESERVED_POINTER_SCOPE: &str =
    "provenance: runtime_archive_pointer\ncoverage: locator_only_original_content_not_inline\n";
const LEGACY_MERGED_PRESERVED_USER_STUB_PREFIX: &str = "较早的用户内容已归档（共 ";
const LEGACY_PRESERVED_USER_TEXT_PREFIX: &str = "较早的用户文本内容已归档";
const LEGACY_PRESERVED_USER_IMAGE_PREFIX: &str = "较早的用户图片内容已归档";

fn parse_merged_preserved_message_stub(text: &str) -> Option<(usize, Vec<String>)> {
    let count = if text.starts_with(PRESERVED_MESSAGES_POINTER_PREFIX) {
        text.lines()
            .find_map(|line| line.strip_prefix(ARCHIVED_MESSAGE_COUNT_PREFIX))?
            .trim()
            .parse::<usize>()
            .ok()?
    } else {
        text.strip_prefix(LEGACY_MERGED_PRESERVED_USER_STUB_PREFIX)?
            .split_once(" 条")?
            .0
            .parse::<usize>()
            .ok()?
    };
    if count == 0 {
        return None;
    }

    let mut dirs = Vec::new();
    for line in text.lines() {
        // Compatibility with the first-version merged stub's "归档文件"
        // (archive file) field; that field actually stores a directory.
        let Some(dir) = archive_directory_path_from_line(line)
            .or_else(|| archive_file_path_from_line(line))
            .map(str::trim)
            .filter(|dir| !dir.is_empty())
        else {
            continue;
        };
        if !dirs.iter().any(|existing| existing == dir) {
            dirs.push(dir.to_string());
        }
    }
    (!dirs.is_empty()).then_some((count, dirs))
}

fn build_merged_preserved_message_stub(count: usize, dirs: &[String]) -> String {
    let mut merged =
        format!("{PRESERVED_MESSAGES_POINTER_PREFIX}\n{ARCHIVED_MESSAGE_COUNT_PREFIX}{count}\n");
    for dir in dirs {
        merged.push_str(ARCHIVE_DIRECTORY_PATH_PREFIX);
        merged.push_str(dir);
        merged.push('\n');
    }
    merged.push_str(PRESERVED_POINTER_SCOPE);
    merged.push_str(
        "ARCHIVE POINTER ONLY: the original content is not present here. This metadata is not user-authored text, a new request, or a correction. Earlier content was archived verbatim. Recover it only when needed: use tree on each archive directory, then read_file on an individual JSON file; never call read_file on a directory. If recovery fails, the original content remains unknown; do not substitute an older request or rerun historical actions.",
    );
    merged
}

/// Merges user/image spill stubs outside the protected tail window into a
/// single pointer carrying the archive directory.
///
/// user/image stubs are role=user placeholder messages: `first_trim_candidate`
/// / truncate / emergency cap / tool-only age folding never touch them again,
/// so long sessions (especially once images are billed at nominal cost) let
/// the stubs accumulate monotonically with no convergence path. Folding old
/// stubs into a single merged pointer shrinks placeholder overhead from O(N)
/// to O(1); the originals stay zero-compressed on disk, and the directory +
/// kind-prefixed content-hash naming allows read-back via tree + read_file.
/// Only stubs outside the protected tail window are merged; the most recent
/// turns keep per-stub pointers for precise recall.
pub(super) fn merge_old_user_overflow_stubs(
    messages: &mut Vec<Message>,
    keep_recent_user_turns: usize,
    overflow_dir: Option<&Path>,
) {
    const MERGE_MIN_STUB_COUNT: usize = 4;

    // Later mid-turn summaries still split at the most recent 2/3 real user
    // boundaries. Even if the current budget has already dropped
    // keep_recent_user_turns to 1, these structural boundaries must not be
    // folded into an internal_note as well, otherwise retained_turn_start would
    // misjudge "not enough history" and the whole old segment could not enter
    // the summary.
    let structural_tail_turns =
        keep_recent_user_turns.max(KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MAX);
    let protected_tail_start = retained_turn_start(messages, structural_tail_turns);
    let mut stub_indices = Vec::new();
    let mut merged_stub_count = 0usize;
    let mut single_stub_count = 0usize;
    let mut archived_message_count = 0usize;
    let mut dirs: Vec<String> = Vec::new();
    for (idx, message) in messages.iter().take(protected_tail_start).enumerate() {
        let Value::String(text) = &message.content else {
            continue;
        };
        if let Some((count, merged_dirs)) = parse_merged_preserved_message_stub(text) {
            stub_indices.push(idx);
            merged_stub_count += 1;
            archived_message_count = archived_message_count.saturating_add(count);
            for dir in merged_dirs {
                if !dirs.iter().any(|existing| existing == &dir) {
                    dirs.push(dir);
                }
            }
            continue;
        }
        if message.role != "user" {
            continue;
        }
        let Some((_kind, file_path)) = parse_preserved_message_stub(text) else {
            continue;
        };
        // New stubs carry a session-relative `session-asset:` alias; resolve it
        // against this session's assets so the merged pointer keeps an absolute
        // directory the model can pass to `tree`. Legacy absolute pointers keep
        // the old parent-dir behavior. An alias that cannot resolve (no overflow
        // dir this round) is left single rather than merged with a wrong or
        // missing directory: it stays reachable and converges on a later round.
        let stub_path =
            match overflow_dir.and_then(|root| session_asset_for_alias(&file_path, root)) {
                Some(resolved) => resolved,
                None if file_path.starts_with("session-asset:") => continue,
                None => PathBuf::from(&file_path),
            };
        stub_indices.push(idx);
        single_stub_count += 1;
        archived_message_count = archived_message_count.saturating_add(1);
        if let Some(parent) = stub_path.parent() {
            let dir = parent.to_string_lossy().into_owned();
            if !dirs.iter().any(|d| d == &dir) {
                dirs.push(dir);
            }
        }
    }
    // With no merged pointer yet, fold only after at least 4 accumulate; once a
    // merged pointer exists, old and new stubs are merged back into that same
    // one, avoiding a permanent extra merged pointer for every 4 new stubs and
    // the re-degradation to O(N).
    // Snapshots from the old version may already contain a role=user merged
    // pointer (generated before the fix). Even when this round needs no
    // re-folding (a single merged pointer and no new per-stub stubs), the
    // existing merged pointer's role must be migrated to internal_note,
    // otherwise retained_turn_start keeps treating it as a real user boundary
    // and pollutes later summary split points.
    for &idx in &stub_indices {
        let is_merged = match &messages[idx].content {
            Value::String(text) => parse_merged_preserved_message_stub(text).is_some(),
            _ => false,
        };
        if is_merged && messages[idx].role != ROLE_INTERNAL_NOTE {
            messages[idx].role = ROLE_INTERNAL_NOTE.to_string();
        }
    }
    if dirs.is_empty()
        || (merged_stub_count == 0 && single_stub_count < MERGE_MIN_STUB_COUNT)
        || (merged_stub_count == 1 && single_stub_count == 0)
    {
        return;
    }

    let merged = build_merged_preserved_message_stub(archived_message_count, &dirs);

    // Delete back-to-front to keep indices valid; the merged pointer is written
    // onto the first stub's Message. It describes runtime archive metadata, not
    // a new user request; if it kept the `user` role, deleting the other stubs
    // would forge a turn boundary and make later tail/summary splitting
    // misjudge multiple rounds of old messages as one recent user turn.
    for &idx in stub_indices.iter().skip(1).rev() {
        messages.remove(idx);
    }
    drop_request_reminder(&mut messages[stub_indices[0]]);
    messages[stub_indices[0]].role = ROLE_INTERNAL_NOTE.to_string();
    messages[stub_indices[0]].content = Value::String(merged);
}

pub(in crate::ai) fn is_preserved_user_or_image_stub(text: &str) -> bool {
    let text = text.trim_start();
    text.starts_with(PRESERVED_CONTENT_STUB_PREFIX)
        || text.starts_with(PRESERVED_MESSAGE_POINTER_PREFIX)
        || text.starts_with(PRESERVED_MESSAGES_POINTER_PREFIX)
        || text.starts_with(LEGACY_MERGED_PRESERVED_USER_STUB_PREFIX)
        || text.starts_with(LEGACY_PRESERVED_USER_TEXT_PREFIX)
        || text.starts_with(LEGACY_PRESERVED_USER_IMAGE_PREFIX)
}

fn parse_preserved_message_stub(text: &str) -> Option<(String, String)> {
    if let Some(payload) = text.strip_prefix(PRESERVED_CONTENT_STUB_PREFIX) {
        let value = serde_json::from_str::<Value>(payload).ok()?;
        let kind = value.get("kind")?.as_str()?.to_string();
        let file_path = value.get("file_path")?.as_str()?.to_string();
        return ((kind == "user" || kind == "image") && !file_path.is_empty())
            .then_some((kind, file_path));
    }

    if text.starts_with(PRESERVED_MESSAGE_POINTER_PREFIX) {
        let kind = text
            .lines()
            .find_map(|line| line.strip_prefix(PRESERVED_CONTENT_KIND_PREFIX))?
            .trim();
        let file_path = text.lines().find_map(archive_file_path_from_line)?.trim();
        return ((kind == "user" || kind == "image") && !file_path.is_empty())
            .then(|| (kind.to_string(), file_path.to_string()));
    }

    let kind = if text.starts_with(LEGACY_PRESERVED_USER_IMAGE_PREFIX) {
        "image"
    } else if text.starts_with(LEGACY_PRESERVED_USER_TEXT_PREFIX) {
        "user"
    } else {
        return None;
    };
    let file_path = text
        .lines()
        .find_map(|line| line.strip_prefix("归档文件: "))?
        .trim();
    (!file_path.is_empty()).then(|| (kind.to_string(), file_path.to_string()))
}

/// Converts the internal archive protocol into a context note the model can
/// understand, while staying compatible with old JSON stubs already on disk.
pub(in crate::ai) fn normalize_preserved_message_stubs_for_model(messages: &mut [Message]) {
    for message in messages {
        let Value::String(text) = &message.content else {
            continue;
        };
        if let Some((count, dirs)) = parse_merged_preserved_message_stub(text) {
            message.content = Value::String(build_merged_preserved_message_stub(count, &dirs));
            // A merged pointer is runtime archive metadata, not a user request;
            // old-version snapshots may still have it on disk as role=user, so
            // this is the fallback migration to keep user/assistant pairing
            // unpolluted.
            message.role = ROLE_INTERNAL_NOTE.to_string();
            continue;
        }
        let Some((kind, file_path)) = parse_preserved_message_stub(text) else {
            continue;
        };
        message.content = Value::String(build_preserved_message_overflow_stub(
            Path::new(&file_path),
            &kind,
        ));
        drop_request_reminder(message);
    }
}

fn first_preserved_content_spill_candidate(
    messages: &[Message],
    budget: usize,
    char_budget: CharBudget,
) -> Option<usize> {
    let keep_recent_user_turns =
        keep_recent_user_turns_when_trimming_with_budget(messages, budget, char_budget);
    let protected_tail_start = retained_turn_start(messages, keep_recent_user_turns);
    let dialogue = RecentDialogue::new_with_budget(messages, budget, char_budget);
    messages[..protected_tail_start]
        .iter()
        .enumerate()
        .position(|(index, message)| {
            (!dialogue.contains(index) || message_contains_image(&message.content))
                && preserved_content_requires_spill(message)
        })
}

fn preserved_content_requires_spill(message: &Message) -> bool {
    if is_system_like_role(&message.role)
        || message.role == "tool"
        || super::is_side_note_message(message)
        || (message.role == "assistant"
            && message
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty()))
    {
        return false;
    }

    if preserved_image_payload_path(&message.content).is_some() {
        return false;
    }
    let text = value_to_string(&message.content);
    if is_preserved_user_or_image_stub(&text) {
        return false;
    }

    // value_to_string replaces image data with a display marker. Spill images
    // by their raw serialized size and ordinary user text by its display size.
    let contains_image = message_contains_image(&message.content);
    let char_count = if contains_image {
        message.content.to_string().chars().count()
    } else {
        text.chars().count()
    };
    (contains_image && char_count >= IMAGE_OVERFLOW_SPILL_MIN_CHARS)
        || (message.role == "user" && char_count >= USER_OVERFLOW_SPILL_MIN_CHARS)
}

#[derive(Clone, Copy, Default)]
struct PreservedTailWindow {
    start: usize,
    chars: usize,
}

/// State for one in-place spill pass. A spill retains the role and synthetic-user
/// origin, so all user-turn boundaries stay fixed. Only billable sizes change.
/// Rebuild this state when the caller supplies a different message sequence.
struct PreservedContentSpillCursor {
    next: usize,
    total_chars: usize,
    windows: [PreservedTailWindow; KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MAX],
}

impl PreservedContentSpillCursor {
    fn new(messages: &[Message], char_budget: CharBudget) -> Self {
        let mut windows =
            [PreservedTailWindow::default(); KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MAX];
        let mut total_chars = 0;
        let mut user_turns = 0;
        // One reverse walk collects both the full total and each possible tail
        // total, counting the same fields as the selected char budget exactly once.
        for (idx, message) in messages.iter().enumerate().rev() {
            total_chars += char_budget.message_chars(message);
            if message.role == "user" && !super::is_runtime_synthetic_user_message(message) {
                user_turns += 1;
                if let Some(window) = windows.get_mut(user_turns - 1) {
                    *window = PreservedTailWindow {
                        start: idx,
                        chars: total_chars,
                    };
                }
            }
        }
        for (index, window) in windows.iter_mut().enumerate() {
            // retained_turn_start protects the entire sequence when there are
            // no more real user turns than the requested retention count.
            if user_turns <= index + 1 {
                *window = PreservedTailWindow {
                    start: 0,
                    chars: total_chars,
                };
            }
        }
        Self {
            next: 0,
            total_chars,
            windows,
        }
    }

    fn protected_tail_start(&self, budget: usize) -> usize {
        let mut keep = if self.total_chars <= KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS {
            KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MAX
        } else {
            KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MIN
        };
        if budget > 0 {
            while keep > 1 && self.windows[keep - 1].chars > budget {
                keep -= 1;
            }
        }
        self.windows[keep - 1].start
    }

    fn next_candidate(
        &mut self,
        messages: &[Message],
        budget: usize,
        dialogue: &RecentDialogue,
    ) -> Option<usize> {
        // The boundary can move when a replacement crosses the total-size
        // threshold or makes a larger tail fit. Re-evaluate the original rule
        // from the cached totals rather than rescanning messages.
        let protected_tail_start = self.protected_tail_start(budget);
        while self.next < protected_tail_start {
            let idx = self.next;
            self.next += 1;
            if (!dialogue.contains(idx) || message_contains_image(&messages[idx].content))
                && preserved_content_requires_spill(&messages[idx])
            {
                return Some(idx);
            }
        }
        None
    }

    fn record_replacement(&mut self, idx: usize, before_chars: usize, after_chars: usize) {
        self.total_chars = self.total_chars - before_chars + after_chars;
        for window in &mut self.windows {
            if idx >= window.start {
                window.chars = window.chars - before_chars + after_chars;
            }
        }
    }
}

fn write_preserved_message_overflow_file(
    overflow_dir: &Path,
    message: &Message,
    kind: &str,
) -> Option<PathBuf> {
    let subdir = if kind == "image" {
        PRESERVED_IMAGE_OVERFLOW_DIR
    } else {
        PRESERVED_USER_OVERFLOW_DIR
    };
    let dir = overflow_dir.join(subdir);
    std::fs::create_dir_all(&dir).ok()?;

    let mut payload = serde_json::Map::new();
    payload.insert("role".to_string(), Value::String(message.role.clone()));
    payload.insert("kind".to_string(), Value::String(kind.to_string()));
    payload.insert("content".to_string(), message.content.clone());
    if let Some(tool_calls) = &message.tool_calls {
        payload.insert(
            "tool_calls".to_string(),
            serde_json::to_value(tool_calls).ok()?,
        );
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        payload.insert(
            "tool_call_id".to_string(),
            Value::String(tool_call_id.clone()),
        );
    }

    let serialized = serde_json::to_string_pretty(&Value::Object(payload)).ok()?;
    // Content-addressed name: re-spilling identical content reuses one file
    // instead of orphaning a timestamp+uuid file per round. 24 hex chars
    // (96 bits) match the folded/spilled tool-overflow precedent. The writer
    // verifies exact bytes when an archive already occupies the path.
    let digest = content_sha256_hex(serialized.as_bytes());
    let path = dir.join(format!("{kind}-{}.json", &digest[..24]));
    if PlannedArchiveWrite::new(path.clone(), serialized).commit() {
        Some(path)
    } else {
        None
    }
}

fn build_preserved_message_overflow_stub(path: &Path, kind: &str) -> String {
    format!(
        "{PRESERVED_MESSAGE_POINTER_PREFIX}\n{PRESERVED_CONTENT_KIND_PREFIX}{kind}\n{ARCHIVE_FILE_PATH_PREFIX}{}\n{PRESERVED_POINTER_SCOPE}ARCHIVE POINTER ONLY: the original content is not present here. This metadata is not user-authored text, a new request, or a correction. Earlier content was archived verbatim. Use read_file only when the current task needs the original content. If recovery fails, the original content remains unknown; do not substitute an older request or rerun historical actions.",
        stub_archive_display_path(path)
    )
}

pub(in crate::ai) fn render_preserved_image_payload_pointer(part: &Value) -> Option<String> {
    let path = preserved_image_payload_path_from_part(part)?;
    Some(format!(
        "{PRESERVED_IMAGE_PAYLOAD_POINTER_PREFIX}\n{ARCHIVE_FILE_PATH_PREFIX}{path}\nprovenance: runtime_archive_pointer\ncoverage: image_payload_only_user_text_inline\nIMAGE PAYLOAD POINTER: image bytes were archived verbatim; the following text parts remain exact user-authored input. Read the archive only when the image itself is needed."
    ))
}

fn preserved_image_payload_path_from_part(part: &Value) -> Option<&str> {
    if part.get("type").and_then(Value::as_str) != Some("reference")
        || part.get("kind").and_then(Value::as_str) != Some(PRESERVED_IMAGE_PAYLOAD_REFERENCE_KIND)
    {
        return None;
    }
    let path = part.get("archive_file_path")?.as_str()?;
    let file_name = path
        .strip_prefix("session-asset:")?
        .strip_prefix(PRESERVED_IMAGE_OVERFLOW_DIR)?
        .strip_prefix("/image-")?
        .strip_suffix(".json")?;
    (file_name.len() == 24 && file_name.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then_some(path)
}

pub(super) fn is_preserved_image_payload_pointer_part(part: &Value) -> bool {
    preserved_image_payload_path_from_part(part).is_some()
}

fn preserved_image_payload_path(content: &Value) -> Option<&str> {
    if message_contains_image(content) {
        return None;
    }
    preserved_image_payload_path_from_part(content.as_array()?.first()?)
}

fn replace_image_payload_with_pointer(message: &mut Message, path: &Path) -> bool {
    let Some(parts) = message.content.as_array() else {
        return false;
    };
    let mut retained = Vec::with_capacity(parts.len());
    retained.push(serde_json::json!({
        "type": "reference",
        "kind": PRESERVED_IMAGE_PAYLOAD_REFERENCE_KIND,
        "archive_file_path": stub_archive_display_path(path),
    }));
    retained.extend(
        parts
            .iter()
            .filter(|part| {
                part.get("type").and_then(Value::as_str) != Some("image_url")
                    && part.get("image_url").is_none()
            })
            .cloned(),
    );
    message.content = Value::Array(retained);
    true
}

fn age_out_preserved_image_payloads(
    messages: &mut [Message],
    dialogue: &RecentDialogue,
    overflow_dir: &Path,
) {
    for (index, message) in messages.iter_mut().enumerate() {
        if dialogue.contains(index) {
            continue;
        }
        let Some(path) = preserved_image_payload_path(&message.content).map(str::to_string) else {
            continue;
        };
        if !session_asset_for_alias(&path, overflow_dir).is_some_and(|asset| asset.is_file()) {
            continue;
        }
        message.content = Value::String(build_preserved_message_overflow_stub(
            Path::new(&path),
            "image",
        ));
        drop_request_reminder(message);
    }
}

pub(super) fn try_spill_preserved_message_to_stub(
    messages: &mut [Message],
    overflow_dir: &Path,
    budget: usize,
) -> bool {
    try_spill_preserved_message_to_stub_with_budget(
        messages,
        overflow_dir,
        budget,
        CharBudget::Payload,
    )
}

pub(super) fn try_spill_preserved_message_to_stub_with_budget(
    messages: &mut [Message],
    overflow_dir: &Path,
    budget: usize,
    char_budget: CharBudget,
) -> bool {
    let Some(idx) = first_preserved_content_spill_candidate(messages, budget, char_budget) else {
        return false;
    };
    let preserve_user_text =
        RecentDialogue::new_with_budget(messages, budget, char_budget).contains(idx);
    spill_preserved_message_to_stub_at(messages, overflow_dir, idx, preserve_user_text)
}

fn spill_preserved_message_to_stub_at(
    messages: &mut [Message],
    overflow_dir: &Path,
    idx: usize,
    preserve_user_text: bool,
) -> bool {
    let kind = if message_contains_image(&messages[idx].content) {
        "image"
    } else {
        "user"
    };
    let Some(path) = write_preserved_message_overflow_file(overflow_dir, &messages[idx], kind)
    else {
        return false;
    };
    let partial_image_spill = kind == "image"
        && preserve_user_text
        && messages[idx].role == "user"
        && replace_image_payload_with_pointer(&mut messages[idx], &path);
    if !partial_image_spill {
        messages[idx].content = Value::String(build_preserved_message_overflow_stub(&path, kind));
        // A full stub replaces the message the reminder framed; replaying it
        // onto archive metadata would only re-add the bytes the spill removed.
        drop_request_reminder(&mut messages[idx]);
    }
    true
}

fn drop_request_reminder(message: &mut Message) {
    if crate::ai::history::request_reminder(message).is_some() {
        message.reasoning_content = None;
    }
}

/// Proactively moves oversized old user / image messages (before the protected
/// tail window) into session assets, replacing them in place with compact
/// stubs. The originals stay zero-compressed on disk but no longer occupy each
/// request's payload.
///
/// This complements the budget-driven in-loop spill: images are
/// billed nominally at [`super::IMAGE_BUDGET_CHARS`] in the budget, so a single large
/// image no longer triggers `messages_total_chars > max_chars` by itself, so
/// the in-loop spill would never be called. This pass instead spills "whenever
/// an old message's raw size exceeds the threshold, regardless of budget",
/// both ensuring large images / long user texts get zero-compression archived
/// and keeping them from polluting every later request. Images inside the
/// structural tail remain inline; an older image whose user text is protected
/// by [`RecentDialogue`] spills only the image payload and keeps that text.
pub(super) fn spill_oversized_preserved_messages(
    messages: &mut [Message],
    overflow_dir: &Path,
    budget: usize,
) {
    spill_oversized_preserved_messages_with_budget(
        messages,
        overflow_dir,
        budget,
        CharBudget::Payload,
    )
}

pub(super) fn spill_oversized_preserved_messages_with_budget(
    messages: &mut [Message],
    overflow_dir: &Path,
    budget: usize,
    char_budget: CharBudget,
) {
    let dialogue = RecentDialogue::new_with_budget(messages, budget, char_budget);
    age_out_preserved_image_payloads(messages, &dialogue, overflow_dir);
    let mut cursor = PreservedContentSpillCursor::new(messages, char_budget);
    while let Some(idx) = cursor.next_candidate(messages, budget, &dialogue) {
        let before_chars = char_budget.message_chars(&messages[idx]);
        if !spill_preserved_message_to_stub_at(messages, overflow_dir, idx, dialogue.contains(idx))
        {
            break;
        }
        cursor.record_replacement(idx, before_chars, char_budget.message_chars(&messages[idx]));
        // Every examined prefix message is now either an unchanged ineligible
        // message or a recognized stub. Restarting at zero cannot select it.
    }
}

#[cfg(test)]
#[path = "preserved_spill_tests.rs"]
mod preserved_spill_tests;

#[cfg(test)]
#[path = "cpu_hotspot_differential_tests.rs"]
mod cpu_hotspot_differential_tests;

fn structured_tool_output_summary(text: &str, max_chars: usize) -> String {
    let lines = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    if lines.is_empty() {
        return String::new();
    }
    if lines.len() <= 8 {
        let mut out = Vec::new();
        let mut used = 0usize;
        for line in lines
            .into_iter()
            .map(tool_line_signature)
            .filter(|line| !line.is_empty())
        {
            let extra = if out.is_empty() { 0 } else { 1 };
            if used + extra + line.chars().count() > max_chars {
                break;
            }
            used += extra + line.chars().count();
            out.push(line);
        }
        return out.join("\n");
    }

    let mut sections = Vec::new();
    push_section_with_budget(
        &mut sections,
        format!("tool_output_lines: {}", lines.len()),
        max_chars,
    );

    let key_signals = lines
        .iter()
        .filter(|line| is_important_tool_line(line))
        .map(|line| tool_line_signature(line))
        .filter(|line| !line.is_empty())
        .fold(Vec::new(), |mut acc: Vec<String>, line| {
            push_unique_limited_global(&mut acc, line, 4);
            acc
        });
    if !key_signals.is_empty() {
        push_section_with_budget(
            &mut sections,
            format!("key_signals: {}", key_signals.join(" || ")),
            max_chars,
        );
    }

    let path_hints = lines
        .iter()
        .flat_map(|line| extract_path_like_tokens(line))
        .fold(Vec::new(), |mut acc: Vec<String>, token| {
            push_unique_limited_global(&mut acc, token, 4);
            acc
        });
    if !path_hints.is_empty() {
        push_section_with_budget(
            &mut sections,
            format!("paths: {}", path_hints.join(", ")),
            max_chars,
        );
    }

    let chunk_size = (lines.len() / 3).max(1);
    let mut chunk_summaries = Vec::new();
    for (chunk_index, chunk) in lines.chunks(chunk_size).take(3).enumerate() {
        let chunk_summary = summarize_tool_chunk(chunk_index + 1, chunk);
        if !chunk_summary.is_empty() {
            chunk_summaries.push(chunk_summary);
        }
    }
    if !chunk_summaries.is_empty() {
        push_section_with_budget(
            &mut sections,
            format!("chunks:\n- {}", chunk_summaries.join("\n- ")),
            max_chars,
        );
    }

    sections.join("\n")
}

fn push_section_with_budget(target: &mut Vec<String>, section: String, max_chars: usize) {
    if section.is_empty() {
        return;
    }
    let current = if target.is_empty() {
        0
    } else {
        target.join("\n").chars().count() + 1
    };
    if current + section.chars().count() <= max_chars {
        target.push(section);
        return;
    }
    if target.is_empty() {
        target.push(summarize_text(&section, max_chars));
    }
}

fn summarize_tool_chunk(chunk_index: usize, chunk: &[&str]) -> String {
    if chunk.is_empty() {
        return String::new();
    }
    let mut picks: Vec<String> = Vec::new();
    let first = tool_line_signature(chunk[0]);
    if !first.is_empty() {
        push_unique_limited_global(&mut picks, first, 4);
    }
    for line in chunk
        .iter()
        .filter(|line| is_important_tool_line(line))
        .take(2)
    {
        let sig = tool_line_signature(line);
        if !sig.is_empty() {
            push_unique_limited_global(&mut picks, sig, 4);
        }
    }
    if let Some(last) = chunk.last() {
        let last = tool_line_signature(last);
        if !last.is_empty() {
            push_unique_limited_global(&mut picks, last, 4);
        }
    }
    if picks.is_empty() {
        return String::new();
    }
    format!("chunk_{chunk_index}: {}", picks.join(" | "))
}

pub(super) fn tool_line_signature(line: &str) -> String {
    let normalized = normalize_whitespace(line);
    if normalized.is_empty() {
        return String::new();
    }
    let words = normalized.split_whitespace().collect::<Vec<_>>();
    if words.len() <= 18 {
        return normalized;
    }

    let head = words.iter().take(12).copied().collect::<Vec<_>>().join(" ");
    let mut notable_tail = Vec::new();
    for word in words.iter().rev() {
        let token = word.trim_matches(|ch: char| {
            ch.is_whitespace()
                || matches!(
                    ch,
                    ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
                )
        });
        if token.is_empty() {
            continue;
        }
        let looks_notable = token.contains('/')
            || token.contains('.')
            || token.chars().any(|ch| ch.is_ascii_digit())
            || looks_like_error_code(token);
        if looks_notable {
            push_unique_limited_global(&mut notable_tail, token.to_string(), 4);
        }
    }
    notable_tail.reverse();
    if notable_tail.is_empty() {
        return head;
    }
    format!("{head} | {}", notable_tail.join(" "))
}

fn is_important_tool_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("error")
        || lower.contains("failed")
        || lower.contains("panic")
        || lower.contains("exception")
        || lower.contains("timeout")
        || lower.contains("not found")
        || lower.contains("traceback")
        || lower.contains("exit code")
        || lower.contains("warning")
        || lower.contains("completed")
        || lower.contains("success")
}

fn extract_path_like_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in line.split_whitespace() {
        let token = raw.trim_matches(|ch: char| {
            ch.is_whitespace()
                || matches!(
                    ch,
                    ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
                )
        });
        if token.len() > 160 || token.is_empty() {
            continue;
        }
        if token.starts_with("http://") || token.starts_with("https://") {
            continue;
        }
        let looks_like_path = token.contains('/')
            || [
                ".rs", ".tsx", ".ts", ".jsx", ".js", ".py", ".go", ".java", ".kt", ".swift", ".c",
                ".cc", ".cpp", ".h", ".hpp", ".toml", ".yaml", ".yml", ".json",
            ]
            .iter()
            .any(|suffix| token.ends_with(suffix));
        if looks_like_path {
            push_unique_limited_global(&mut out, token.to_string(), 8);
        }
    }
    out
}

fn looks_like_error_code(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 5 && bytes[0] == b'E' && bytes[1..].iter().all(|byte| byte.is_ascii_digit())
}

fn push_unique_limited_global(target: &mut Vec<String>, value: String, max_items: usize) {
    if value.is_empty() || target.iter().any(|item| item == &value) || target.len() >= max_items {
        return;
    }
    target.push(value);
}

pub(super) fn build_persisted_summary_text(messages: &[Message], max_chars: usize) -> String {
    // The deterministic fallback obeys the same no-recursive-summary contract
    // as the model path. Callers preserve old notes or archive them separately.
    let fresh = super::summary_delta_messages(messages);
    let messages = fresh.as_slice();
    #[derive(Default, Clone)]
    struct TurnSummary {
        topic_key: String,
        topic_label: String,
        user: String,
        user_key: String,
        assistant_final: String,
        tool_names: Vec<String>,
        tool_highlights: Vec<String>,
        count: usize,
    }

    fn normalize_semantic_key(s: &str) -> String {
        let mut out = String::new();
        for ch in s.chars() {
            let is_cjk = ('\u{4E00}'..='\u{9FFF}').contains(&ch);
            if is_cjk || ch.is_ascii_alphanumeric() {
                out.push(ch.to_ascii_lowercase());
                continue;
            }
            if ch.is_whitespace() {
                out.push(' ');
            }
        }
        normalize_whitespace(&out)
    }

    fn extract_topic_from_text(text: &str) -> Option<(String, String)> {
        fn trim_punct(s: &str) -> &str {
            s.trim_matches(|ch: char| {
                ch.is_whitespace()
                    || matches!(
                        ch,
                        ',' | '.'
                            | ';'
                            | ':'
                            | '!'
                            | '?'
                            | '('
                            | ')'
                            | '['
                            | ']'
                            | '{'
                            | '}'
                            | '<'
                            | '>'
                            | '"'
                            | '\''
                            | '`'
                    )
            })
        }

        fn candidate_file_token(token: &str) -> Option<&str> {
            let token = trim_punct(token);
            if token.is_empty() || token.len() > 96 {
                return None;
            }
            if token.starts_with("http://") || token.starts_with("https://") {
                return None;
            }
            let token = token.split('#').next().unwrap_or(token);
            let token = token.split('?').next().unwrap_or(token);
            let token = token.split_once(':').map(|(a, _)| a).unwrap_or(token);
            let suffixes = [
                ".rs", ".tsx", ".ts", ".jsx", ".js", ".py", ".go", ".java", ".kt", ".swift", ".c",
                ".cc", ".cpp", ".h", ".hpp", ".toml", ".yaml", ".yml", ".json",
            ];
            if suffixes.iter().any(|suf| token.ends_with(suf)) {
                return Some(token);
            }
            None
        }

        fn basename(path: &str) -> &str {
            path.rsplit('/').next().unwrap_or(path)
        }

        fn find_error_code(text: &str) -> Option<String> {
            let bytes = text.as_bytes();
            let mut i = 0usize;
            while i + 5 <= bytes.len() {
                if bytes[i] == b'E'
                    && bytes[i + 1].is_ascii_digit()
                    && bytes[i + 2].is_ascii_digit()
                    && bytes[i + 3].is_ascii_digit()
                    && bytes[i + 4].is_ascii_digit()
                {
                    let code = &text[i..i + 5];
                    return Some(code.to_string());
                }
                i += 1;
            }
            None
        }

        if let Some(code) = find_error_code(text) {
            return Some((code.to_ascii_lowercase(), code));
        }

        for raw in text.split_whitespace() {
            if let Some(token) = candidate_file_token(raw) {
                let label = basename(token).to_string();
                return Some((token.to_ascii_lowercase(), label));
            }
            let token = trim_punct(raw);
            if token.contains('/')
                && token.len() <= 96
                && token.chars().any(|c| c == '.')
                && !token.starts_with("http://")
                && !token.starts_with("https://")
            {
                let label = basename(token).to_string();
                return Some((token.to_ascii_lowercase(), label));
            }
        }

        None
    }

    fn push_unique_limited(target: &mut Vec<String>, value: String, max_items: usize) {
        if value.is_empty() || target.iter().any(|item| item == &value) || target.len() >= max_items
        {
            return;
        }
        target.push(value);
    }

    fn tool_highlight(text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let lowered = text.to_ascii_lowercase();
        let important = lowered.contains("error")
            || lowered.contains("failed")
            || lowered.contains("panic")
            || lowered.contains("exception")
            || lowered.contains("[error]");
        if important {
            return extract_important_lines(text, 120);
        }
        summarize_text(&normalize_whitespace(text), 80)
    }

    fn extract_important_lines(text: &str, target_chars: usize) -> String {
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.is_empty() {
            return String::new();
        }
        let mut selected: Vec<&str> = Vec::new();
        let mut chars = 0usize;
        for line in &lines {
            let lowered = line.to_ascii_lowercase();
            let is_key = lowered.contains("error")
                || lowered.contains("failed")
                || lowered.contains("panic")
                || lowered.contains("exception")
                || lowered.contains("not found")
                || lowered.contains("timeout");
            if is_key || selected.is_empty() {
                if chars + line.trim().chars().count() + 2 > target_chars {
                    if selected.is_empty() {
                        let trimmed = line.trim();
                        selected.push(trimmed);
                    }
                    break;
                }
                selected.push(line.trim());
                chars += line.trim().chars().count() + 2;
            }
        }
        let result = selected.join("; ");
        if result.chars().count() <= target_chars {
            return result;
        }
        keep_ends_by_chars(&result, target_chars)
    }

    fn finalize_turn(turns: &mut Vec<TurnSummary>, current: &mut TurnSummary) {
        if current.user.trim().is_empty()
            && current.assistant_final.trim().is_empty()
            && current.tool_names.is_empty()
            && current.tool_highlights.is_empty()
        {
            *current = TurnSummary::default();
            return;
        }
        if current.count == 0 {
            current.count = 1;
        }
        turns.push(current.clone());
        *current = TurnSummary::default();
    }

    fn merge_turns(mut turns: Vec<TurnSummary>) -> Vec<TurnSummary> {
        let mut out: Vec<TurnSummary> = Vec::with_capacity(turns.len());
        for turn in turns.drain(..) {
            if let Some(last) = out.last_mut()
                && !turn.user_key.is_empty()
                && last.user_key == turn.user_key
            {
                last.count = last.count.saturating_add(turn.count.max(1));
                if last.topic_label.is_empty() && !turn.topic_label.is_empty() {
                    last.topic_label = turn.topic_label;
                    last.topic_key = turn.topic_key;
                }
                if !turn.assistant_final.is_empty()
                    && turn.assistant_final != last.assistant_final
                    && last.assistant_final.chars().count() < 200
                {
                    if last.assistant_final.is_empty() {
                        last.assistant_final = turn.assistant_final;
                    } else {
                        last.assistant_final = summarize_text(
                            &format!("{} / {}", last.assistant_final, turn.assistant_final),
                            250,
                        );
                    }
                }
                for name in turn.tool_names {
                    push_unique_limited(&mut last.tool_names, name, 6);
                }
                for h in turn.tool_highlights {
                    push_unique_limited(&mut last.tool_highlights, h, 3);
                }
                continue;
            }
            out.push(turn);
        }
        out
    }

    fn render_line(turn: &TurnSummary) -> String {
        let mut line = String::new();
        if turn.count > 1 {
            line.push_str(&format!("repeated ×{} ", turn.count));
        }
        if !turn.topic_label.is_empty() {
            line.push_str("Topic: ");
            line.push_str(&turn.topic_label);
            line.push_str(" | ");
        }
        if !turn.user.is_empty() {
            line.push_str("User: ");
            line.push_str(&turn.user);
        }
        if !turn.assistant_final.is_empty() {
            if !line.is_empty() {
                line.push_str(" | ");
            }
            line.push_str("Assistant's previous answer (not independently verified): ");
            line.push_str(&turn.assistant_final);
        }
        if !turn.tool_names.is_empty() {
            if !line.is_empty() {
                line.push_str(" | ");
            }
            line.push_str("Tools: ");
            line.push_str(&turn.tool_names.join(", "));
        }
        if !turn.tool_highlights.is_empty() {
            if !line.is_empty() {
                line.push_str(" | ");
            }
            line.push_str("Key: ");
            line.push_str(&turn.tool_highlights.join(", "));
        }
        line
    }

    fn render_known_tool_line(turn: &TurnSummary) -> Option<String> {
        if turn.tool_names.is_empty() {
            return None;
        }
        let mut line = String::new();
        line.push_str("- ");
        line.push_str(&turn.tool_names.join(", "));
        if !turn.topic_label.is_empty() {
            line.push_str(" @ ");
            line.push_str(&turn.topic_label);
        }
        if !turn.tool_highlights.is_empty() {
            line.push_str(" => ");
            line.push_str(&turn.tool_highlights.join(", "));
        }
        Some(line)
    }

    fn push_line_with_budget(lines: &mut Vec<String>, mut line: String, max_chars: usize) -> bool {
        let line_chars = line.chars().count();
        if lines.is_empty() {
            if line_chars > max_chars {
                lines.push(summarize_text(&line, max_chars));
                return true;
            }
            lines.push(line);
            return true;
        }
        let current_len = lines.join("\n").chars().count();
        let remaining = max_chars.saturating_sub(current_len + 1);
        if remaining < 30 {
            return false;
        }
        if line_chars > remaining {
            line = summarize_text(&line, remaining);
        }
        if line.chars().count() <= remaining {
            lines.push(line);
            true
        } else {
            false
        }
    }

    let mut initial_goal = String::new();
    let mut pre_summary_lines: Vec<String> = Vec::new();
    let mut turns: Vec<TurnSummary> = Vec::new();
    let mut current = TurnSummary::default();
    let session_calls = SessionSnapshotCalls::new(messages);

    for message in messages {
        let text = normalize_whitespace(&value_to_string(&message.content));
        match message.role.as_str() {
            role if role == ROLE_INTERNAL_NOTE => {
                if let Some(body) = automatic_summary_body(&text) {
                    let normalized =
                        summarize_text(&strip_nested_prior_summary_prefixes(body), 400);
                    if !normalized.is_empty() {
                        push_unique_limited(
                            &mut pre_summary_lines,
                            format!("- Earlier summary: {normalized}"),
                            3,
                        );
                    }
                }
            }
            role if is_system_like_role(role) => {}
            "user" => {
                finalize_turn(&mut turns, &mut current);
                if initial_goal.is_empty() {
                    initial_goal = summarize_text(&text, 240);
                }
                current.user = summarize_text(&text, 200);
                current.user_key = truncate_to_chars(&normalize_semantic_key(&text), 160);
                if let Some((k, label)) = extract_topic_from_text(&text) {
                    current.topic_key = k;
                    current.topic_label = label;
                }
                if current.count == 0 {
                    current.count = 1;
                }
            }
            "assistant" => {
                if !text.is_empty() {
                    current.assistant_final = summarize_text(&text, 250);
                    if current.topic_key.is_empty() {
                        if let Some((k, label)) = extract_topic_from_text(&text) {
                            current.topic_key = k;
                            current.topic_label = label;
                        }
                    }
                }
                if let Some(tool_calls) = &message.tool_calls {
                    for tool_call in tool_calls {
                        push_unique_limited(
                            &mut current.tool_names,
                            tool_call.function.name.clone(),
                            6,
                        );
                        if current.topic_key.is_empty() {
                            current.topic_key = tool_call.function.name.to_ascii_lowercase();
                            current.topic_label = tool_call.function.name.clone();
                        }
                    }
                }
            }
            "tool" => {
                if let Some(call) = session_calls.get(message)
                    && message
                        .content
                        .as_str()
                        .and_then(|text| session_snapshot_source_line(call, text))
                        .is_some()
                {
                    continue;
                }
                let h = tool_highlight(&text);
                if !h.is_empty() {
                    push_unique_limited(&mut current.tool_highlights, h.clone(), 3);
                    if current.topic_key.is_empty() {
                        if let Some((k, label)) = extract_topic_from_text(&h) {
                            current.topic_key = k;
                            current.topic_label = label;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    finalize_turn(&mut turns, &mut current);

    let recent_count = turns.len().min(3);
    let recent_turns: Vec<TurnSummary> = turns
        .iter()
        .rev()
        .take(recent_count)
        .rev()
        .cloned()
        .collect();

    let pending_tasks: Vec<String> = turns
        .iter()
        .rev()
        .take(2)
        .filter(|t| !t.user.is_empty() && t.assistant_final.is_empty())
        .map(|t| t.user.clone())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    let merged = merge_turns(turns);
    let mut known_tool_lines: Vec<String> = Vec::new();
    for t in &merged {
        if let Some(line) = render_known_tool_line(t)
            && !known_tool_lines.iter().any(|existing| existing == &line)
            && known_tool_lines.len() < 10
        {
            known_tool_lines.push(line);
        }
    }
    let reserved_tool_chars = if known_tool_lines.is_empty() {
        0
    } else {
        let tool_blob = format!(
            "Verified facts and sources:\n{}",
            known_tool_lines.join("\n")
        );
        tool_blob.chars().count().min(max_chars / 3)
    };
    // Newest-first budget reservation: the tail (current work + pending
    // tasks) carries this fragment's latest correction and unanswered work,
    // so it claims budget before older history and tool lines. Build order
    // follows survival priority (tail, head, tools), while emit order stays
    // readable (head, tools, tail). The final summarize_text caps the rendered
    // output, including section headings and separators.
    let tail_cap = max_chars / 2;
    let tool_reserve = reserved_tool_chars.min(max_chars.saturating_sub(tail_cap + 2));
    // Pending tasks first (unanswered turns are the most critical), then the
    // current-work window; both filled newest-first so a binding cap drops
    // the oldest-of-recent instead of the latest correction, and both
    // emitted in chronological order.
    let mut tail: Vec<String> = Vec::new();
    {
        let mut pending: Vec<String> = Vec::new();
        for task in pending_tasks.iter().rev() {
            if !push_line_with_budget(
                &mut pending,
                format!("- {}", summarize_text(task, 300)),
                tail_cap,
            ) {
                break;
            }
        }
        pending.reverse();
        let current_cap = tail_cap.saturating_sub(pending.join("\n").chars().count() + 1);
        let mut current: Vec<String> = Vec::new();
        for t in recent_turns.iter().rev() {
            let mut parts = Vec::new();
            if !t.topic_label.is_empty() {
                parts.push(format!("Topic: {}", t.topic_label));
            }
            if !t.user.is_empty() {
                parts.push(format!("User: {}", t.user));
            }
            if !t.assistant_final.is_empty() {
                parts.push(format!(
                    "Assistant's previous answer (not independently verified): {}",
                    t.assistant_final
                ));
            }
            if !t.tool_names.is_empty() {
                parts.push(format!("Tools: {}", t.tool_names.join(", ")));
            }
            if !t.tool_highlights.is_empty() {
                parts.push(format!("Key: {}", t.tool_highlights.join(", ")));
            }
            let line = format!("- {}", parts.join(" | "));
            if !push_line_with_budget(&mut current, summarize_text(&line, 600), current_cap) {
                break;
            }
        }
        current.reverse();
        if !current.is_empty() {
            tail.push(String::new());
            tail.push("Current work:".to_string());
            tail.extend(current);
        }
        if !pending.is_empty() {
            tail.push(String::new());
            tail.push("Pending tasks:".to_string());
            tail.extend(pending);
        }
    }
    let tail_used = tail.join("\n").chars().count();
    let head_cap = max_chars.saturating_sub(tail_used + tool_reserve + 2);
    let mut head: Vec<String> = Vec::new();
    if !initial_goal.is_empty() {
        let _ = push_line_with_budget(&mut head, format!("Main request: {initial_goal}"), head_cap);
    }
    for s in pre_summary_lines.into_iter().take(3) {
        if !push_line_with_budget(&mut head, s, head_cap) {
            break;
        }
    }
    for t in &merged {
        if !push_line_with_budget(&mut head, format!("- {}", render_line(t)), head_cap) {
            break;
        }
    }
    let head_used = head.join("\n").chars().count();
    let tool_cap = max_chars.saturating_sub(tail_used + head_used + 2);
    let mut tools: Vec<String> = Vec::new();
    if !known_tool_lines.is_empty() {
        let _ = push_line_with_budget(
            &mut tools,
            "Verified facts and sources:".to_string(),
            tool_cap,
        );
        for line in known_tool_lines {
            if !push_line_with_budget(&mut tools, line, tool_cap) {
                break;
            }
        }
    }
    let mut sections: Vec<String> = Vec::new();
    if !head.is_empty() {
        sections.push(head.join("\n"));
    }
    if !tools.is_empty() {
        sections.push(tools.join("\n"));
    }
    if !tail.is_empty() {
        sections.push(tail.join("\n"));
    }
    summarize_text(&sections.join("\n"), max_chars)
}
