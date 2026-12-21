use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::ai::types::App;

use super::types::{
    Message, ROLE_INTERNAL_NOTE, has_runtime_message_metadata, is_internal_note_role,
    is_runtime_synthetic_user_message, is_side_note_message, is_system_like_role,
    last_real_user_index, prepend_request_reminder, request_reminder, retained_turn_start,
    user_input_turn_count,
};

// Stage timing is enabled only by the ignored CPU profile test on its thread.
// Normal builds expand to the original expression without any timer state.
macro_rules! profile_compression_stage {
    ($name:literal, $body:expr) => {{
        #[cfg(test)]
        let _stage = $crate::ai::history::compress::cpu_profile_tests::StageTimer::start($name);
        $body
    }};
}

mod dedup;
mod incremental;
#[cfg(test)]
mod incremental_normalize_tests;
pub(in crate::ai) mod summary_input;
pub(in crate::ai) use incremental::SOURCE_DIR;
pub(in crate::ai) use incremental::{is_incremental_summary, render_incremental_summary_sources};
pub(in crate::ai) const INCREMENTAL_SUMMARY_PREFIX: &str = incremental::INCREMENTAL_SUMMARY_PREFIX;
use incremental::{plan_incremental_summary_without_app, summary_delta_messages};
mod folded_prune;
pub(crate) mod llm_prune;
mod overflow_sink;
mod prune_authorization;
mod recent_dialogue;
mod text_utils;
mod tool_groups;
mod tool_overflow;

pub(in crate::ai) use prune_authorization::PruneAuthorization;
use recent_dialogue::RecentDialogue;
use text_utils::{keep_ends_by_chars, truncate_head_tail_marked};
#[cfg(test)]
use tool_groups::first_trim_candidate;
#[cfg(test)]
use tool_groups::{FOLDED_TOOL_GROUP_ARCHIVE_DIR, fold_early_tool_groups};
use tool_groups::{
    MID_TURN_LLM_SUMMARY_KEEP_RECENT_TOOL_GROUPS, ToolGroupFoldPlan, count_tool_group_anchors,
    first_trim_candidate_with_budget, is_protected_leading_system_like_message,
    plan_early_tool_groups, plan_early_tool_groups_with_budget, recent_tool_group_message_indices,
    recent_tool_result_groups,
};
#[cfg(test)]
use tool_overflow::try_spill_preserved_message_to_stub;
#[cfg(test)]
use tool_overflow::{
    FINGERPRINT_KEY_COUNT, PRESERVED_TOOL_OVERFLOW_STUB_PREFIX, build_overflow_content_preview,
    build_preserved_tool_overflow_stub, collapse_overflow_stub_to_anchor,
    extract_fingerprint_keywords, minimize_overflow_stub_to_pointer,
    normalize_internal_notes_for_summary_model, stub_fingerprint_line,
    write_preserved_tool_overflow_file_stable,
};
use tool_overflow::{
    age_out_overflow_stub_previews, build_persisted_summary_text,
    build_persisted_summary_text_with_app, enforce_protected_precision_group_budget,
    is_preserved_tool_overflow_content, merge_old_user_overflow_stubs,
    minimize_overflow_stubs_for_hard_budget, normalize_preserved_message_stubs_for_model,
    prepare_persisted_summary_messages, prepare_tool_messages_structured,
    spill_oversized_preserved_messages_with_budget, spill_protected_precision_to_fit,
    try_spill_preserved_message_to_stub_with_budget,
};
pub(in crate::ai) use tool_overflow::{
    cap_oversized_tool_results_for_context, is_preserved_user_or_image_stub,
    matches_raw_tool_result_archive, render_preserved_image_payload_pointer,
};

pub(in crate::ai) fn has_valid_folded_tool_provenance(message: &Message) -> bool {
    folded_prune::provenance(message).is_some()
}

#[cfg(test)]
pub(in crate::ai) fn fold_early_tool_groups_for_test(
    messages: &[Message],
    keep_recent_groups: usize,
    overflow_dir: Option<&Path>,
    protected_tool_call_ids: &rustc_hash::FxHashSet<String>,
) -> (Vec<Message>, usize) {
    tool_groups::fold_early_tool_groups(
        messages,
        keep_recent_groups,
        overflow_dir,
        protected_tool_call_ids,
    )
}

mod persisted;
pub(in crate::ai) use persisted::*;
mod shrink;
pub(in crate::ai) use shrink::*;
mod truncate;
pub(in crate::ai) use truncate::*;
mod mid_turn;
pub(in crate::ai) use mid_turn::*;
mod billable;
pub(in crate::ai) use billable::*;
mod asset_remap;
pub(in crate::ai) use asset_remap::remap_message_for_session_move;

/// When the context char count is at or below this threshold, prefer keeping 3
/// recent user turns.
const KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS: usize = 48_000;

/// The checkpoint body is already written to the session asset; this short
/// marker lets the model relocate that body after compression, so the request
/// projection must retain a locator for each checkpoint path. It may keep only
/// the newest marker for a mutable path or replace old markers with an index
/// holding every exact path; that index is protected by the same rule, and the
/// original markers always stay in canonical history.
pub(in crate::ai) fn is_context_checkpoint_marker(m: &Message) -> bool {
    if m.role != ROLE_INTERNAL_NOTE {
        return false;
    }
    let content = value_to_string(&m.content);
    let content = content.trim_start();
    content.starts_with(CONTEXT_CHECKPOINT_MARKER_PREFIX)
        || content.starts_with(QUERY_MEMORY_INDEX_PREFIX)
}

fn context_checkpoint_path(message: &Message) -> Option<&str> {
    const PREFIX: &str = "[context_checkpoint path=";
    if message.role != ROLE_INTERNAL_NOTE {
        return None;
    }
    let rest = message
        .content
        .as_str()?
        .trim_start()
        .strip_prefix(PREFIX)?;
    let mut possible_ends = rest.match_indices(']').filter_map(|(end, _)| {
        rest[end + 1..]
            .chars()
            .next()
            .is_none_or(char::is_whitespace)
            .then_some(end)
    });
    let end = possible_ends.next()?;
    // The marker format does not escape paths. If the path or summary contains
    // another delimiter-like sequence, retaining both markers is safer than
    // deduplicating distinct durable checkpoints under an ambiguous key.
    if possible_ends.next().is_some() {
        return None;
    }
    let path = rest[..end].trim();
    (!path.is_empty()).then_some(path)
}

/// Keep only the newest marker for each mutable checkpoint path in a request projection.
/// Callers must pass a transient projection, never canonical history.
pub(in crate::ai) fn dedupe_context_checkpoint_markers_for_projection(
    messages: &mut Vec<Message>,
) -> usize {
    let before = messages.len();
    let mut seen = rustc_hash::FxHashSet::default();
    messages.reverse();
    messages.retain(|message| {
        context_checkpoint_path(message).is_none_or(|path| seen.insert(path.to_string()))
    });
    messages.reverse();
    before.saturating_sub(messages.len())
}

pub(in crate::ai) const OVERFLOW_HISTORY_FILENAME: &str = "overflow-history.md";

pub(in crate::ai) const PERSISTED_REASONING_REPLAY_PREFIX: &str =
    "\u{1e}aios:reasoning-content-replay:v1\u{1f}";

fn archive_note_file_path(note: &str) -> Option<&str> {
    if !is_archive_note_text(note) {
        return None;
    }
    note.lines()
        .find_map(|line| archive_file_path_from_line(line.trim()))
        .filter(|path| !path.is_empty())
}

fn build_minimal_archive_file_pointer(file_path: &str) -> String {
    format!("{ARCHIVE_NOTE_PREFIX}\n{ARCHIVE_FILE_PATH_PREFIX}{file_path}\n")
}

/// Inject an archive back-reference after the leading summary; idempotent by
/// archive path so compact and full forms cannot accumulate across rounds.
fn insert_archive_note_if_missing(messages: &mut Vec<Message>, archive_note: String) {
    let archive_path = archive_note_file_path(&archive_note);
    let already_present = messages.iter().any(|message| {
        if !is_archive_note_message(message) {
            return false;
        }
        let existing = value_to_string(&message.content);
        existing == archive_note
            || archive_path.is_some_and(|path| archive_note_file_path(&existing) == Some(path))
    });
    if already_present {
        return;
    }

    let archive_idx = messages.len().min(1);
    messages.insert(
        archive_idx,
        Message {
            role: ROLE_INTERNAL_NOTE.to_string(),
            content: Value::String(archive_note),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
    );
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::ai) enum MutableMessageField {
    Content,
    FileReferenceText(usize),
    Reasoning,
    ToolArguments(usize),
}

impl MutableMessageField {
    fn archive_label(self) -> String {
        match self {
            MutableMessageField::Content => "content".to_string(),
            MutableMessageField::FileReferenceText(index) => format!("content[{index}].text"),
            MutableMessageField::Reasoning => "reasoning_content".to_string(),
            MutableMessageField::ToolArguments(index) => {
                format!("tool_calls[{index}].function.arguments")
            }
        }
    }

    fn original_text(self, message: &Message) -> Option<String> {
        match self {
            MutableMessageField::Content => Some(value_to_string(&message.content)),
            MutableMessageField::FileReferenceText(index) => {
                let part = message.content.as_array()?.get(index)?;
                if part.get("type").and_then(Value::as_str) != Some("reference")
                    || part.get("kind").and_then(Value::as_str) != Some("file")
                {
                    return None;
                }
                part.get("text").and_then(Value::as_str).map(str::to_owned)
            }
            MutableMessageField::Reasoning => message.reasoning_content.clone(),
            MutableMessageField::ToolArguments(index) => message
                .tool_calls
                .as_ref()
                .and_then(|calls| calls.get(index))
                .map(|call| call.function.arguments.clone()),
        }
    }

    /// Replace only the content field validated by `original_text`.
    fn replace_content_text(self, message: &mut Message, text: String) {
        match self {
            Self::Content => message.content = Value::String(text),
            Self::FileReferenceText(index) => message.content[index]["text"] = Value::String(text),
            _ => unreachable!("only content fields have content text"),
        }
    }
}

/// Archive-write policy for [`truncate_mutable_field`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::ai) enum FieldArchivePolicy {
    /// On archive-write failure, still truncate to a preview-only inline stub.
    /// Acceptable for rebuildable assistant/tool fields: losing the full text
    /// costs precision, not the user's instruction.
    BestEffort,
    /// The field is the authoritative copy of a user instruction. Archive it
    /// through the trusted session sink before every truncation, including
    /// re-collapsing marker-prefixed text; never trust a path from its content.
    /// Refuse without mutation when that write fails.
    Required,
}

fn messages_total_chars(messages: &[Message]) -> usize {
    messages.iter().map(message_billable_chars).sum::<usize>()
}

/// Billable chars that a message spends on persisted reasoning replay.
///
/// Compaction must keep replay while its message remains in the projection, so
/// this is fixed protocol overhead rather than reclaimable history content.
/// Deferred plaintext replay is already excluded from `message_billable_counts`.
pub(in crate::ai) fn billed_persisted_reasoning_replay_chars(message: &Message) -> usize {
    let Some(reasoning) = message.reasoning_content.as_deref() else {
        return 0;
    };
    if message.role != "assistant"
        || !is_persisted_reasoning_replay(reasoning)
        || is_deferred_plaintext_reasoning(reasoning)
    {
        return 0;
    }
    BillableCounts::text(reasoning).chars()
}

pub(in crate::ai) fn messages_billed_persisted_reasoning_replay_chars(
    messages: &[Message],
) -> usize {
    messages
        .iter()
        .map(billed_persisted_reasoning_replay_chars)
        .sum()
}

/// Billable chars that remain in the history budget after removing the
/// untrimmable persisted reasoning replay overhead.
pub(in crate::ai) fn message_history_budget_chars(message: &Message) -> usize {
    message_billable_chars(message).saturating_sub(billed_persisted_reasoning_replay_chars(message))
}

pub(in crate::ai) fn messages_history_budget_chars(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(message_history_budget_chars)
        .sum::<usize>()
}

/// Which char account a size decision uses.
///
/// `Payload` counts every billable field, including persisted reasoning replay,
/// for request-window accounting. `History` counts only editable history chars;
/// compaction must keep replay intact while its message remains, so replay is a
/// fixed protocol overhead rather than a folding budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::ai) enum CharBudget {
    Payload,
    History,
}

impl CharBudget {
    pub(in crate::ai) fn message_chars(self, message: &Message) -> usize {
        match self {
            Self::Payload => message_billable_chars(message),
            Self::History => message_history_budget_chars(message),
        }
    }

    pub(in crate::ai) fn messages_chars(self, messages: &[Message]) -> usize {
        match self {
            Self::Payload => messages_total_chars(messages),
            Self::History => messages_history_budget_chars(messages),
        }
    }
}

fn protected_tool_result_message(
    message: &Message,
    protected_tool_call_ids: &rustc_hash::FxHashSet<String>,
) -> bool {
    message.role == "tool"
        && message
            .tool_call_id
            .as_ref()
            .is_some_and(|id| protected_tool_call_ids.contains(id))
}

fn protected_tool_context_message(
    message: &Message,
    protected_tool_call_ids: &rustc_hash::FxHashSet<String>,
) -> bool {
    protected_tool_result_message(message, protected_tool_call_ids)
        || message.tool_calls.as_ref().is_some_and(|calls| {
            calls
                .iter()
                .any(|call| protected_tool_call_ids.contains(&call.id))
        })
}

/// Content size for char budgets, measured in Unicode scalars rather than bytes.
/// Image parts use [`IMAGE_BUDGET_CHARS`] so base64 length does not dominate
/// the budget.
fn value_len_chars(v: &Value) -> usize {
    value_billable_counts(v).chars()
}

fn value_billable_counts(v: &Value) -> BillableCounts {
    if let Some(s) = v.as_str() {
        if is_inline_image_data_url(s) {
            return BillableCounts::IMAGE;
        }
        return BillableCounts::text(s);
    }
    if let Some(arr) = v.as_array() {
        return arr.iter().map(content_part_budget_counts).sum();
    }
    BillableCounts::text(&v.to_string())
}

/// "Billed char count" of a single message entering a model request — the single
/// authoritative measure.
///
/// Combine content, serialized tool calls, and reasoning. Deferred historical
/// reasoning is charged only after it is decoded for an eligible request.
/// Images use the nominal [`IMAGE_BUDGET_CHARS`] cost.
pub(in crate::ai) fn message_billable_chars(m: &Message) -> usize {
    message_billable_counts(m).chars()
}

/// Script mix of exactly the fields `message_billable_chars` bills; the prompt
/// token estimate projects the same counts via [`BillableCounts::tokens`].
pub(in crate::ai) fn message_billable_counts(m: &Message) -> BillableCounts {
    // Request normalization replays a real user's reminder into content before
    // clearing every runtime-only origin sidecar. Bill that projected content,
    // not the persisted metadata envelope.
    let replayed_content =
        request_reminder(m).map(|reminder| prepend_request_reminder(m.content.clone(), reminder));
    let content_value = replayed_content.as_ref().unwrap_or(&m.content);
    let mut content = value_billable_counts(content_value);
    if is_system_like_role(&m.role)
        && let Some(sources) = content_value
            .as_str()
            .and_then(render_incremental_summary_sources)
    {
        content += BillableCounts::text(&sources);
    }
    let tool_calls = m
        .tool_calls
        .as_deref()
        .map(tool_calls_billable_counts)
        .unwrap_or_default();
    let reasoning = m
        .reasoning_content
        .as_deref()
        .filter(|_| !has_runtime_message_metadata(m))
        .filter(|reasoning| m.role != "assistant" || !is_deferred_plaintext_reasoning(reasoning))
        .map(BillableCounts::text)
        .unwrap_or_default();
    content + tool_calls + reasoning
}

/// Counts of the compact JSON encoding of `tool_calls`, without materializing
/// the encoded string. `chars()` is identical to
/// `serde_json::to_string(calls).chars().count()` by construction: struct
/// field order follows the `ToolCall`/`FunctionCall` declarations (`id`,
/// `type`, `function.name`, `function.arguments`), and string bodies use the
/// same escaping as serde_json's compact formatter (see
/// [`BillableCounts::json_string`]). Avoids a potentially large transient
/// allocation per message on every request projection rebuild (`apply_patch`
/// arguments can be a whole patch).
fn tool_calls_billable_counts(calls: &[crate::ai::types::ToolCall]) -> BillableCounts {
    if calls.is_empty() {
        return BillableCounts::ascii(2); // `[]`
    }
    let mut punctuation = 2 + calls.len() - 1; // brackets + inter-item commas
    let mut counts = BillableCounts::default();
    for call in calls {
        // `{"id":X,"type":Y,"function":{"name":Z,"arguments":W}}`
        punctuation += "{\"id\":".len()
            + ",\"type\":".len()
            + ",\"function\":{\"name\":".len()
            + ",\"arguments\":".len()
            + "}}".len();
        counts += BillableCounts::json_string(&call.id);
        counts += BillableCounts::json_string(&call.tool_type);
        counts += BillableCounts::json_string(&call.function.name);
        counts += BillableCounts::json_string(&call.function.arguments);
    }
    counts + BillableCounts::ascii(punctuation)
}

pub(in crate::ai) fn value_to_string(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    // Multimodal messages (JSON arrays): extract only the text parts and discard
    // image base64 data, avoiding feeding huge base64 content to the model or
    // showing it to the user when generating summaries/titles.
    if let Some(arr) = v.as_array() {
        let mut text_parts = Vec::new();
        let mut has_image = false;
        for item in arr {
            if let Some(obj) = item.as_object() {
                let item_type = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match item_type {
                    "text" => {
                        if let Some(t) = obj.get("text").and_then(|t| t.as_str()) {
                            let trimmed = t.trim();
                            if !trimmed.is_empty() {
                                text_parts.push(trimmed.to_string());
                            }
                        }
                    }
                    // The persisted reference form (build_reference_content)
                    // counts as an image too, so image-only messages still
                    // summarize to "[图片]" instead of leaking the file path.
                    "image_url" => has_image = true,
                    "reference" if obj.get("kind").and_then(|k| k.as_str()) == Some("image") => {
                        has_image = true;
                    }
                    // Persisted text-file/PDF references render as a marker
                    // (name only, never the raw path/content) so /history and
                    // summaries show the attachment boundary instead of leaking
                    // file contents.
                    "reference" if obj.get("kind").and_then(|k| k.as_str()) == Some("file") => {
                        let name = obj.get("name").and_then(|n| n.as_str()).unwrap_or("file");
                        text_parts.push(format!("[Attached file: {name}]"));
                    }
                    "reference" if obj.get("kind").and_then(|k| k.as_str()) == Some("message") => {
                        text_parts.push(crate::ai::history::reply_reference::marker(item));
                    }
                    "reference" if obj.get("kind").and_then(|k| k.as_str()) == Some("skill") => {
                        let name = obj.get("name").and_then(|n| n.as_str()).unwrap_or("skill");
                        text_parts.push(format!("[Skill: {name}]"));
                    }
                    "reference" if tool_overflow::is_preserved_image_payload_pointer_part(item) => {
                        text_parts.push("[Runtime-archived image attachment]".to_string());
                    }
                    // Any other/future reference kind renders as a marker so
                    // summaries never leak raw JSON and new kinds are not
                    // silently dropped from /history or summary text.
                    "reference" => {
                        let kind = obj
                            .get("kind")
                            .and_then(|k| k.as_str())
                            .unwrap_or("reference");
                        let name = obj
                            .get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("attachment");
                        text_parts.push(format!("[{kind}: {name}]"));
                    }
                    _ => {}
                }
            }
        }
        if text_parts.is_empty() && has_image {
            return "[图片]".to_string();
        }
        return text_parts.join(" ");
    }
    v.to_string()
}

fn normalize_whitespace(s: &str) -> String {
    let mut out = String::new();
    let mut in_ws = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out.trim().to_string()
}

fn is_summary_message(message: &Message) -> bool {
    if !is_system_like_role(&message.role) {
        return false;
    }
    is_summary_note_text(&value_to_string(&message.content))
}

/// Retention window over recent tool groups. Count assistant/tool batches as
/// indivisible units so a parallel batch cannot be split by a message-count
/// cutoff.
pub(in crate::ai) const KEEP_RECENT_TOOL_GROUPS: usize = 4;

/// Window sequence for progressive folding: tightens stepwise from
/// [`KEEP_RECENT_TOOL_GROUPS`] down to [`MIN_KEEP_RECENT_TOOL_GROUPS`], widening
/// what may be folded but never reaching 0. Both progressive paths
/// ([`fold_noncompressible_tool_groups_to_fit`] and mid-turn summarization's
/// Path B+C) share one sequence so the minimum-protection policy has a single
/// source of truth.
fn progressive_fold_windows() -> Vec<usize> {
    let mut windows = Vec::new();
    let mut keep = KEEP_RECENT_TOOL_GROUPS;
    loop {
        windows.push(keep);
        if keep <= MIN_KEEP_RECENT_TOOL_GROUPS {
            break;
        }
        keep = (keep / 2).max(MIN_KEEP_RECENT_TOOL_GROUPS);
    }
    windows
}

/// Detect image parts only in multimodal content arrays. A part counts if its
/// type is `image_url` or it carries an `image_url` field; plain text mentioning
/// an image data URL is not an attachment.
fn message_contains_image(content: &Value) -> bool {
    let Some(arr) = content.as_array() else {
        return false;
    };
    arr.iter().any(|item| {
        item.get("type").and_then(|v| v.as_str()) == Some("image_url")
            || item.get("image_url").is_some()
    })
}

#[cfg(test)]
use dedup::dedup_overlapping_read_file_results;
use dedup::{dedup_adjacent, dedup_repeated_tool_results, keep_only_recent_reasoning_content};
pub(in crate::ai) use overflow_sink::archive_messages_to_overflow;
pub(in crate::ai) use overflow_sink::compressed_tool_evidence_exceeds_inline_budget;
use overflow_sink::{
    OverflowSink, PlannedArchiveWrite, archive_internal_notes_deduplicated,
    archive_truncated_field_to_overflow, build_overflow_placeholder, content_sha256_hex,
    insert_internal_note_archive_note_if_needed, insert_overflow_archive_note_if_exists,
    trim_compressed_tool_evidence_to_inline_budget, trim_compressed_tool_evidence_with_status,
    trim_incremental_summary_notes_to_inline_budget, trim_incremental_summary_notes_with_status,
};

#[cfg(test)]
mod coalesce_summary_notes_tests;
#[cfg(test)]
mod cpu_profile_tests;
#[cfg(test)]
mod dedup_adjacent_tests;
#[cfg(test)]
mod drop_trim_differential_tests;
#[cfg(test)]
mod fold_early_tool_groups_tests;
#[cfg(test)]
mod overflow_sink_dedup_tests;
#[cfg(test)]
mod overflow_stub_merge_tests;
#[cfg(test)]
mod shrink_successful_write_arguments_tests;
#[cfg(test)]
mod side_note_input_tests;
#[cfg(test)]
mod tail_window_tests;
#[cfg(test)]
mod tool_overflow_tests;
#[cfg(test)]
mod tool_calls_billable_tests {
    use super::{BillableCounts, tool_calls_billable_counts};
    use crate::ai::types::{FunctionCall, ToolCall};

    fn call(id: &str, tool_type: &str, name: &str, arguments: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            tool_type: tool_type.to_string(),
            function: FunctionCall {
                name: name.to_string(),
                arguments: arguments.to_string(),
            },
        }
    }

    fn assert_parity(calls: &[ToolCall]) {
        let encoded = serde_json::to_string(calls).expect("tool calls must serialize");
        let counts = tool_calls_billable_counts(calls);
        assert_eq!(counts.chars(), encoded.chars().count());
        // Escape sequences are ASCII, so the script mix of the encoded text
        // matches exactly and both projections agree with serde.
        assert_eq!(counts, BillableCounts::text(&encoded));
    }

    #[test]
    fn tool_calls_char_len_matches_serde_json() {
        assert_parity(&[]);
        assert_parity(&[call("1", "function", "read_file", "{}")]);
        assert_parity(&[
            call("a\"b\\c", "function", "apply_patch", "{\"p\":1}"),
            call("2", "function", "run", "line\nbreak\u{1}中文🙂"),
        ]);
    }

    #[test]
    fn token_weights_split_ascii_and_non_ascii_scalars() {
        assert_eq!(
            BillableCounts::text("ab中🙂").chars(),
            "ab中🙂".chars().count()
        );
        assert_eq!(BillableCounts::text("abc").tokens(), 1);
        assert_eq!(BillableCounts::text("中文🙂").tokens(), 3);
        assert_eq!(BillableCounts::IMAGE.tokens(), 512);
        assert_eq!(BillableCounts::IMAGE.chars(), 1_024);
    }
}

#[cfg(test)]
mod message_billable_tests {
    use super::{BillableCounts, message_billable_counts};
    use crate::ai::history::types::{FOLDED_TOOL_ORIGIN, Message, ROLE_INTERNAL_NOTE};
    use crate::ai::history::{
        attach_request_reminder, clear_runtime_message_metadata, runtime_derived_assistant_message,
        runtime_synthetic_user_message,
    };
    use serde_json::Value;

    fn assert_matches_cleared_metadata(message: Message) {
        let mut projected = message.clone();
        clear_runtime_message_metadata(&mut projected);
        assert_eq!(
            message_billable_counts(&message),
            message_billable_counts(&projected),
            "persisted runtime metadata must have the same cost as its request projection"
        );
        assert!(projected.reasoning_content.is_none());
        assert!(message.reasoning_content.is_some());
    }

    #[test]
    fn runtime_metadata_is_excluded_but_replayed_reminders_are_billed() {
        let mut folded = Message::text(ROLE_INTERNAL_NOTE, "compressed evidence");
        folded.reasoning_content = Some(format!("{FOLDED_TOOL_ORIGIN}{}", "x".repeat(4_096)));
        assert_matches_cleared_metadata(folded);
        assert_matches_cleared_metadata(runtime_derived_assistant_message(Value::String(
            "derived context".into(),
        )));
        assert_matches_cleared_metadata(runtime_synthetic_user_message(Value::String(
            "synthetic input".into(),
        )));

        let mut user = Message::text("user", "question");
        attach_request_reminder(
            &mut user,
            "<system-reminder>current facts</system-reminder>",
        );
        assert_matches_cleared_metadata(user);

        let mut model_answer = Message::text("assistant", "answer");
        model_answer.reasoning_content = Some("model reasoning".into());
        assert_eq!(
            message_billable_counts(&model_answer),
            BillableCounts::text("answer") + BillableCounts::text("model reasoning"),
            "actual model reasoning remains billable"
        );
    }
}
#[cfg(test)]
mod truncate_last_real_user_message_tests;
