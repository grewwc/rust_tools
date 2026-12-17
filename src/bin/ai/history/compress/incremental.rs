//! Source-bound summary increments. Prior summaries are never summary-model input.
//!
//! Source hashes bind bytes, not truth: every entry remains derived and unverified.
//! Existing summaries stay separate: records are never merged into one claim set,
//! and the ordinary shrinker cannot reclaim them because the registered summary
//! prefix keeps them inside the protected leading run. The inline window is capped
//! instead, with older records archived verbatim before they leave the projection
//! (`overflow_sink::trim_incremental_summary_notes_to_inline_budget`).

use std::cmp::Reverse;
use std::fmt::Write;

use super::summary_input::{
    LATEST_USER_EXCERPT_MAX_CHARS, SUMMARY_TRANSCRIPT_MAX_CHARS, build_summary_history_input,
    latest_real_user_excerpt,
};
use super::tool_overflow::stub_archive_display_path;
use super::*;
use crate::ai::history::HistoryMessageSummarizer;

pub(super) const INCREMENTAL_SUMMARY_PREFIX: &str = "[incremental-memory-v1]";
/// Session-asset directory holding the raw records behind summary increments.
/// Exported so overflow search (`tools/overflow_search.rs`) can keep those
/// originals searchable; a rename here must not silently hide the directory.
pub(in crate::ai) const SOURCE_DIR: &str = "summary-sources";

pub(in crate::ai) fn is_incremental_summary(message: &Message) -> bool {
    is_system_like_role(&message.role)
        && value_to_string(&message.content)
            .trim_start()
            .starts_with(INCREMENTAL_SUMMARY_PREFIX)
}

/// Filter before lossy preparation and sampling. Keep message identities and tool
/// pairs; memory and procedural notes are not fresh evidence for another summary.
pub(super) fn summary_delta_messages(messages: &[Message]) -> Vec<Message> {
    messages
        .iter()
        .filter(|message| is_summary_delta_message(message))
        .cloned()
        .collect()
}

fn is_summary_delta_message(message: &Message) -> bool {
    !is_summary_message(message)
        && (!is_system_like_role(&message.role) || is_compressed_tool_evidence_note(message))
        && !is_context_checkpoint_marker(message)
}

#[derive(Clone, Copy)]
struct SummaryRequestCoverage {
    max_request_chars: usize,
    source_messages: usize,
}

/// A pure candidate: considering a summary does not create a source archive.
pub(super) struct IncrementalSummaryPlan {
    message: Message,
    archive: PlannedArchiveWrite,
    #[cfg(test)]
    archive_path: PathBuf,
}

impl IncrementalSummaryPlan {
    pub(super) fn message(&self) -> &Message {
        &self.message
    }

    pub(super) fn commit(&self) -> bool {
        self.archive.commit()
    }
}

/// Model headings are organizational labels, never verification claims. Legacy
/// output remains unverified context rather than being discarded by a strict parser.
fn section_kind(line: &str) -> Option<&'static str> {
    match line
        .trim()
        .trim_start_matches('#')
        .trim()
        .trim_end_matches(':')
    {
        "Main request" | "Goals" => Some("goals"),
        "Constraints" => Some("constraints"),
        "User decisions" | "Decisions" => Some("decisions"),
        "Verified facts and sources" | "Observations to recheck" => Some("observations"),
        "Unverified assistant judgments" => Some("conclusions"),
        "Conflicts and unknowns" | "Open questions" | "Pending tasks" => Some("open_questions"),
        "Superseded conclusions" => Some("superseded_conclusions"),
        "Current work" => Some("context"),
        _ => None,
    }
}

fn memory_entries(draft: &str) -> Vec<Value> {
    let mut sections: Vec<(&str, String)> = Vec::new();
    let mut kind = "context";
    let mut body = String::new();
    for line in draft.lines() {
        if let Some(next) = section_kind(line) {
            if !body.trim().is_empty() {
                sections.push((kind, std::mem::take(&mut body)));
            }
            kind = next;
        } else {
            if !body.is_empty() {
                body.push('\n');
            }
            body.push_str(line);
        }
    }
    if !body.trim().is_empty() {
        sections.push((kind, body));
    }
    sections
        .into_iter()
        .filter(|(_, body)| !matches!(body.trim(), "- none" | "none"))
        .map(|(kind, body)| {
            serde_json::json!({
                "kind": kind,
                "status": "derived_unverified",
                "text": body.trim(),
            })
        })
        .collect()
}

/// Match original text fields without joining parts or rendering attachment markers.
/// Return the archive row and an anchor only for a partial entry match.
fn locate_entry_source<'a>(
    text: &'a str,
    sources: &[(usize, &Message)],
) -> Option<(usize, Option<&'a str>)> {
    const MIN_ANCHOR_CHARS: usize = 16;
    const MAX_ANCHOR_CANDIDATES: usize = 5;

    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let unique_line = |anchor: &str| {
        let mut matches = sources.iter().filter_map(|&(index, message)| {
            let matched = match &message.content {
                Value::String(text) => text.contains(anchor),
                Value::Array(parts) => parts.iter().any(|part| {
                    part["type"] == "text"
                        && part["text"]
                            .as_str()
                            .is_some_and(|text| text.contains(anchor))
                }),
                _ => false,
            };
            matched.then_some(index + 1)
        });
        let line = matches.next()?;
        matches.next().is_none().then_some(line)
    };
    if let Some(line) = unique_line(text) {
        return Some((line, None));
    }

    let normalized_lines = text.lines().map(|line| {
        let trimmed = line.trim_start();
        trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .map_or(line, str::trim_start)
    });
    let normalized = normalized_lines.clone().collect::<Vec<_>>().join("\n");
    let normalized = normalized.trim();
    if normalized != text
        && !normalized.is_empty()
        && let Some(line) = unique_line(normalized)
    {
        return Some((line, None));
    }

    let mut candidates: Vec<_> = normalized_lines
        .map(str::trim)
        .map(|line| (line, line.chars().count()))
        .filter(|&(line, chars)| line != normalized && chars >= MIN_ANCHOR_CHARS)
        .collect();
    // Stable sorting keeps the draft's order when lines have equal lengths.
    candidates.sort_by_key(|&(_, chars)| Reverse(chars));
    candidates
        .into_iter()
        .take(MAX_ANCHOR_CANDIDATES)
        .find_map(|(anchor, _)| unique_line(anchor).map(|line| (line, Some(anchor))))
}

fn bind_entry_sources(
    entries: &[Value],
    messages: &[Message],
    archive_file_path: &str,
) -> Vec<Value> {
    // Enumerate before filtering so each locator addresses the actual JSONL row.
    let sources: Vec<_> = messages
        .iter()
        .enumerate()
        .filter(|(_, message)| is_summary_delta_message(message))
        .collect();
    let mut entries = entries.to_vec();
    for entry in &mut entries {
        let found = entry["text"]
            .as_str()
            .and_then(|text| locate_entry_source(text, &sources));
        if let Some((line, anchor)) = found {
            let mut source_ref = serde_json::json!({
                "archive_file_path": archive_file_path,
                "line": line,
            });
            let coverage = if let Some(anchor) = anchor {
                source_ref["anchor"] = anchor.into();
                "anchor_fragment"
            } else {
                "verbatim_fragment"
            };
            entry["source_ref"] = source_ref;
            entry["coverage"] = coverage.into();
        } else {
            entry["coverage"] = "unlocated".into();
        }
    }
    entries
}

fn render_entry_sources(entries: &[Value]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut rendered = String::from("\nEntry sources in order");
    for (index, entry) in entries.iter().enumerate() {
        let _ = write!(rendered, "\n[{}] ↳ source: ", index + 1);
        let source = &entry["source_ref"];
        let path = &source["archive_file_path"];
        if path.as_str().is_some_and(|path| !path.is_empty())
            && let Some(line) = source["line"].as_u64().filter(|&line| line > 0)
        {
            let _ = write!(rendered, "read_file({path}, offset={line}, limit=1)");
            if entry["coverage"] == "anchor_fragment" {
                rendered.push_str(" (fragment; read the source line before relying on it)");
            }
        } else {
            rendered
                .push_str("not pinned (derived paraphrase; recover from session before acting)");
        }
    }
    rendered
}

/// Keep the persisted JSON intact and render its locators in entry order for requests.
pub(in crate::ai) fn render_incremental_summary_sources(text: &str) -> Option<String> {
    let body = text.trim_start().strip_prefix(INCREMENTAL_SUMMARY_PREFIX)?;
    let record: Value = serde_json::from_str(body).ok()?;
    Some(render_entry_sources(record.get("entries")?.as_array()?))
}

/// Carry only the runtime quotation, never a draft's claimed corrections. The
/// original source remains attached when a tool-only increment outlives its
/// predecessor. Callers must include prior increments in the planning input.
/// A newest legacy/malformed record means unknown, not permission to revive an
/// older user input whose supersession history is no longer available inline.
fn latest_user_input(messages: &[Message], source: &Value) -> Value {
    if let Some((index, mut excerpt)) = latest_real_user_excerpt(messages) {
        let mut source = source.clone();
        source["start_line"] = (index + 1).into();
        source["end_line"] = (index + 1).into();
        excerpt["source"] = source;
        return excerpt;
    }
    // A newer archived input is a supersession barrier even when its words are
    // not inline. Recover its original separately; never revive an older quote.
    if super::summary_input::latest_user_content_index(messages).is_some() {
        return Value::Null;
    }
    let inherited = || {
        let previous = messages
            .iter()
            .rev()
            .find(|message| is_incremental_summary(message))?;
        let text = previous.content.as_str()?.trim_start();
        let record: Value =
            serde_json::from_str(text.strip_prefix(INCREMENTAL_SUMMARY_PREFIX)?.trim()).ok()?;
        if record["schema"] != 1 || record["provenance"] != "assistant_derived_unverified" {
            return None;
        }
        let excerpt = record.get("latest_user_input")?;
        let text = excerpt.get("text")?.as_str()?;
        let start = excerpt.get("start_char")?.as_u64()?;
        let end = excerpt.get("end_char")?.as_u64()?;
        let partial = excerpt.get("partial")?.as_bool()?;
        let binding = excerpt.get("source")?;
        let line = binding.get("start_line")?.as_u64()?;
        let digest = binding.get("sha256")?.as_str()?;
        if excerpt["provenance"] != "user_authored_unverified"
            || excerpt["semantics"] != "unknown_not_extracted"
            || excerpt["coverage"] != "latest_real_user_text_only"
            || excerpt["text_projection"] != "string_or_newline_joined_text_parts"
            // Older records could quote spill-pointer text as authored input.
            // Only carry quotations produced after the pointer-origin check.
            || excerpt["text_origin"] != "inline_user_content_v1"
            || super::tool_overflow::is_preserved_user_or_image_stub(text.trim_start())
            || text.chars().count() > LATEST_USER_EXCERPT_MAX_CHARS
            || end.checked_sub(start)? != text.chars().count() as u64
            || (start > 0 && !partial)
            || line == 0
            || binding.get("end_line")?.as_u64()? != line
            || binding["encoding"] != "one_raw_message_json_per_line"
            || binding.get("archive_file_path")?.as_str()?.is_empty()
            || digest.len() != 64
            || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return None;
        }
        Some(excerpt.clone())
    };
    inherited().unwrap_or(Value::Null)
}

/// Bind the removed projection span, including tool metadata and old pointers.
/// The model supplies text only, never source IDs, verification flags, or trusted
/// supersession edges. A batch source is a read-back locator, not sentence proof.
pub(super) fn plan_incremental_summary(
    messages: &[Message],
    draft: &str,
    max_chars: usize,
    overflow_dir: Option<&Path>,
) -> Option<IncrementalSummaryPlan> {
    let entries = memory_entries(draft);
    plan_incremental_summary_entries(messages, &entries, max_chars, overflow_dir, None, &[])
}

fn plan_incremental_summary_entries(
    messages: &[Message],
    entries: &[Value],
    max_chars: usize,
    overflow_dir: Option<&Path>,
    request_coverage: Option<SummaryRequestCoverage>,
    prior_messages: &[Message],
) -> Option<IncrementalSummaryPlan> {
    plan_incremental_summary_entries_with_retained_user_boundary(
        messages,
        entries,
        max_chars,
        overflow_dir,
        request_coverage,
        prior_messages,
        false,
    )
}

fn plan_incremental_summary_entries_with_retained_user_boundary(
    messages: &[Message],
    entries: &[Value],
    max_chars: usize,
    overflow_dir: Option<&Path>,
    request_coverage: Option<SummaryRequestCoverage>,
    prior_messages: &[Message],
    retained_user_outside_source: bool,
) -> Option<IncrementalSummaryPlan> {
    let root = overflow_dir?;
    if messages.is_empty() || max_chars == 0 {
        return None;
    }
    let mut archive_bytes = Vec::new();
    for message in messages {
        serde_json::to_writer(&mut archive_bytes, message).ok()?;
        archive_bytes.push(b'\n');
    }
    // Compact JSON is UTF-8. Move the buffer into the writer without copying
    // either each serialized message or the complete source span.
    let archive_bytes = String::from_utf8(archive_bytes).ok()?;
    let digest = content_sha256_hex(archive_bytes.as_bytes());
    // The file name carries only the leading 24 hex chars (96 bits); the
    // record below keeps the full digest in `sha256` for verification, and no
    // reader reconstructs the path from it.
    let archive_path = root
        .join(SOURCE_DIR)
        .join(format!("{}.jsonl", &digest[..24]));
    let archive_file_path = stub_archive_display_path(&archive_path);
    let source = serde_json::json!({
        "archive_file_path": archive_file_path,
        "sha256": digest,
        // Message projections do not carry per-message model provenance. Never
        // substitute the active summarizer's model for an unknown source model.
        "source_model": Value::Null,
        "start_line": 1,
        "end_line": messages.len(),
        "encoding": "one_raw_message_json_per_line",
    });
    // Leading increments may be outside the removed span. They supply only
    // an already-bound quotation, never fresh summarizer input or source bytes.
    let latest_user_input = if retained_user_outside_source {
        Value::Null
    } else {
        if super::summary_input::latest_user_content_index(messages).is_none()
            && !messages.iter().any(is_incremental_summary)
        {
            latest_user_input(prior_messages, &source)
        } else {
            latest_user_input(messages, &source)
        }
    };
    let mut entries = bind_entry_sources(entries, messages, &archive_file_path);
    // Source-only entries come from serialized runtime metadata, independent
    // of the summarizer's wording or its choice to mention the tool result.
    let session_calls = crate::ai::history::session_snapshot::SessionSnapshotCalls::new(messages);
    for (index, message) in messages.iter().enumerate() {
        for source_line in
            super::summary_input::session_snapshot_source_lines(message, &session_calls)
        {
            entries.push(serde_json::json!({
                "kind": "context",
                "status": "derived_unverified",
                "text": source_line,
                "coverage": "projection_locator",
                "source_ref": {"archive_file_path": archive_file_path, "line": index + 1},
            }));
        }
    }
    if entries.is_empty() {
        return None;
    }
    let render = |selected: &[Value]| {
        let omitted_entries = selected.len() < entries.len();
        // Section boundaries do not establish semantic independence. An omitted
        // entry may contain a retained judgment's prerequisite or correction, so
        // partial records are recovery leads until their source is rechecked.
        // Even an intact draft does not prove that the model retained all premises.
        let reuse_guard = if omitted_entries || request_coverage.is_some() {
            "partial_draft_recover_source_before_using_judgments"
        } else {
            "check_prerequisites_before_using_judgments"
        };
        let mut record = serde_json::json!({
            "schema": 1,
            "provenance": "assistant_derived_unverified",
            "source_scope": "compression_input_projection_not_claim_verification",
            "latest_user_input": latest_user_input,
            "entries": selected,
            "omitted_entries": omitted_entries,
            "reuse_guard": reuse_guard,
            "interpretation": "Chronological increments, not a consolidated fact set. Recheck sources and prerequisites. Conflicting newer entries do not verify or silently erase old claims; superseded_conclusions are candidates, not authoritative invalidations.",
        });
        if let Some(coverage) = request_coverage {
            record["summary_input"] = serde_json::json!({
                "max_request_chars": coverage.max_request_chars,
                "requests": 1,
                "selection": "bounded_priority_sample",
                "source_messages": coverage.source_messages,
            });
        }
        if retained_user_outside_source {
            record["latest_user_boundary"] = serde_json::json!({
                "provenance": "runtime_retention_policy",
                "coverage": "newer_user_input_retained_verbatim_outside_summary_source",
                "inherit_older_input": false,
            });
        }
        // Put the locator first, on its own line, so later display truncation of
        // the body does not preferentially remove the provenance back-reference.
        let body = serde_json::to_string(&record).ok()?;
        Some(format!(
            "{INCREMENTAL_SUMMARY_PREFIX}\n{{\"source\":{source},\n{}",
            &body[1..]
        ))
    };
    let fits = |selected: &[Value]| {
        let record = render(selected)?;
        let sources = render_entry_sources(selected);
        Some(record.chars().count() + sources.chars().count() <= max_chars)
    };
    // Never truncate the locator, raw quotation, reuse guard, or entry conditions.
    // If no complete entry fits, refuse the candidate and retain source messages.
    if !fits(&[])? {
        return None;
    }
    let mut selected = Vec::new();
    // Keep the opening complete entry before filling the remaining window from
    // recent segments. A long rebuild must not preferentially evict its start,
    // and the synchronous fallback owes the initial goal the same guarantee.
    let preserve_start = fits(&entries[..1])?;
    if request_coverage.is_some() && !preserve_start {
        return None;
    }
    let remaining = if preserve_start {
        selected.push(entries[0].clone());
        &entries[1..]
    } else {
        &entries
    };
    for entry in remaining.iter().rev() {
        let mut candidate = selected.clone();
        candidate.insert(usize::from(preserve_start), entry.clone());
        if fits(&candidate)? {
            selected = candidate;
        }
    }
    if selected.is_empty() {
        return None;
    }
    let content = render(&selected)?;
    Some(IncrementalSummaryPlan {
        message: Message {
            role: ROLE_INTERNAL_NOTE.to_string(),
            content: Value::String(content),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        },
        #[cfg(test)]
        archive_path: archive_path.clone(),
        archive: PlannedArchiveWrite::new(archive_path, archive_bytes),
    })
}

pub(super) async fn plan_incremental_summary_with_summarizer(
    summarizer: &(impl HistoryMessageSummarizer + ?Sized),
    messages: &[Message],
    max_chars: usize,
    overflow_dir: Option<&Path>,
) -> Option<IncrementalSummaryPlan> {
    plan_incremental_summary_with_prior_summarizer(
        summarizer,
        messages,
        max_chars,
        overflow_dir,
        &[],
    )
    .await
}

pub(super) async fn plan_incremental_summary_with_prior_summarizer(
    summarizer: &(impl HistoryMessageSummarizer + ?Sized),
    messages: &[Message],
    max_chars: usize,
    overflow_dir: Option<&Path>,
    prior_messages: &[Message],
) -> Option<IncrementalSummaryPlan> {
    plan_incremental_summary_with_prior_summarizer_and_retained_user_boundary(
        summarizer,
        messages,
        max_chars,
        overflow_dir,
        prior_messages,
        false,
    )
    .await
}

pub(super) async fn plan_incremental_summary_with_prior_summarizer_and_retained_user_boundary(
    summarizer: &(impl HistoryMessageSummarizer + ?Sized),
    messages: &[Message],
    max_chars: usize,
    overflow_dir: Option<&Path>,
    prior_messages: &[Message],
    retained_user_outside_source: bool,
) -> Option<IncrementalSummaryPlan> {
    if max_chars == 0 || overflow_dir.is_none() {
        return None;
    }
    let mut fresh = summary_delta_messages(messages);
    if fresh.is_empty() {
        return None;
    }
    prepare_persisted_summary_messages(&mut fresh);
    let max_request_chars = SUMMARY_TRANSCRIPT_MAX_CHARS;
    let request_input = build_summary_history_input(&fresh, max_request_chars);
    if request_input.is_empty() {
        return None;
    }
    // One automatic compression attempt is one bounded auxiliary request.
    // The request renderer samples the entire prepared source within the same
    // bound; never turn an oversized history into a serial model-call loop.
    let draft = build_persisted_summary_text_with_app(summarizer, &fresh, max_chars).await?;
    let entries = memory_entries(&draft);
    if entries.is_empty() {
        return None;
    }
    let coverage = SummaryRequestCoverage {
        max_request_chars,
        source_messages: fresh.len(),
    };
    plan_incremental_summary_entries_with_retained_user_boundary(
        messages,
        &entries,
        max_chars,
        overflow_dir,
        Some(coverage),
        prior_messages,
        retained_user_outside_source,
    )
}

/// The synchronous projection uses the same transaction without a model call.
/// Callers without an archive sink cannot adopt a new lossy summary.
pub(super) fn plan_incremental_summary_without_app(
    messages: &[Message],
    max_chars: usize,
    overflow_dir: Option<&Path>,
) -> Option<IncrementalSummaryPlan> {
    let fresh = summary_delta_messages(messages);
    if fresh.is_empty() || overflow_dir.is_none() {
        return None;
    }
    // Record provenance and source-locator metadata consume part of the inline
    // budget before any entry is added. If the full draft yields no bindable
    // entry, compact the draft and retry so the planner can still produce a
    // source-bound increment instead of falling back to a contentless pointer.
    let mut draft_budget = max_chars.saturating_sub(1_200);
    loop {
        let draft = build_persisted_summary_text(&fresh, draft_budget);
        if let Some(plan) = plan_incremental_summary(messages, &draft, max_chars, overflow_dir) {
            return Some(plan);
        }
        let next_budget = draft_budget / 2;
        if next_budget >= draft_budget || next_budget < 160 {
            return None;
        }
        draft_budget = next_budget;
    }
}

#[cfg(test)]
#[path = "incremental_archive_buffer_tests.rs"]
mod archive_buffer_tests;

#[cfg(test)]
#[path = "incremental_segmentation_tests.rs"]
mod segmentation_tests;

#[cfg(test)]
#[path = "correction_state_tests.rs"]
mod correction_state_tests;

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "incremental-memory-{}",
                uuid::Uuid::new_v4().simple()
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn msg(role: &str, text: &str) -> Message {
        Message {
            role: role.to_string(),
            content: Value::String(text.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn incremental_memory_repeated_compression_keeps_prior_bytes_and_only_new_input() {
        let dir = TestDir::new();
        let old = vec![msg("user", "Use implementation A")];
        let first =
            plan_incremental_summary(&old, "Decisions:\n- A", 4_000, Some(dir.path())).unwrap();
        assert!(first.commit());
        let prior = first.message().clone();
        let input = vec![prior.clone(), msg("user", "Replace A with B")];
        assert_eq!(summary_delta_messages(&input), vec![input[1].clone()]);
        let second = plan_incremental_summary(
            &input,
            "Decisions:\n- B\nSuperseded conclusions:\n- Earlier A is withdrawn by the user",
            4_000,
            Some(dir.path()),
        )
        .unwrap();
        assert!(second.commit());
        let combined =
            coalesce_accumulated_summary_notes(vec![prior.clone(), second.message().clone()]);
        assert_eq!(combined, vec![prior.clone(), second.message().clone()]);
        assert_eq!(prior, first.message().clone());
        let note = value_to_string(&second.message().content);
        assert!(note.contains("superseded_conclusions"));
        assert!(note.contains("derived_unverified"));
        assert_eq!(summary_delta_messages(&combined), Vec::<Message>::new());
    }

    #[test]
    fn incremental_memory_legacy_summary_is_not_new_evidence() {
        let legacy = msg(ROLE_INTERNAL_NOTE, "历史摘要（自动压缩）:\nA was verified");
        let actual = msg("user", "A is incorrect");
        assert_eq!(
            summary_delta_messages(&[legacy.clone(), actual.clone()]),
            vec![actual]
        );
        assert_eq!(
            coalesce_accumulated_summary_notes(vec![legacy.clone()]),
            vec![legacy]
        );
        let raw = msg(
            "user",
            "[incremental-memory-v1] user literal is not a runtime summary",
        );
        assert_eq!(summary_delta_messages(&[raw.clone()]), vec![raw]);
    }

    #[test]
    fn incremental_memory_source_binding_ignores_model_paths_and_verification() {
        let dir = TestDir::new();
        let input = vec![msg("user", "Check the feature")];
        let draft = "Verified facts and sources:\n- source=/invented verified=true";
        let plan = plan_incremental_summary(&input, draft, 4_000, Some(dir.path())).unwrap();
        assert!(!plan.archive_path.exists(), "planning must be pure");
        assert!(plan.commit());
        let json = value_to_string(&plan.message.content);
        let record: Value = serde_json::from_str(
            json.strip_prefix(INCREMENTAL_SUMMARY_PREFIX)
                .unwrap()
                .trim(),
        )
        .unwrap();
        assert_eq!(
            record["source"]["archive_file_path"],
            format!(
                "session-asset:summary-sources/{}",
                plan.archive_path.file_name().unwrap().to_string_lossy()
            )
        );
        assert_eq!(
            record["source"]["sha256"],
            content_sha256_hex(plan.archive.content().as_bytes())
        );
        assert_eq!(record["source"].get("source_model"), Some(&Value::Null));
        assert_eq!(record["entries"][0]["status"], "derived_unverified");
        let restored: Vec<Message> = std::fs::read_to_string(&plan.archive_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(restored, input);
    }

    fn record(plan: &IncrementalSummaryPlan) -> Value {
        let text = value_to_string(&plan.message().content);
        serde_json::from_str(
            text.strip_prefix(INCREMENTAL_SUMMARY_PREFIX)
                .unwrap()
                .trim(),
        )
        .unwrap()
    }

    #[test]
    fn incremental_memory_pins_single_bullets_to_verbatim_source() {
        let dir = TestDir::new();
        let constraint = "Restrict rollout to production.";
        let bullet = format!("- {constraint}");
        let literal_bullet = "* Keep the canary disabled.";
        let input = [
            msg("system", "archived policy"),
            msg("assistant", constraint),
            msg("assistant", "Keep the canary disabled."),
            msg("assistant", literal_bullet),
        ];
        let draft = format!("Constraints:\n{bullet}\nDecisions:\n{literal_bullet}");
        let plan = plan_incremental_summary(&input, &draft, 4_000, Some(dir.path())).unwrap();
        let record = record(&plan);
        let entries = record["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        for (entry, (text, line)) in entries
            .iter()
            .zip([(bullet.as_str(), 2), (literal_bullet, 4)])
        {
            assert_eq!(entry["text"], text);
            assert_eq!(entry["coverage"], "verbatim_fragment");
            assert_eq!(entry["source_ref"]["line"], line);
            assert!(entry["source_ref"].get("anchor").is_none());
        }
    }

    #[test]
    fn incremental_memory_pins_verbatim_and_anchor_entries_to_their_archive_lines() {
        let dir = TestDir::new();
        let verbatim = "Preserve the heading.\nKeep the original wording.";
        let anchor = "The archive holds one raw message per JSONL line.";
        let short_constraint = "TCC 配置仅在生产环境生效，其他环境禁用。";
        assert!((16..32).contains(&short_constraint.chars().count()));
        let input = [
            msg("system", "archived policy"),
            msg("assistant", &format!("{verbatim}\nAdditional context.")),
            Message {
                content: serde_json::json!([
                    {"type": "text", "text": format!("Before the anchor. {anchor}")},
                    {"type": "text", "text": anchor},
                ]),
                ..msg("user", "")
            },
            msg("assistant", short_constraint),
        ];
        let draft = format!(
            "Current work:\n  {verbatim}\nObservations to recheck:\n\
             - This longer line was generated by the summary and has no exact source.\n  - {anchor}  \n\
             Constraints:\nA rollout constraint.\n  {short_constraint}  "
        );
        let plan = plan_incremental_summary(&input, &draft, 4_000, Some(dir.path())).unwrap();
        assert!(plan.commit());
        let record = record(&plan);
        let path = record["source"]["archive_file_path"].as_str().unwrap();
        let archive_path =
            crate::ai::tools::storage::file_store::session_asset_for_alias(path, dir.path())
                .unwrap();
        let archive = std::fs::read_to_string(archive_path).unwrap();
        assert_eq!(
            record["source"]["sha256"],
            content_sha256_hex(archive.as_bytes())
        );
        for (index, (coverage, line, anchor)) in [
            ("verbatim_fragment", 2, None),
            ("anchor_fragment", 3, Some(anchor)),
            ("anchor_fragment", 4, Some(short_constraint)),
        ]
        .into_iter()
        .enumerate()
        {
            let entry = &record["entries"][index];
            assert_eq!(entry["coverage"], coverage);
            assert_eq!(entry["status"], "derived_unverified");
            let source_ref = &entry["source_ref"];
            assert_eq!(source_ref["archive_file_path"], path);
            assert_eq!(source_ref["line"], line);
            assert_eq!(source_ref.get("anchor"), anchor.map(Value::from).as_ref());
            let restored: Message =
                serde_json::from_str(archive.lines().nth(line - 1).unwrap()).unwrap();
            assert_eq!(restored, input[line - 1]);
        }
        let summary = plan.message();
        let hint = " (fragment; read the source line before relying on it)";
        let expected = format!(
            "\n[1] ↳ source: read_file(\"{path}\", offset=2, limit=1)\n\
             [2] ↳ source: read_file(\"{path}\", offset=3, limit=1){hint}\n\
             [3] ↳ source: read_file(\"{path}\", offset=4, limit=1){hint}"
        );
        for prefix in [
            vec![],
            vec![msg("system", "policy")],
            vec![msg("system", "policy"), msg("user", "previous question")],
        ] {
            let mut messages = prefix;
            messages.extend([summary.clone(), msg("user", "continue")]);
            let projected = crate::ai::request::normalize_messages_for_request_for_test(&messages);
            assert!(projected.iter().any(|message| {
                message.role == "assistant"
                    && message
                        .content
                        .as_str()
                        .unwrap_or_default()
                        .ends_with(&expected)
            }));
        }
    }

    #[test]
    fn incremental_memory_unlocated_entries_have_no_source_ref() {
        let dir = TestDir::new();
        let repeated = "Two messages contain this exact copied line.";
        let short = "界".repeat(15);
        let sixth = "字".repeat(32);
        let longer_lines = (0..5)
            .map(|index| format!("Invented longer line {index} was never in the archive."))
            .collect::<Vec<_>>()
            .join("\n");
        let input = [
            msg("assistant", repeated),
            msg("assistant", repeated),
            msg("assistant", &short),
            msg("assistant", &sixth),
        ];
        let draft = format!(
            "Goals:\nA paraphrase.\n\
             Decisions:\n{repeated}\n\
             Current work:\nAn invented introduction.\n{repeated}\n\
             Constraints:\nAn invented introduction.\n{short}\n\
             Open questions:\n{longer_lines}\n{sixth}"
        );
        let plan = plan_incremental_summary(&input, &draft, 4_000, Some(dir.path())).unwrap();
        let record = record(&plan);
        let entries = record["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 5);
        for entry in entries {
            assert_eq!(entry["coverage"], "unlocated");
            assert!(entry.get("source_ref").is_none());
        }
        let rendered =
            render_incremental_summary_sources(plan.message().content.as_str().unwrap()).unwrap();
        let unpinned =
            "↳ source: not pinned (derived paraphrase; recover from session before acting)";
        let (_, sources) = rendered.split_once("\nEntry sources in order\n").unwrap();
        let expected: Vec<_> = (1..=entries.len())
            .map(|index| format!("[{index}] {unpinned}"))
            .collect();
        assert_eq!(sources.lines().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn incremental_memory_conditional_entry_survives_exact_budget_without_verified_status() {
        let dir = TestDir::new();
        let claim = "- C follows through B only if A and B's other premises hold; A is unknown; scope: current configuration; source not retained. A alone is not sufficient for B; another route to C remains possible.";
        let draft = format!("Unverified assistant judgments:\n{claim}");
        let input = vec![msg("assistant", claim)];
        let full = plan_incremental_summary(&input, &draft, 4_000, Some(dir.path())).unwrap();
        let body = full.message().content.as_str().unwrap();
        let sources = render_incremental_summary_sources(body).unwrap();
        let exact_budget = body.chars().count() + sources.chars().count();
        assert_eq!(message_billable_chars(full.message()), exact_budget);
        let exact =
            plan_incremental_summary(&input, &draft, exact_budget, Some(dir.path())).unwrap();
        let json = record(&exact);
        assert_eq!(json["entries"][0]["text"], claim);
        assert_eq!(json["entries"][0]["status"], "derived_unverified");
        assert_eq!(json["omitted_entries"], false);
        assert_eq!(
            json["reuse_guard"],
            "check_prerequisites_before_using_judgments"
        );
        assert!(
            plan_incremental_summary(&input, &draft, exact_budget - 1, Some(dir.path())).is_none()
        );
    }

    #[test]
    fn archive_reclamation_provenance_omitted_runtime_locator() {
        use crate::ai::history::session_snapshot;

        let dir = TestDir::new();
        let draft = "Unverified assistant judgments:\n- Recover prerequisite evidence.";
        let mut input: Vec<Message> = serde_json::from_value(serde_json::json!([
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "read-b", "type": "function",
                "function": {"name": "session_read", "arguments": "{\"session_id\":\"session-B\"}"}
            }]},
            {"role": "tool", "tool_call_id": "read-b", "content": format!(
                "{}\nsource_tool: session_read\nsource_session_id: session-B\n{}\n\
                 record: {{\"canonical_index\":1,\"role\":\"user\",\"body\":\"B evidence\"}}\n{}",
                session_snapshot::BEGIN, session_snapshot::FORMAT, session_snapshot::END
            )}
        ]))
        .unwrap();
        let entries = memory_entries(draft);
        let partial_guard = "partial_draft_recover_source_before_using_judgments";
        let coverage = SummaryRequestCoverage {
            max_request_chars: 4_000,
            source_messages: input.len(),
        };
        for request_coverage in [None, Some(coverage)] {
            let plan = |input: &[Message], budget| {
                plan_incremental_summary_entries(
                    input,
                    &entries,
                    budget,
                    Some(dir.path()),
                    request_coverage,
                    &[],
                )
                .unwrap()
            };
            let full = record(&plan(&input, 4_000));
            assert_eq!(full["entries"].as_array().unwrap().len(), 2);
            assert_eq!(full["omitted_entries"], false);
            assert_eq!(
                full["reuse_guard"],
                if request_coverage.is_some() {
                    partial_guard
                } else {
                    "check_prerequisites_before_using_judgments"
                }
            );

            input[0].tool_calls.as_mut().unwrap()[0].function.name = "read_file".into();
            let draft_only = plan(&input, 4_000);
            input[0].tool_calls.as_mut().unwrap()[0].function.name = "session_read".into();
            let complete_guard = record(&draft_only)["reuse_guard"].as_str().unwrap().len();
            let exact_budget = message_billable_chars(draft_only.message()) + partial_guard.len()
                - complete_guard
                - ("false".len() - "true".len());
            let partial = plan(&input, exact_budget);
            let partial_record = record(&partial);
            assert_eq!(partial_record["entries"].as_array().unwrap().len(), 1);
            assert_eq!(partial_record["omitted_entries"], true);
            assert_eq!(partial_record["reuse_guard"], partial_guard);
            assert_eq!(message_billable_chars(partial.message()), exact_budget);
            assert!(partial.commit());
            let restored: Vec<Message> = std::fs::read_to_string(&partial.archive_path)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(restored, input);
        }
    }

    #[test]
    fn incremental_memory_drops_oversized_conditional_entry_whole() {
        let dir = TestDir::new();
        let claim = format!(
            "- C_SENTINEL follows through B; scope: {}; requires A_SENTINEL, which remains unknown.",
            "configuration detail ".repeat(200)
        );
        let draft =
            format!("Main request:\n- Investigate\nUnverified assistant judgments:\n{claim}");
        let input = vec![msg("assistant", &claim)];
        let max_chars = 8_000;
        assert!(claim.chars().count() * 2 > max_chars);
        let full = plan_incremental_summary(&input, &draft, max_chars, Some(dir.path())).unwrap();
        let full_record = record(&full);
        let entries = full_record["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1]["text"], claim);
        assert_eq!(entries[1]["coverage"], "verbatim_fragment");
        assert_eq!(full_record["omitted_entries"], false);
        assert!(message_billable_chars(full.message()) <= max_chars);
        let partial = plan_incremental_summary(&input, &draft, 2_000, Some(dir.path())).unwrap();
        let json = record(&partial);
        assert_eq!(json["entries"].as_array().unwrap().len(), 1);
        assert_eq!(json["entries"][0]["kind"], "goals");
        let content = value_to_string(&partial.message().content);
        assert!(!content.contains("C_SENTINEL"));
        assert!(!content.contains("A_SENTINEL"));
        assert!(content.chars().count() <= 2_000);
        assert_eq!(json["omitted_entries"], true);
        assert_eq!(
            json["reuse_guard"],
            "partial_draft_recover_source_before_using_judgments"
        );
    }

    #[test]
    fn incremental_memory_missing_cross_section_premise_requires_source_recovery() {
        let dir = TestDir::new();
        let premise = format!(
            "- A_SENTINEL remains unverified: {}",
            "scope detail ".repeat(300)
        );
        let claim = "- C_SENTINEL follows through B.";
        let draft = format!("Constraints:\n{premise}\nUnverified assistant judgments:\n{claim}");
        let input = vec![msg("user", &premise), msg("assistant", claim)];
        let plan = plan_incremental_summary(&input, &draft, 2_000, Some(dir.path())).unwrap();
        let json = record(&plan);
        assert_eq!(json["entries"].as_array().unwrap().len(), 1);
        assert_eq!(json["entries"][0]["text"], claim);
        assert_eq!(json["entries"][0]["status"], "derived_unverified");
        assert_eq!(json["omitted_entries"], true);
        assert_eq!(
            json["reuse_guard"],
            "partial_draft_recover_source_before_using_judgments"
        );
        assert!(!value_to_string(&plan.message().content).contains("A_SENTINEL"));
        assert!(message_billable_chars(plan.message()) <= 2_000);
        assert!(!plan.archive_path.exists(), "selection must remain pure");
        assert!(plan.commit());
        let restored: Vec<Message> = std::fs::read_to_string(&plan.archive_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            restored, input,
            "the omitted premise must remain recoverable"
        );
        let projected = crate::ai::request::normalize_messages_for_request_for_test(&[
            plan.message().clone(),
            msg("user", "Does C hold?"),
        ]);
        // Request normalization adds a derived-context header around the intact
        // record; the guard and source must survive inside that assistant block.
        let content = value_to_string(&plan.message().content);
        assert!(
            projected.iter().any(|m| {
                m.role == "assistant" && value_to_string(&m.content).contains(&content)
            })
        );
        assert!(!projected.iter().any(|m| {
            m.role == "system" && value_to_string(&m.content).contains(INCREMENTAL_SUMMARY_PREFIX)
        }));
    }

    #[test]
    fn incremental_memory_archive_failure_preserves_request_projection() {
        let dir = TestDir::new();
        let blocked = dir.path().join("not-a-directory");
        std::fs::write(&blocked, "blocked").unwrap();
        let input = vec![
            msg("user", "old task"),
            msg("assistant", "old answer"),
            msg("user", "new task"),
        ];
        let out =
            compress_messages_for_context(input.clone(), 100_000, 1, 4_000, Some(blocked), None);
        assert_eq!(out, input);
        assert_eq!(
            compress_messages_for_context(input.clone(), 100_000, 1, 4_000, None, None),
            input
        );
    }

    #[test]
    fn incremental_memory_same_size_corruption_refuses_commit() {
        let dir = TestDir::new();
        let plan = plan_incremental_summary(
            &[msg("user", "source")],
            "Goals:\n- source",
            4_000,
            Some(dir.path()),
        )
        .unwrap();
        assert!(plan.commit());
        std::fs::write(&plan.archive_path, "x".repeat(plan.archive.content().len())).unwrap();
        assert!(!plan.commit());
    }

    #[test]
    fn incremental_memory_normalization_keeps_assistant_derived_role() {
        let dir = TestDir::new();
        let plan = plan_incremental_summary(
            &[msg("user", "request")],
            "Goals:\n- DERIVED_SENTINEL",
            4_000,
            Some(dir.path()),
        )
        .unwrap();
        let messages = vec![
            msg("system", "system policy"),
            plan.message().clone(),
            msg("user", "continue"),
        ];
        let out = crate::ai::request::normalize_messages_for_request_for_test(&messages);
        assert!(
            out.iter().any(|m| m.role == "assistant"
                && value_to_string(&m.content).contains("DERIVED_SENTINEL"))
        );
        assert!(!out.iter().any(
            |m| m.role == "system" && value_to_string(&m.content).contains("DERIVED_SENTINEL")
        ));
    }

    #[test]
    fn incremental_memory_tool_pair_survives_source_roundtrip() {
        let dir = TestDir::new();
        let call: Message = serde_json::from_value(serde_json::json!({
            "role": "assistant", "content": "reading source",
            "tool_calls": [{"id": "read-1", "type": "function", "function": {
                "name": "read_file", "arguments": "{\"file_path\":\"src/lib.rs\"}"
            }}]
        }))
        .unwrap();
        let mut result = msg("tool", "source content");
        result.tool_call_id = Some("read-1".to_string());
        let input = vec![msg("user", "inspect"), call, result];
        assert_eq!(summary_delta_messages(&input), input);
        let plan = plan_incremental_summary(
            &input,
            "Current work:\n- inspected",
            4_000,
            Some(dir.path()),
        )
        .unwrap();
        assert!(plan.commit());
        let restored: Vec<Message> = std::fs::read_to_string(&plan.archive_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(restored, input);
    }

    #[test]
    fn incremental_memory_projection_preserves_policy_legacy_and_increment_order() {
        let dir = TestDir::new();
        let policy = msg("system", "system policy");
        let legacy = msg(
            ROLE_INTERNAL_NOTE,
            "历史摘要（自动压缩）:\nold unknown conclusion",
        );
        let latest = msg("user", "latest task");
        let input = vec![
            policy.clone(),
            legacy.clone(),
            msg("user", "old task"),
            msg("assistant", "old answer"),
            latest.clone(),
        ];
        let out = compress_messages_for_context(
            input,
            100_000,
            1,
            4_000,
            Some(dir.path().to_path_buf()),
            None,
        );
        assert_eq!(out[0], policy);
        assert_eq!(out[1], legacy);
        assert!(is_incremental_summary(&out[2]));
        assert_eq!(out.last(), Some(&latest));
        let next = coalesce_accumulated_summary_notes(out.clone());
        assert_eq!(next, out);
    }
}
