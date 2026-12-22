//! Persisted-history pipeline: request-time context compaction,
//! sanitization for persisted history, reasoning-replay state, and
//! summary/archive-note coalescing.

use super::*;

#[path = "prefix_cert.rs"]
mod prefix_cert;
#[path = "prefix_reuse.rs"]
mod prefix_reuse;
#[cfg(test)]
pub(in crate::ai) use prefix_cert::{
    PROOF_VERSION, PrefixCertificate, prefix_certificate_from_cache, validate_certificate_json,
};
pub(in crate::ai) use prefix_cert::{
    PrefixCertificatePolicy, prefix_certificate_json_from_cache, try_reuse_certificate_json,
};
#[cfg(test)]
#[path = "prefix_cert_tests.rs"]
mod prefix_cert_tests;
#[cfg(test)]
#[path = "prefix_reuse_tests.rs"]
mod prefix_reuse_tests;

/// Physical cap for a single raw tool result in the request context. Canonical
/// history is unaffected.
pub(in crate::ai) const TOOL_RESULT_RAW_HARD_CAP_CHARS: usize = 64_000;

pub(in crate::ai) fn cap_raw_tool_results_for_context(
    messages: &mut [Message],
    overflow_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> usize {
    cap_oversized_tool_results_for_context(
        messages,
        TOOL_RESULT_RAW_HARD_CAP_CHARS,
        0,
        overflow_dir,
        cwd,
    )
}

/// Prefix registry for automatic compaction summaries. Detection callers in
/// guards, persistence, and request normalization share [`is_summary_note_text`]
/// so emitted summaries are recognized consistently.
/// Entries exclude leading whitespace; detection applies `trim_start` before
/// matching. Register any newly emitted summary prefix here.
pub(in crate::ai) const SUMMARY_NOTE_PREFIXES: &[&str] = &[
    "对话摘要（自动压缩",
    "历史摘要（自动压缩",
    "长期记忆摘要（压缩保留）",
    "[mid-turn-summary]",
    INCREMENTAL_SUMMARY_PREFIX,
];

/// Marker of the deterministic evidence note generated when folding a tool group.
///
/// This is not an LLM-generated summary; it is evidence/checkpoint extracted
/// mechanically by the compressor from tool_call arguments and tool results. It
/// must survive secondary summarization; otherwise long tool chains degrade into
/// a tool bill of bare file_path / original_file_path entries, and the model
/// tends to re-gather evidence after compaction.
pub(in crate::ai) const COMPRESSED_TOOL_EVIDENCE_MARKER: &str = "[compressed-tool-evidence]";

/// Stable marker and path labels for archive-pointer notes. Readers keep
/// accepting the legacy labels because persisted sessions can outlive the
/// projection version that produced them.
pub(in crate::ai) const ARCHIVE_NOTE_PREFIX: &str = "[archive-pointer-v2]";
pub(in crate::ai) const ARCHIVE_FILE_PATH_PREFIX: &str = "archive_file_path: ";
pub(in crate::ai) const ARCHIVE_DIRECTORY_PATH_PREFIX: &str = "archive_directory_path: ";
const LEGACY_ARCHIVE_NOTE_PREFIX: &str = "长期记忆归档";
const LEGACY_ARCHIVE_FILE_PATH_PREFIX: &str = "归档文件: ";
const LEGACY_ARCHIVE_DIRECTORY_PATH_PREFIX: &str = "归档目录: ";

/// Whether a piece of text is the body of an "auto-compaction summary" note
/// (prefix match, tolerant of leading whitespace). This is the **single source of
/// truth** for summary detection, shared by the guard / sqlite / request
/// normalization paths.
pub(in crate::ai) fn is_summary_note_text(text: &str) -> bool {
    let trimmed = text.trim_start();
    SUMMARY_NOTE_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
}

/// Whether a piece of text is an overflow archive-pointer note.
pub(in crate::ai) fn is_archive_note_text(text: &str) -> bool {
    let text = text.trim_start();
    text.starts_with(ARCHIVE_NOTE_PREFIX) || text.starts_with(LEGACY_ARCHIVE_NOTE_PREFIX)
}

pub(in crate::ai) fn archive_file_path_from_line(line: &str) -> Option<&str> {
    line.strip_prefix(ARCHIVE_FILE_PATH_PREFIX)
        .or_else(|| line.strip_prefix(LEGACY_ARCHIVE_FILE_PATH_PREFIX))
}

pub(in crate::ai) fn archive_directory_path_from_line(line: &str) -> Option<&str> {
    line.strip_prefix(ARCHIVE_DIRECTORY_PATH_PREFIX)
        .or_else(|| line.strip_prefix(LEGACY_ARCHIVE_DIRECTORY_PATH_PREFIX))
}

pub(in crate::ai) const PERSISTED_HISTORY_KEEP_RECENT_TURNS: usize = 160;

/// Dynamic bounds of the recent user-turn tail window protected during compaction
/// fallback (first_trim_candidate). Small contexts prefer keeping 3 turns to
/// improve multi-stage task continuity; very large contexts fall back to 2 turns
/// to control the budget.
pub(in crate::ai) const KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MIN: usize = 2;

pub(in crate::ai) const KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MAX: usize = 3;

/// Tail window of real user turns used by trimming fallbacks. Choose the base
/// window by total billed chars; when that tail exceeds a nonzero budget,
/// reduce the retained turn count so older turns become eligible.
/// Never reduce below one user turn. Separate tool-group windows may still fold
/// or offload older groups within that turn.
/// `budget == 0` disables this reduction.
pub(in crate::ai) fn keep_recent_user_turns_when_trimming(
    messages: &[Message],
    budget: usize,
) -> usize {
    keep_recent_user_turns_when_trimming_with_budget(
        messages,
        budget,
        CharBudget::Payload,
    )
}

pub(in crate::ai) fn keep_recent_user_turns_when_trimming_with_budget(
    messages: &[Message],
    budget: usize,
    char_budget: CharBudget,
) -> usize {
    let mut keep = if char_budget.messages_chars(messages) <= KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS
    {
        KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MAX
    } else {
        KEEP_RECENT_USER_TURNS_WHEN_TRIMMING_MIN
    };
    if budget == 0 {
        return keep;
    }
    while keep > 1 {
        let tail_start = retained_turn_start(messages, keep);
        if char_budget.messages_chars(&messages[tail_start..]) <= budget {
            break;
        }
        keep -= 1;
    }
    keep
}

/// Batch trimming cannot recompute protection boundaries mid-execution, so a
/// low-budget target must adopt the sub-48K three-turn protection policy from the
/// start; otherwise the third-most-recent user turn may already have been deleted
/// before the total crosses 48K.
pub(in crate::ai) fn keep_recent_user_turns_for_batch_with_budget(
    messages: &[Message],
    budget: usize,
    char_budget: CharBudget,
) -> usize {
    let total_chars = char_budget.messages_chars(messages);
    let mut keep = if budget > 0 && budget <= KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS {
        3
    } else if total_chars <= KEEP_THREE_RECENT_USER_TURNS_MAX_CHARS {
        3
    } else {
        2
    };
    if budget > 0 {
        while keep > 1 {
            let tail_start = retained_turn_start(messages, keep);
            if char_budget.messages_chars(&messages[tail_start..]) <= budget {
                break;
            }
            keep -= 1;
        }
    }
    keep
}

/// Maximum number of self_note entries kept in the messages array. self_notes are
/// already persisted to MemoryStore (`memory_store::AgentMemoryEntry`); the copy
/// in messages is only the "redundant inline copy" the LLM saw within the same
/// turn. Over a long session with thousands of turns these inline copies bloat
/// monotonically and need sliding-window pruning.
pub(in crate::ai) const MAX_SELF_NOTES_IN_MESSAGES: usize = 8;

/// Total char cap for keeping mechanical evidence of older tool groups verbatim
/// in the model context. Older evidence is appended to overflow-history.md with
/// zero compression, and only a unified back-reference is kept in messages.
pub(in crate::ai) const MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS: usize = 12_000;

pub(in crate::ai) const CONTEXT_CHECKPOINT_MARKER_PREFIX: &str = "[context_checkpoint";

pub(in crate::ai) const QUERY_MEMORY_INDEX_PREFIX: &str = "[query-memory-index-v1]";

pub(in crate::ai) fn compressed_tool_evidence_inline_chars_limit() -> usize {
    MAX_COMPRESSED_TOOL_EVIDENCE_INLINE_CHARS
}

/// Total char cap for keeping source-bound memory increments
/// (`[incremental-memory-v1]`) verbatim in the model context.
///
/// Increments are appended once per compression round and their prefix is a
/// registered summary prefix, so older records stay inside the protected leading
/// run and the head would otherwise grow linearly with session length. Older
/// records are appended to overflow-history.md with zero compression and only a
/// unified back-reference is kept in messages.
///
/// Sized to hold roughly the last two default-size records (the mid-turn and
/// shrink paths cap one record at `history_summary_max_chars`, default 4_000) while
/// staying near 4% of the minimum 200_000-char history budget. A record rendered at
/// the 8_000-char persisted cap can occupy the whole window on its own; that is
/// deliberate, because the newest record is always kept and the cap only bounds how
/// much memory stays resident between request builds. This number shapes generated
/// projections, so changing it also requires a `PROJECTION_VERSION` bump in
/// `history/mod.rs`.
pub(in crate::ai) const MAX_INCREMENTAL_SUMMARY_INLINE_CHARS: usize = 8_000;

/// Keep only the most recent `keep_recent` self_note entries.
/// Other internal_notes (cache hints, loop-breakers, history
/// summaries) are outside the pruning scope.
pub(in crate::ai) fn trim_self_notes_to_recent(
    messages: Vec<Message>,
    keep_recent: usize,
) -> Vec<Message> {
    let total_self_notes = messages.iter().filter(|m| is_self_note_message(m)).count();
    if total_self_notes <= keep_recent {
        return messages;
    }
    let drop_count = total_self_notes - keep_recent;
    let mut dropped = 0usize;
    messages
        .into_iter()
        .filter(|m| {
            if is_self_note_message(m) && dropped < drop_count {
                dropped += 1;
                false
            } else {
                true
            }
        })
        .collect()
}

pub(in crate::ai) fn is_self_note_message(m: &Message) -> bool {
    if m.role != ROLE_INTERNAL_NOTE {
        return false;
    }
    let s = value_to_string(&m.content);
    s.trim_start().starts_with("self_note:")
}

pub(in crate::ai) fn is_compressed_tool_evidence_note(m: &Message) -> bool {
    m.role == ROLE_INTERNAL_NOTE
        && value_to_string(&m.content)
            .trim_start()
            .contains(COMPRESSED_TOOL_EVIDENCE_MARKER)
}

pub(in crate::ai) const INTERNAL_NOTE_OVERFLOW_DIR: &str = "internal-note-overflow";

pub(in crate::ai) const PRESERVED_TOOL_OVERFLOW_DIR: &str = "tool-overflow-compressed";

pub(in crate::ai) const PRESERVED_USER_OVERFLOW_DIR: &str = "user-overflow-preserved";

pub(in crate::ai) const PRESERVED_IMAGE_OVERFLOW_DIR: &str = "image-overflow-preserved";

/// Session-asset directories addressable through `session-asset:<dir>/<name>`
/// aliases. Stubs emit the alias form instead of repeating the full session
/// path; every entry holds immutable direct-child files, so an alias always
/// resolves to exactly one file under the current session's assets. This list
/// is the single registry shared by the emitter
/// (`tool_overflow::stub_archive_display_path`), the resolver
/// (`tools::storage::file_store::session_asset_for_alias`), and the recall
/// sampler (`driver::turn_runtime::context_memory`).
pub(in crate::ai) const SESSION_ASSET_ALIAS_DIRS: &[&str] = &[
    // Live (uncompressed) tool artifacts; emitted by
    // `driver::turn_runtime::tool_result::overflow`.
    "tool-overflow",
    PRESERVED_TOOL_OVERFLOW_DIR,
    PRESERVED_USER_OVERFLOW_DIR,
    PRESERVED_IMAGE_OVERFLOW_DIR,
    super::tool_groups::FOLDED_TOOL_GROUP_ARCHIVE_DIR,
    INTERNAL_NOTE_OVERFLOW_DIR,
    SOURCE_DIR,
];

pub(in crate::ai) const PRESERVED_CONTENT_STUB_PREFIX: &str = "[[PRESERVED_CONTENT_STUB_V1]]";

pub(in crate::ai) const USER_OVERFLOW_SPILL_MIN_CHARS: usize = 1_024;

pub(in crate::ai) const IMAGE_OVERFLOW_SPILL_MIN_CHARS: usize = 512;

/// Describes context compaction, independently of budget success.
/// `Complete` does not promise that protected messages fit within `max_chars`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ai) enum ContextCompressionStatus {
    Complete,
    Disabled,
    MissingArchiveSink,
    ArchiveCommitFailed,
    NoEligibleDialogue,
    SummaryUnavailable,
}

#[derive(Clone, Debug)]
#[must_use]
pub(in crate::ai) struct ContextCompressionOutcome {
    pub messages: Vec<Message>,
    pub status: ContextCompressionStatus,
    pub before_chars: usize,
    pub after_chars: usize,
    pub max_chars: usize,
    pub budget_mode: CharBudget,
}

impl ContextCompressionOutcome {
    pub(in crate::ai) fn new(
        messages: Vec<Message>,
        before_chars: usize,
        max_chars: usize,
        status: ContextCompressionStatus,
    ) -> Self {
        Self::new_with_budget(messages, before_chars, max_chars, status, CharBudget::History)
    }

    pub(in crate::ai) fn new_with_budget(
        messages: Vec<Message>,
        before_chars: usize,
        max_chars: usize,
        status: ContextCompressionStatus,
        budget_mode: CharBudget,
    ) -> Self {
        let after_chars = messages_total_chars(&messages);
        Self {
            messages,
            status,
            before_chars,
            after_chars,
            max_chars,
            budget_mode,
        }
    }

    pub(in crate::ai) fn budget_met(&self) -> bool {
        self.max_chars == 0
            || self.budget_mode.messages_chars(&self.messages) <= self.max_chars
    }

    pub(in crate::ai) fn diagnostic(&self) -> Option<String> {
        let reason = match self.status {
            ContextCompressionStatus::MissingArchiveSink => {
                Some("no archive sink; unarchived context retained")
            }
            ContextCompressionStatus::ArchiveCommitFailed => {
                Some("archive commit failed; unarchived context retained")
            }
            ContextCompressionStatus::NoEligibleDialogue => {
                Some("no eligible fresh dialogue for a summary")
            }
            ContextCompressionStatus::SummaryUnavailable => {
                Some("no source-bound summary fits the configured summary budget")
            }
            ContextCompressionStatus::Complete | ContextCompressionStatus::Disabled => None,
        };
        if reason.is_none() && self.budget_met() {
            return None;
        }
        Some(format!(
            "context compression {:?}: {}; {} -> {} chars, max={}, budget_met={}",
            self.status,
            reason.unwrap_or("protected content or disabled compression leaves the budget unmet"),
            self.before_chars,
            self.after_chars,
            self.max_chars,
            self.budget_met(),
        ))
    }

    pub(in crate::ai) fn report(&self) {
        if let Some(diagnostic) = self.diagnostic()
            && crate::ai::driver::runtime_ctx::terminal_output_enabled()
        {
            eprintln!("[history] {diagnostic}");
        }
    }

    /// Compatibility callers receive a diagnostic instead of silent success.
    pub(in crate::ai) fn into_messages(self) -> Vec<Message> {
        self.report();
        self.messages
    }
}

pub(in crate::ai) fn compress_messages_for_context(
    messages: Vec<Message>,
    max_chars: usize,
    keep_last: usize,
    summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<&Path>,
) -> Vec<Message> {
    compress_messages_for_context_with_outcome(
        messages,
        max_chars,
        keep_last,
        summary_max_chars,
        overflow_dir,
        cwd,
    )
    .into_messages()
}

pub(in crate::ai) fn compress_messages_for_context_with_outcome(
    messages: Vec<Message>,
    max_chars: usize,
    keep_last: usize,
    summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<&Path>,
) -> ContextCompressionOutcome {
    compress_messages_with_prefix_cache(
        messages,
        max_chars,
        keep_last,
        summary_max_chars,
        overflow_dir,
        cwd,
        &prefix_reuse::CACHE,
    )
}

fn compress_messages_with_prefix_cache(
    messages: Vec<Message>,
    max_chars: usize,
    keep_last: usize,
    summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<&Path>,
    cache: &std::sync::Mutex<prefix_reuse::PrefixReuseCache>,
) -> ContextCompressionOutcome {
    let key = prefix_reuse::PrefixReuseKey::new(
        max_chars,
        keep_last,
        summary_max_chars,
        overflow_dir.as_deref(),
        cwd,
    );
    if let Some(chars) = cache
        .lock()
        .ok()
        .and_then(|mut cache| cache.try_reuse(&messages, &key))
    {
        // The certificate proves the entire pipeline is an identity operation,
        // including its pre-budget passes; both counts therefore equal the input.
        return ContextCompressionOutcome {
            messages,
            status: ContextCompressionStatus::Complete,
            before_chars: chars,
            after_chars: chars,
            max_chars,
            budget_mode: CharBudget::History,
        };
    }

    let outcome = compress_messages_for_context_full(
        messages,
        max_chars,
        keep_last,
        summary_max_chars,
        overflow_dir,
        cwd,
    );
    // Admission uses pure probes only and runs outside the shared cache lock.
    let next = prefix_reuse::PrefixReuseCache::from_outcome(key, &outcome);
    if let Ok(mut cache) = cache.lock() {
        *cache = next;
    }
    outcome
}

fn compress_messages_for_context_full(
    mut messages: Vec<Message>,
    max_chars: usize,
    keep_last: usize,
    summary_max_chars: usize,
    overflow_dir: Option<PathBuf>,
    cwd: Option<&Path>,
) -> ContextCompressionOutcome {
    let before_chars = messages_total_chars(&messages);
    // The history store may still hold legacy JSON stubs. They are an internal
    // protocol of the compressor and must not be handed to the model as-is,
    // otherwise the model treats them as ordinary user text or even repeats them
    // verbatim in its final reply.
    normalize_preserved_message_stubs_for_model(&mut messages);
    if max_chars == 0 || messages.is_empty() {
        let status = if max_chars == 0 {
            ContextCompressionStatus::Disabled
        } else {
            ContextCompressionStatus::Complete
        };
        return ContextCompressionOutcome::new(messages, before_chars, max_chars, status);
    }

    // compressed_tool_round notes are themselves compaction products; without an
    // independent cap they accumulate one by one before the global history budget
    // triggers, forming another kind of linear context bloat.
    let (messages, tool_window_failure) =
        trim_compressed_tool_evidence_with_status(messages, overflow_dir.as_deref());
    // Memory increments are compaction products too: their prefix keeps every
    // record inside the protected leading run, so without an independent cap the
    // head grows by one record per compression round forever. Keep the newest
    // window inline and demote older records to the archive behind a single
    // back-reference. This runs on every request-time projection build; the
    // mid-turn compressor applies the same cap before its next record is appended.
    // One build may still append up to two records (the older-span summary and,
    // when the shrinker drops a user span, its own), so the steady-state window is
    // the cap plus those appends and the next build re-trims it.
    let (messages, increment_window_failure) = trim_incremental_summary_notes_with_status(
        messages,
        overflow_dir.as_deref(),
        MAX_INCREMENTAL_SUMMARY_INLINE_CHARS,
    );
    let archive_failure = tool_window_failure.or(increment_window_failure);
    let finish = |messages, status| {
        ContextCompressionOutcome::new(
            messages,
            before_chars,
            max_chars,
            archive_failure.unwrap_or(status),
        )
    };

    // Limit inline self_note copies before larger compaction. This pass changes
    // only the message projection; MemoryStore manages durable memory retention.
    let messages = trim_self_notes_to_recent(messages, MAX_SELF_NOTES_IN_MESSAGES);

    // Converge duplicate summary/archive notes piled up by past duplicate-guard
    // breakage. Doing this at the request-time entry lets an old session that
    // already piled up dozens of note pairs recover on its very next request
    // instead of waiting for a flush.
    let messages = coalesce_accumulated_summary_notes(messages);

    let keep_last = keep_last.min(messages.len());
    if keep_last == 0 {
        let outcome = shrink_messages_to_fit_with_summary_outcome_with_budget(
            messages,
            max_chars,
            summary_max_chars,
            overflow_dir.as_deref(),
            cwd,
            &rustc_hash::FxHashSet::default(),
            CharBudget::History,
        );
        return finish(outcome.messages, outcome.status);
    }

    let split_at = retained_turn_start(&messages, keep_last);
    let older = &messages[..split_at];
    if older.is_empty() {
        let outcome = shrink_messages_to_fit_with_summary_outcome_with_budget(
            messages,
            max_chars,
            summary_max_chars,
            overflow_dir.as_deref(),
            cwd,
            &rustc_hash::FxHashSet::default(),
            CharBudget::History,
        );
        return finish(outcome.messages, outcome.status);
    }

    // Keep policies, checkpoints, previous increments, and live user guidance in
    // their original order. A new increment describes fresh dialogue only.
    let mut out: Vec<Message> = older
        .iter()
        .filter(|message| is_system_like_role(&message.role) || is_side_note_message(message))
        .cloned()
        .collect();
    if summary_max_chars > 0 {
        if summary_delta_messages(older).is_empty() {
            return finish(messages, ContextCompressionStatus::NoEligibleDialogue);
        }
        if overflow_dir.is_none() {
            return finish(messages, ContextCompressionStatus::MissingArchiveSink);
        }
        let Some(plan) =
            plan_incremental_summary_without_app(older, summary_max_chars, overflow_dir.as_deref())
        else {
            return finish(messages, ContextCompressionStatus::SummaryUnavailable);
        };
        if !plan.commit() {
            return finish(messages, ContextCompressionStatus::ArchiveCommitFailed);
        }
        out.push(plan.message().clone());
    } else if older
        .iter()
        .any(|message| !is_system_like_role(&message.role))
    {
        // Even a zero-summary pass must archive the span before removing it.
        let Some(path) = archive_messages_to_overflow(older, overflow_dir.as_deref()) else {
            let status = if overflow_dir.is_none() {
                ContextCompressionStatus::MissingArchiveSink
            } else {
                ContextCompressionStatus::ArchiveCommitFailed
            };
            return finish(messages, status);
        };
        insert_archive_note_if_missing(&mut out, build_overflow_placeholder(&path));
    }
    out.extend(messages.into_iter().skip(split_at));
    let outcome = shrink_messages_to_fit_with_summary_outcome_with_budget(
        out,
        max_chars,
        summary_max_chars,
        overflow_dir.as_deref(),
        cwd,
        &rustc_hash::FxHashSet::default(),
        CharBudget::History,
    );
    finish(outcome.messages, outcome.status)
}

/// Char cap applied to "assistant narration carrying tool_calls" in the persisted
/// history.
///
/// The folder [`tool_groups::plan_tool_call_group_fold`] uses the visible
/// narration before this turn's tool calls as the source of
/// `assistant_checkpoint`. Except for continuation state the model protocol
/// explicitly requires replaying, full reasoning_content is never persisted and
/// must never be promoted into assistant body text; tool-call-only messages get
/// a safe operation summary rebuilt by the folder from structured tool_calls.
/// 720 chars is the same order of magnitude as the post-fold checkpoint cap.
pub(in crate::ai) const PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS: usize = 720;

/// Char cap for narration on the most recent tool groups
/// (`KEEP_RECENT_TOOL_GROUPS`). These rounds are what the model is actively
/// continuing from, so their narration keeps enough room to stay usable while
/// an absolute ceiling still bounds a runaway single message.
pub(in crate::ai) const PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_RECENT_MAX_CHARS: usize = 6_000;

/// Legacy markers are retained for compaction fixtures.
#[cfg(test)]
pub(in crate::ai) fn encode_reasoning_replay_state(model: &str, reasoning: &str) -> String {
    encode_plaintext_reasoning_replay(PERSISTED_REASONING_REPLAY_PREFIX, model, None, reasoning)
}

pub(in crate::ai) fn encode_route_bound_reasoning(
    model: &str,
    route: &str,
    has_tool_calls: bool,
    reasoning: &str,
) -> String {
    let prefix = if has_tool_calls {
        PERSISTED_REASONING_REPLAY_PREFIX
    } else {
        PERSISTED_ANSWER_REASONING_REPLAY_PREFIX
    };
    encode_plaintext_reasoning_replay(prefix, model, Some(route), reasoning)
}

// Snapshots retain the source route in this marker. The shared history budget
// ignores it until request projection decodes it for eligible requests.
pub(in crate::ai::history) const PERSISTED_ANSWER_REASONING_REPLAY_PREFIX: &str =
    "\u{1e}aios:answer-reasoning-content-replay:v1\u{1f}";

// Rebuilt history is shared across destinations. Defer its tool reasoning cost
// to request projection, while live tool rounds retain their existing budget.
pub(in crate::ai::history) const PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX: &str =
    "\u{1e}aios:reasoning-content-replay:v2\u{1f}";

pub(in crate::ai::history) fn is_deferred_plaintext_reasoning(reasoning: &str) -> bool {
    reasoning.starts_with(PERSISTED_ANSWER_REASONING_REPLAY_PREFIX)
        || reasoning.starts_with(PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX)
}

pub(in crate::ai) fn is_tool_reasoning_replay(reasoning: &str) -> bool {
    reasoning.starts_with(PERSISTED_REASONING_REPLAY_PREFIX)
        || reasoning.starts_with(PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX)
}

// Carries per-message provenance from the driver to the canonical writer,
// which stores the original text and its route in separate columns.
const RECORDED_PLAINTEXT_REASONING_PREFIX: &str =
    "\u{1e}aios:recorded-plaintext-reasoning:v1\u{1f}";

pub(in crate::ai) fn record_plaintext_reasoning_with_source(
    model: &str,
    route: Option<&str>,
    reasoning: &str,
) -> Option<String> {
    if reasoning.is_empty() {
        return None;
    }
    Some(match route {
        Some(route) => encode_plaintext_reasoning_replay(
            RECORDED_PLAINTEXT_REASONING_PREFIX,
            model,
            Some(route),
            reasoning,
        ),
        None => reasoning.to_owned(),
    })
}

#[derive(serde::Deserialize)]
pub(in crate::ai::history) struct RecordedPlaintextReasoning {
    pub(in crate::ai::history) model: String,
    pub(in crate::ai::history) route: String,
    pub(in crate::ai::history) reasoning: String,
}

pub(in crate::ai::history) fn decode_recorded_plaintext_reasoning(
    encoded: &str,
) -> Option<RecordedPlaintextReasoning> {
    serde_json::from_str(encoded.strip_prefix(RECORDED_PLAINTEXT_REASONING_PREFIX)?).ok()
}

fn encode_plaintext_reasoning_replay(
    prefix: &str,
    model: &str,
    route: Option<&str>,
    reasoning: &str,
) -> String {
    let mut payload = serde_json::json!({ "model": model, "reasoning": reasoning });
    if let Some(route) = route {
        payload["route"] = Value::String(route.to_owned());
    }
    format!("{prefix}{payload}")
}

#[derive(Clone, Copy, Default)]
enum PlaintextReasoningReplay<'a> {
    #[default]
    Disabled,
    #[cfg(test)]
    ToolCalls(&'a str, &'a str),
    AllAssistant(&'a str, &'a str),
}

impl<'a> PlaintextReasoningReplay<'a> {
    fn for_source(model: &'a str, route: Option<&'a str>) -> Self {
        // Replay policy is evaluated for the destination on each request.
        // Snapshot rebuilds must preserve provenance through registry changes.
        route.map_or(Self::Disabled, |route| Self::AllAssistant(model, route))
    }

    fn encode(self, has_tool_calls: bool, reasoning: &str) -> Option<String> {
        match self {
            #[cfg(test)]
            Self::ToolCalls(model, route) if has_tool_calls => {
                Some(encode_route_bound_reasoning(model, route, true, reasoning))
            }
            Self::AllAssistant(model, route) => Some(encode_plaintext_reasoning_replay(
                if has_tool_calls {
                    PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX
                } else {
                    PERSISTED_ANSWER_REASONING_REPLAY_PREFIX
                },
                model,
                Some(route),
                reasoning,
            )),
            _ => None,
        }
    }
}

#[cfg(test)]
pub(in crate::ai) fn decode_reasoning_replay_for_model(
    model: &str,
    encoded: &str,
) -> Option<String> {
    let route = plaintext_reasoning_route_for_test(model)?;
    decode_reasoning_replay_for_request(model, Some(&route), encoded)
}

#[cfg(test)]
pub(in crate::ai) fn plaintext_reasoning_route_for_test(model: &str) -> Option<String> {
    crate::ai::models::plaintext_reasoning_route(
        &crate::ai::models::request_model_name(model),
        &crate::ai::models::endpoint_for_model(model, ""),
    )
}

pub(in crate::ai) fn decode_reasoning_replay_for_request(
    model: &str,
    route: Option<&str>,
    encoded: &str,
) -> Option<String> {
    let payload = encoded
        .strip_prefix(PERSISTED_REASONING_REPLAY_PREFIX)
        .or_else(|| encoded.strip_prefix(PERSISTED_DEFERRED_TOOL_REASONING_REPLAY_PREFIX))
        .or_else(|| encoded.strip_prefix(PERSISTED_ANSWER_REASONING_REPLAY_PREFIX))?;
    let payload: Value = serde_json::from_str(payload).ok()?;
    let source_model = payload.get("model")?.as_str()?;
    if payload.get("route")?.as_str()? != route?
        || !crate::ai::model_names::same_replay_model(source_model, model)
    {
        return None;
    }
    Some(payload.get("reasoning")?.as_str()?.to_owned())
}

/// Replay prefix for encrypted reasoning under the Responses protocol. Kept
/// separate from exact-replay (`PERSISTED_REASONING_REPLAY_PREFIX`) because the
/// payload shapes differ: exact stores a plaintext reasoning string; encrypted
/// stores the reasoning output-item delivered by the provider (a JSON array with
/// `encrypted_content`). Separate prefixes prevent the request side from mixing
/// the two payload kinds and let the compaction/sanitize layers handle both with
/// the same "keep if marked" rule.
pub(in crate::ai) const PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX: &str =
    "\u{1e}aios:reasoning-encrypted-replay:v1\u{1f}";

/// Whether this reasoning payload is persisted replay state. Compaction and
/// truncation keep marked plaintext and encrypted payloads intact so the
/// request layer can recover the original provider data.
pub(in crate::ai) fn is_persisted_reasoning_replay(reasoning: &str) -> bool {
    is_tool_reasoning_replay(reasoning)
        || reasoning.starts_with(PERSISTED_ANSWER_REASONING_REPLAY_PREFIX)
        || reasoning.starts_with(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX)
}

/// Runtime switch for cross-turn encrypted reasoning replay. Enabled unless
/// `AIOS_DISABLE_ENCRYPTED_REPLAY` has a nonempty value other than "0".
pub(in crate::ai) fn encrypted_reasoning_replay_runtime_enabled() -> bool {
    std::env::var("AIOS_DISABLE_ENCRYPTED_REPLAY")
        .map(|v| v.trim().is_empty() || v == "0")
        .unwrap_or(true)
}

/// Encode the encrypted reasoning items captured this turn, together with the
/// originating model and backing-resource identity, into a single string for
/// persisting into `reasoning_content`. Carries a model marker: when
/// switching/falling back to another model, request-side decoding drops it on
/// model mismatch, avoiding feeding model A's encrypted state to model B (the
/// provider would 400). `endpoint_identity` is the non-secret identity of the
/// endpoint that served the request (see `models::endpoint_resource_identity`);
/// it is omitted when it cannot be derived, which emits the v1 marker shape that
/// predates endpoint binding, so such a payload keeps the model-only replay rule.
pub(in crate::ai) fn encode_encrypted_reasoning_replay_state(
    model: &str,
    endpoint_identity: Option<&str>,
    items: &[Value],
) -> String {
    let (items, layout) = crate::ai::request_protocol::replay::split_layout(items);
    let mut payload = serde_json::json!({ "model": model, "items": items });
    // Older readers ignore the sibling field and replay only wire items.
    if let Some(layout) = layout {
        payload["layout"] = layout.clone();
    }
    if let Some(identity) = endpoint_identity
        && let Some(object) = payload.as_object_mut()
    {
        object.insert("endpoint".to_string(), Value::String(identity.to_string()));
    }
    format!("{PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX}{payload}")
}

/// Read just the layout when durable reasoning replay is disabled. Serde skips
/// the items field without materializing any plaintext or encrypted reasoning.
pub(in crate::ai) fn decode_response_layout_for_model(
    model: &str,
    endpoint_identity: Option<&str>,
    encoded: &str,
) -> Option<Vec<Value>> {
    #[derive(serde::Deserialize)]
    struct LayoutMarker {
        model: String,
        endpoint: Option<String>,
        layout: Option<Value>,
    }
    let marker: LayoutMarker =
        serde_json::from_str(encoded.strip_prefix(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX)?)
            .ok()?;
    if !replay_route_matches(
        &marker.model,
        marker.endpoint.as_deref(),
        model,
        endpoint_identity,
    ) {
        return None;
    }
    let mut items = Vec::new();
    crate::ai::request_protocol::replay::restore_layout(&mut items, &marker.layout?);
    Some(items)
}

fn replay_route_matches(
    stored_model: &str,
    stored_endpoint: Option<&str>,
    model: &str,
    endpoint: Option<&str>,
) -> bool {
    stored_model == model
        && stored_endpoint
            .zip(endpoint)
            .is_none_or(|(stored, current)| stored == current)
}

/// Decode encrypted reasoning items from the persisted `reasoning_content`.
/// Returns them only when the originating model inside the marker matches the
/// current request model; otherwise returns `None` (no cross-model replay).
///
/// The marker also records the backing-resource identity of the endpoint that
/// produced the items. When both the marker and `endpoint_identity` carry one
/// and they differ, the items were created by another resource and the
/// provider rejects them (400 `modelhub_err_code_-4003` "created under a
/// different Azure OpenAI resource"), so decoding returns `None`. Markers
/// written before the field existed (v1) carry no identity and keep replaying;
/// an unknown current identity likewise keeps replaying rather than silently
/// dropping continuation state.
///
/// The identity hashes only the endpoint URL (scheme, host, port, path), so
/// this check catches endpoint changes and nothing more: several backing
/// resources served behind one gateway URL share one identity, and their items
/// still decode here. That case is covered by the request-side repair, which
/// drops replay tiers when the provider rejects them as cross-resource.
pub(in crate::ai) fn decode_encrypted_reasoning_replay_for_model(
    model: &str,
    endpoint_identity: Option<&str>,
    encoded: &str,
) -> Option<Vec<Value>> {
    let payload = encoded.strip_prefix(PERSISTED_ENCRYPTED_REASONING_REPLAY_PREFIX)?;
    let payload: Value = serde_json::from_str(payload).ok()?;
    if !replay_route_matches(
        payload.get("model")?.as_str()?,
        payload.get("endpoint").and_then(Value::as_str),
        model,
        endpoint_identity,
    ) {
        return None;
    }
    let mut items: Vec<Value> = payload.get("items")?.as_array()?.to_vec();
    // The gateway re-delivers the same reasoning resource twice — `.added`
    // (partial payload) and `.done` (full payload). The pre-fix accumulator
    // deduped by all-fields equality and failed to converge, so history may hold
    // two entries with the same id. Dedupe by id, keeping the later one (`.done`
    // is the protocol's final authoritative state); otherwise replay emits the
    // same resource id twice and modelhub returns 400 (-4003 Duplicate item found).
    dedup_reasoning_items_by_id(&mut items);
    if let Some(layout) = payload.get("layout") {
        crate::ai::request_protocol::replay::restore_layout(&mut items, layout);
    }
    Some(items)
}

/// Converge reasoning items by `id`: keep the later entry for the same resource.
///
/// The gateway re-delivers the same reasoning resource twice — `.added` (partial
/// payload) and `.done` (full payload); same id, different content, so
/// all-fields-equality dedup judges them unequal and leaves duplicate ids behind.
/// Replay then emits the same resource id twice and modelhub returns 400 (-4003
/// Duplicate item found). Converge by id here and keep the later entry: within a
/// stream `.done` always follows `.added` and is the protocol's final
/// authoritative state (carrying the full payload), so last-writer-wins naturally
/// picks it. Items without an `id` are never merged (keep all of them to avoid
/// wrong deletions).
pub(in crate::ai) fn dedup_reasoning_items_by_id(items: &mut Vec<Value>) {
    let mut deduped: Vec<Value> = Vec::with_capacity(items.len());
    for item in items.drain(..) {
        let id = item.get("id").cloned();
        match deduped
            .iter_mut()
            .find(|existing| id.is_some() && existing.get("id") == id.as_ref())
        {
            Some(existing) => *existing = item,
            None => deduped.push(item),
        }
    }
    *items = deduped;
}

#[cfg(test)]
pub(in crate::ai) fn sanitize_message_for_persisted_history_inner(
    message: &Message,
    replay_source: (&str, &str),
) -> Message {
    sanitize_owned_message_for_persisted_history(
        message.clone(),
        PlaintextReasoningReplay::ToolCalls(replay_source.0, replay_source.1),
    )
}

fn sanitize_owned_message_for_persisted_history(
    mut sanitized: Message,
    replay: PlaintextReasoningReplay<'_>,
) -> Message {
    sanitize_owned_message_with_narration_cap(
        &mut sanitized,
        replay,
        PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS,
    );
    sanitized
}

fn sanitize_owned_message_with_narration_cap(
    sanitized: &mut Message,
    replay: PlaintextReasoningReplay<'_>,
    narration_cap_chars: usize,
) {
    if sanitized.role != "assistant" {
        return;
    }
    // Request diagnostics are display-only. Other runtime provenance can be
    // needed by request normalization and must never become a replay marker.
    if crate::ai::history::request_error_detail(sanitized).is_some() {
        sanitized.reasoning_content = None;
    } else if crate::ai::history::has_runtime_message_metadata(sanitized) {
        return;
    }

    // Preserve bounded narration and protocol continuation state across turns:
    // - Unmarked `reasoning_content` is hidden reasoning and is never copied
    //   into visible body text. Marked continuation state stays intact; when
    //   the provider only needs the field shape, requests fill an empty string.
    // - Preserve visible tool-call narration so `tool_groups::plan_tool_call_group_fold`
    //   can use it as a checkpoint. If no narration was emitted, the folder
    //   reconstructs tool activity from calls instead of copying hidden reasoning.
    //
    let has_tool_calls = sanitized
        .tool_calls
        .as_ref()
        .is_some_and(|tool_calls| !tool_calls.is_empty());
    if has_tool_calls {
        let capped = match &sanitized.content {
            Value::Null => String::new(),
            Value::String(text) => truncate_head_tail_marked(text, narration_cap_chars),
            other => truncate_head_tail_marked(&value_to_string(other), narration_cap_chars),
        };
        sanitized.content = Value::String(capped);
    }
    if let Some(reasoning) = sanitized.reasoning_content.as_deref() {
        if is_persisted_reasoning_replay(reasoning) {
            if !has_tool_calls && is_tool_reasoning_replay(reasoning) {
                sanitized.reasoning_content = None;
            }
        } else {
            sanitized.reasoning_content = replay.encode(has_tool_calls, reasoning);
        }
    }
}

/// Rows read back from canonical history, with per-row reasoning provenance.
/// Sanitized with the recent-window narration policy: the tail tool groups keep
/// their narration up to the recent cap, older ones the tight cap.
pub(in crate::ai) fn sanitize_projected_canonical_rows(
    mut rows: Vec<(Message, Option<String>, Option<String>)>,
) -> Vec<Message> {
    for index in 0..rows.len() {
        let (head, tail) = rows.split_at_mut(index + 1);
        let message = &mut head[index].0;
        let Some(calls) = message
            .tool_calls
            .as_deref()
            .filter(|calls| message.role == "assistant" && !calls.is_empty())
        else {
            continue;
        };
        // Request normalization pairs only consecutive tool results with a
        // valid function and identical ID. Prefix locators are hoisted out of
        // the body when the request's system prompt is assembled.
        let has_matching_result = tail
            .iter()
            .map(|(message, _, _)| message)
            .filter(|message| {
                !crate::ai::history::is_retired_change_set_metadata(message)
                    && !crate::ai::history::is_request_checkpoint_marker(message)
                    && !crate::ai::history::is_query_memory_index_note(message)
            })
            .take_while(|message| message.role == "tool")
            .filter_map(|message| message.tool_call_id.as_deref())
            .any(|id| {
                calls
                    .iter()
                    .any(|call| call.id == id && call.has_valid_replay_function_name())
            });
        if !has_matching_result {
            if message.content_is_effectively_empty() {
                // Leave the boundary for request repair so orphan results
                // cannot attach to a preceding call batch.
                message.reasoning_content = None;
            } else {
                // Keep the visible answer uncapped and classify its reasoning
                // under the answer replay policy before billing or compaction.
                message.tool_calls = None;
            }
        }
    }
    // Borrowing pass: the protected window is computed without cloning the
    // row bodies (tool results can be large). Members include the assistant
    // anchor, which is the message carrying the narration.
    let protected = super::tool_groups::recent_tool_group_member_indices_from(
        rows.iter().map(|(message, _, _)| message),
        super::KEEP_RECENT_TOOL_GROUPS,
    );
    rows.into_iter()
        .enumerate()
        .map(|(index, (mut message, source_model, source_route))| {
            let replay = source_model
                .as_deref()
                .filter(|_| message.role == "assistant" && message.reasoning_content.is_some())
                .map(|model| PlaintextReasoningReplay::for_source(model, source_route.as_deref()))
                .unwrap_or_default();
            sanitize_owned_message_with_narration_cap(
                &mut message,
                replay,
                narration_cap_for(&protected, index),
            );
            message
        })
        .collect()
}

fn narration_cap_for(protected: &rustc_hash::FxHashSet<usize>, index: usize) -> usize {
    if protected.contains(&index) {
        PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_RECENT_MAX_CHARS
    } else {
        PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS
    }
}

pub(in crate::ai) fn sanitize_message_for_persisted_history(message: &Message) -> Message {
    sanitize_owned_message_for_persisted_history(message.clone(), PlaintextReasoningReplay::Disabled)
}

/// Build test fixtures for sources that advertise plaintext replay. Canonical
/// rebuilds instead use the recorded route regardless of current policy.
#[cfg(test)]
pub(in crate::ai) fn sanitize_message_for_persisted_history_for_model(
    model: &str,
    message: &Message,
) -> Message {
    let endpoint = crate::ai::models::endpoint_for_model(model, "");
    let policy = crate::ai::models::reasoning_replay_policy(model, &endpoint);
    let route = plaintext_reasoning_route_for_test(model);
    let replay = match route.as_deref() {
        Some(route) if policy.answer_replay_with_thinking_and_tools => {
            PlaintextReasoningReplay::AllAssistant(model, route)
        }
        Some(route) if policy.tool_call_replay.enabled(true) => {
            PlaintextReasoningReplay::ToolCalls(model, route)
        }
        _ => PlaintextReasoningReplay::Disabled,
    };
    sanitize_owned_message_for_persisted_history(message.clone(), replay)
}

/// Model-facing sanitize with an explicit narration cap.
///
/// The in-memory request projection keeps recent tool-group narration at the
/// wide cap and tightens it later, once the group leaves the recent window
/// ([`tighten_narration_outside_recent_window`]); the persisted copy always
/// uses the tight cap.
pub(in crate::ai) fn sanitize_message_for_persisted_history_with_narration_cap(
    message: &Message,
    narration_cap_chars: usize,
) -> Message {
    let mut sanitized = message.clone();
    sanitize_owned_message_with_narration_cap(
        &mut sanitized,
        PlaintextReasoningReplay::Disabled,
        narration_cap_chars,
    );
    sanitized
}

/// Tighten the narration of the newest tool group that has left the recent
/// window.
///
/// In-memory projections keep the most recent groups at the wide cap; as new
/// rounds append, exactly one group leaves the window per round. Capping just
/// that group is O(window), and every group is tightened at most once, so old
/// narration converges to the persisted cap without re-walking the turn.
pub(in crate::ai) fn tighten_narration_outside_recent_window(messages: &mut [Message]) {
    let mut remaining_recent = super::KEEP_RECENT_TOOL_GROUPS;
    let leaving = (0..messages.len()).rev().find(|&index| {
        let message = &messages[index];
        if message.role != "assistant"
            || message
                .tool_calls
                .as_ref()
                .is_none_or(|tool_calls| tool_calls.is_empty())
        {
            return false;
        }
        if remaining_recent > 0 {
            remaining_recent -= 1;
            return false;
        }
        true
    });
    let Some(index) = leaving else {
        return;
    };
    let message = &mut messages[index];
    if let Value::String(text) = &message.content
        && text.chars().count() > PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS
    {
        message.content = Value::String(truncate_head_tail_marked(
            text,
            PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS,
        ));
    }
}

pub(in crate::ai) fn sanitize_persisted_history_messages(messages: Vec<Message>) -> Vec<Message> {
    let messages = coalesce_accumulated_summary_notes(messages);
    messages
        .into_iter()
        // Only reasoning carrying the internal marker is continuation state that
        // the runtime explicitly kept according to model capability; legacy
        // history, imported files, and bare reasoning from other models are still
        // dropped per the original policy.
        .map(|message| {
            sanitize_owned_message_for_persisted_history(message, PlaintextReasoningReplay::Disabled)
        })
        .collect()
}

/// Merge legacy summary bodies and duplicate archive pointers while preserving
/// source-bound increments.
///
/// Folding policy:
/// - **Legacy summary notes**: dedupe and concatenate each body (header stripped)
///   in original order into **one** note at the first legacy summary/archive slot.
/// - **Archive-pointer notes**: keep only one when contents are identical, keep
///   all when they differ, placed right after the merged summary — avoids losing
///   back-references to other archive files when importing/migrating sessions.
/// - All other messages are kept verbatim and in order (non-summary/archive
///   messages are never touched).
/// - Source-bound increments stay separate and verbatim: concatenating their
///   bodies would destroy record boundaries and obscure chronological provenance.
///
/// Fold only when there is more than one summary or identical archive pointers
/// exist, avoiding pointless rewriting of healthy history (when the return value
/// equals the input entry by entry, the caller's `compacted == messages` check
/// skips persisting).
pub(in crate::ai) fn coalesce_accumulated_summary_notes(messages: Vec<Message>) -> Vec<Message> {
    let legacy_summary = |m: &Message| is_summary_message(m) && !is_incremental_summary(m);
    let summary_count = messages.iter().filter(|m| legacy_summary(m)).count();
    let mut seen_archive_texts = rustc_hash::FxHashSet::default();
    let has_duplicate_archive = messages
        .iter()
        .filter(|m| is_archive_note_message(m))
        .map(|m| value_to_string(&m.content))
        .any(|text| !seen_archive_texts.insert(text));
    if summary_count <= 1 && !has_duplicate_archive {
        return messages;
    }

    // Merge legacy summary bodies and dedupe archive pointers with identical
    // content; both keep their original order.
    let mut merged_bodies: Vec<String> = Vec::new();
    let mut seen_summary_bodies = rustc_hash::FxHashSet::<String>::default();
    let mut first_summary_role: Option<String> = None;
    let mut archive_notes: Vec<Message> = Vec::new();
    let mut seen_archive_texts = rustc_hash::FxHashSet::default();
    for m in &messages {
        if legacy_summary(m) {
            if first_summary_role.is_none() {
                first_summary_role = Some(m.role.clone());
            }
            let text = value_to_string(&m.content);
            let body = automatic_summary_body(&text).unwrap_or_else(|| text.trim());
            let body = body.trim();
            if !body.is_empty() && !seen_summary_bodies.contains(body) {
                seen_summary_bodies.insert(body.to_string());
                merged_bodies.push(body.to_string());
            }
        } else if is_archive_note_message(m) {
            let text = value_to_string(&m.content);
            if seen_archive_texts.insert(text) {
                archive_notes.push(m.clone());
            }
        }
    }

    let mut merged_summary = if merged_bodies.is_empty() {
        None
    } else {
        Some(Message {
            role: first_summary_role.unwrap_or_else(|| ROLE_INTERNAL_NOTE.to_string()),
            content: Value::String(format!(
                "长期记忆摘要（压缩保留）:\n{}",
                merged_bodies.join("\n")
            )),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        })
    };

    // Rebuild the sequence: put the merged summary plus deduped archive pointers
    // at the position of "the first summary/archive note", drop the other
    // summary/archive notes, and keep every other message as-is.
    let mut out = Vec::with_capacity(messages.len());
    let mut inserted = false;
    for m in messages {
        if legacy_summary(&m) || is_archive_note_message(&m) {
            if !inserted {
                if let Some(summary) = merged_summary.take() {
                    out.push(summary);
                }
                out.append(&mut archive_notes);
                inserted = true;
            }
            // Remaining summaries and already-collected archive notes are dropped.
        } else {
            out.push(m);
        }
    }
    out
}

pub(in crate::ai) fn is_summary_or_archive_note(m: &Message) -> bool {
    is_summary_message(m) || is_archive_note_message(m)
}

pub(in crate::ai) fn is_archive_note_message(m: &Message) -> bool {
    is_system_like_role(&m.role) && is_archive_note_text(&value_to_string(&m.content))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::types::{FunctionCall, ToolCall};

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.to_string(),
            content: Value::String(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn plain_answer_replay_stays_out_of_history_summary_input() {
        let model = "synthetic-deepseek";
        let route = plaintext_reasoning_route_for_test(model).unwrap();
        let mut answer = message("assistant", "Visible answer");
        answer.reasoning_content = Some("provider-only reasoning".into());
        sanitize_owned_message_with_narration_cap(
            &mut answer,
            PlaintextReasoningReplay::AllAssistant(model, &route),
            PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS,
        );
        let projected = sanitize_persisted_history_messages(vec![answer]);
        let encoded = projected[0]
            .reasoning_content
            .as_deref()
            .expect("answer replay must survive snapshot sanitization");
        assert_eq!(
            decode_reasoning_replay_for_model(model, encoded).as_deref(),
            Some("provider-only reasoning")
        );

        let summary = super::super::summary_input::build_summary_history_input(&projected, 1_000);
        assert!(summary.contains("Visible answer"));
        assert!(!summary.contains("provider-only reasoning"));
        assert!(!summary.contains(PERSISTED_ANSWER_REASONING_REPLAY_PREFIX));
    }

    #[test]
    fn plain_encrypted_reasoning_marker_survives_persist_sanitize() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model = crate::ai::model_names::all()
            .iter()
            .find(|entry| entry.reasoning_encrypted_replay)
            .expect("registry must contain an encrypted replay model")
            .key
            .clone();
        let marker = encode_encrypted_reasoning_replay_state(
            &model,
            None,
            &[
                serde_json::json!({"type":"reasoning", "id":"rs_plain", "encrypted_content":"x".repeat(4_000)}),
            ],
        );
        for calls in [None, Some(vec![])] {
            for reasoning in [
                marker.clone(),
                "unmarked plaintext".to_string(),
                encode_reasoning_replay_state(&model, "exact plain"),
            ] {
                let mut assistant = message("assistant", "full final answer");
                assistant.tool_calls = calls.clone();
                assistant.reasoning_content = Some(reasoning.clone());
                let expected = (reasoning == marker).then_some(marker.as_str());
                let sanitized = sanitize_message_for_persisted_history(&assistant);
                assert_eq!(sanitized.reasoning_content.as_deref(), expected);
                assert_eq!(sanitized.content, assistant.content);
                assert_eq!(sanitized.tool_calls, calls);
                assert_eq!(
                    sanitize_message_for_persisted_history_for_model(&model, &assistant),
                    sanitized
                );
                assert_eq!(
                    sanitize_persisted_history_messages(vec![assistant]),
                    vec![sanitized.clone()]
                );
                assert_eq!(
                    sanitize_message_for_persisted_history(&sanitized),
                    sanitized
                );
            }
        }
    }

    #[test]
    fn consuming_history_paths_reuse_existing_payload_allocations() {
        let messages = vec![
            message("system", "stable rules"),
            message("user", "latest request"),
        ];
        let expected = messages.clone();
        let pointers = messages
            .iter()
            .map(|message| message.content.as_str().unwrap().as_ptr())
            .collect::<Vec<_>>();
        let outcome = compress_messages_for_context_with_outcome(
            messages,
            100_000,
            usize::MAX,
            400,
            None,
            None,
        );
        assert_eq!(outcome.status, ContextCompressionStatus::Complete);
        assert_eq!(outcome.messages, expected);
        for (message, pointer) in outcome.messages.iter().zip(&pointers) {
            assert_eq!(message.content.as_str().unwrap().as_ptr(), *pointer);
        }
        let sanitized = sanitize_persisted_history_messages(outcome.messages);
        assert_eq!(sanitized, expected);
        for (message, pointer) in sanitized.iter().zip(&pointers) {
            assert_eq!(message.content.as_str().unwrap().as_ptr(), *pointer);
        }

        let mut assistant = message("assistant", &"narration 支付 ".repeat(100));
        assistant.tool_calls = Some(vec![ToolCall {
            id: "call-1".to_string(),
            tool_type: "function".to_string(),
            function: FunctionCall {
                name: "apply_patch".to_string(),
                arguments: "patch evidence ".repeat(1_000),
            },
        }]);
        assistant.reasoning_content = Some(encode_reasoning_replay_state("model", "replay state"));
        let arguments_pointer = assistant.tool_calls.as_ref().unwrap()[0]
            .function
            .arguments
            .as_ptr();
        let replay_pointer = assistant.reasoning_content.as_ref().unwrap().as_ptr();
        let expected =
            sanitize_message_for_persisted_history_inner(&assistant, ("already-tagged", "route"));
        let sanitized = sanitize_persisted_history_messages(vec![assistant]);
        assert_eq!(sanitized, vec![expected]);
        // Capped narration keeps both ends and marks the elision, so the model
        // can tell it was cut and still sees its latest conclusion.
        let capped_narration = sanitized[0].content.as_str().unwrap();
        assert_eq!(
            capped_narration.chars().count(),
            PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS
        );
        assert!(capped_narration.contains("[truncated "));
        assert!(capped_narration.starts_with("narration 支付 "));
        assert!(capped_narration.ends_with("narration 支付 "));
        assert_eq!(
            sanitized[0].tool_calls.as_ref().unwrap()[0]
                .function
                .arguments
                .as_ptr(),
            arguments_pointer
        );
        assert_eq!(
            sanitized[0].reasoning_content.as_ref().unwrap().as_ptr(),
            replay_pointer
        );
    }

    #[test]
    fn recent_tool_group_narration_keeps_its_full_window() {
        // One group more than the protected window: the newest group keeps its
        // narration while the oldest is still capped tightly.
        let mut messages = Vec::new();
        for group in 0..=super::super::KEEP_RECENT_TOOL_GROUPS {
            let call_id = format!("call-{group}");
            let mut assistant =
                message("assistant", &format!("group {group}: {}", "n".repeat(2_000)));
            assistant.tool_calls = Some(vec![ToolCall {
                id: call_id.clone(),
                tool_type: "function".to_string(),
                function: FunctionCall {
                    name: "execute_command".to_string(),
                    arguments: "{}".to_string(),
                },
            }]);
            messages.push(assistant);
            let mut result = message("tool", "ok");
            result.tool_call_id = Some(call_id);
            messages.push(result);
        }
        let sanitized = sanitize_projected_canonical_rows(
            messages
                .into_iter()
                .map(|message| (message, None, None))
                .collect(),
        );
        let newest = sanitized[sanitized.len() - 2].content.as_str().unwrap();
        assert!(newest.chars().count() > PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS);
        let oldest = sanitized[0].content.as_str().unwrap();
        assert_eq!(
            oldest.chars().count(),
            PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS
        );
    }

    #[test]
    fn tighten_caps_only_the_group_leaving_the_recent_window() {
        let total_groups = super::super::KEEP_RECENT_TOOL_GROUPS + 1;
        let mut messages = Vec::new();
        let mut full_narration = Vec::new();
        for group in 0..total_groups {
            let call_id = format!("call-{group}");
            let narration = format!("group {group}: {}", "n".repeat(2_000));
            full_narration.push(narration.chars().count());
            let mut assistant = message("assistant", &narration);
            assistant.tool_calls = Some(vec![ToolCall {
                id: call_id.clone(),
                tool_type: "function".to_string(),
                function: FunctionCall {
                    name: "execute_command".to_string(),
                    arguments: "{}".to_string(),
                },
            }]);
            messages.push(assistant);
            let mut result = message("tool", "ok");
            result.tool_call_id = Some(call_id);
            messages.push(result);
            // Mimic the append path: tighten after every completed round.
            tighten_narration_outside_recent_window(&mut messages);
        }
        let narration_len =
            |message: &Message| message.content.as_str().map_or(0, |text| text.chars().count());
        // The first group left the window when the last group appended.
        assert_eq!(
            narration_len(&messages[0]),
            PERSISTED_TOOL_CALL_ASSISTANT_NARRATION_MAX_CHARS
        );
        // Everything still inside the window keeps its full narration.
        for group in 1..total_groups {
            assert_eq!(narration_len(&messages[group * 2]), full_narration[group]);
        }
    }

    #[test]
    fn context_compression_moves_recent_tail_after_archive_commit() {
        let dir = std::env::temp_dir().join(format!("ai-owned-context-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let messages = vec![
            message("system", "stable rules"),
            message("user", "older request"),
            message("assistant", "older response"),
            message("user", "latest request"),
        ];
        let recent = messages.last().unwrap().clone();
        let pointer = messages.last().unwrap().content.as_str().unwrap().as_ptr();
        let outcome = compress_messages_for_context_with_outcome(
            messages,
            100_000,
            1,
            0,
            Some(dir.clone()),
            None,
        );
        assert_eq!(outcome.status, ContextCompressionStatus::Complete);
        assert_eq!(
            outcome.messages.first(),
            Some(&message("system", "stable rules"))
        );
        assert_eq!(outcome.messages.last(), Some(&recent));
        assert_eq!(
            outcome
                .messages
                .last()
                .unwrap()
                .content
                .as_str()
                .unwrap()
                .as_ptr(),
            pointer
        );
        assert!(outcome.messages.iter().any(is_archive_note_message));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
