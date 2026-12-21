//! Pre-execution gating of tool calls: scoped-instruction preflight
//! targets, rejection reasons, and deduplication of repeated read-only and
//! knowledge-search calls.

use super::*;
use std::rc::Rc;

#[derive(Clone)]
pub(in crate::ai::driver::turn_runtime) enum ToolCallRejectionReason {
    NoToolHandoff,
    PatchRetryNeedsFreshRead,
    ScopedInstructionsNeedReload(Vec<PathBuf>),
}

#[cfg(test)]
pub(in crate::ai::driver::turn_runtime) fn mutation_needs_scoped_instruction_preflight(
    messages: &[Message],
    tool_calls: &[ToolCall],
) -> bool {
    !mutation_scoped_instruction_preflight_targets(messages, tool_calls).is_empty()
}

pub(in crate::ai::driver::turn_runtime) fn mutation_scoped_instruction_preflight_targets(
    messages: &[Message],
    tool_calls: &[ToolCall],
) -> Vec<PathBuf> {
    let targets = crate::ai::driver::turn_runtime::iteration::project_instruction_target_paths_from_tool_calls(
        tool_calls, false,
    );
    if targets.is_empty() {
        return Vec::new();
    }
    let system_prompt = messages
        .first()
        .and_then(|message| message.content.as_str())
        .unwrap_or_default();
    if crate::ai::driver::skill_runtime::scoped_project_instructions_missing(
        system_prompt,
        &targets,
    ) {
        targets
    } else {
        Vec::new()
    }
}

pub(in crate::ai::driver::turn_runtime) fn reject_tool_calls(
    tool_calls: &[ToolCall],
    reason: ToolCallRejectionReason,
) -> ExecuteToolCallsResult {
    ExecuteToolCallsResult {
        executed_tool_calls: tool_calls.to_vec(),
        tool_results: tool_calls
            .iter()
            .map(|tool_call| crate::ai::types::ToolResult {
                task_report: None,
                tool_call_id: tool_call.id.clone(),
                content: rejected_tool_call_message(&tool_call.function.name, reason.clone()),
            })
            .collect(),
        cached_hits: vec![false; tool_calls.len()],
        // One slot per call: result recording zips these per-call vectors, so
        // a shorter one would silently drop every rejection message and leave
        // the model with unanswered tool calls.
        execution_outcomes: vec![None; tool_calls.len()],
        pre_dispatch_error_ids: Default::default(),
        had_error: true,
    }
}

/// Stable lead of the recoverable pre-execution pauses.
///
/// The final-response gate detects "a paused call that was never retried" from
/// the tool record, so it must recognize these replies by text; the message
/// builders and that matcher read the same constants so the two cannot drift.
pub(in crate::ai::driver::turn_runtime) const SCOPED_INSTRUCTIONS_PAUSE_PREFIX: &str =
    "was paused before execution because target-scoped project instructions were not loaded yet";
pub(in crate::ai::driver::turn_runtime) const PATCH_RETRY_PAUSE_PREFIX: &str =
    "apply_patch retry blocked";

pub(in crate::ai::driver::turn_runtime) fn rejected_tool_call_message(
    tool_name: &str,
    reason: ToolCallRejectionReason,
) -> String {
    match reason {
        ToolCallRejectionReason::NoToolHandoff => format!(
            "Error: tool calls are disabled in no-tool handoff mode for this turn. \
Do not call '{tool_name}' again; instead summarize confirmed facts, answer what you can, and explain the remaining work / blockers / next steps."
        ),
        ToolCallRejectionReason::PatchRetryNeedsFreshRead => format!(
            "Error: {PATCH_RETRY_PAUSE_PREFIX}. The previous patch for this file failed with `ambiguous patch`, so the matched text was not unique. \
Do NOT retry patches in this batch — doing so will only fail again. Required recovery steps: (1) call `read_file` on the SAME target path with use_line_numbers=false to get the current raw file content (no line-number prefixes, so you can copy exact text into the patch); (2) copy context lines DIRECTLY from that fresh output, including function names or distinctive surrounding lines to ensure each hunk matches exactly ONE location; (3) call `apply_patch` only in a LATER tool round after you have successfully read the file."
        ),
        ToolCallRejectionReason::ScopedInstructionsNeedReload(targets) => {
            let joined = |items: Vec<String>| items.join(", ");
            let target_list = joined(
                targets
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>(),
            );
            // The pause is decided on the mutation targets, but the rules the
            // model is asked to review live in the instruction documents those
            // targets resolve to. Labelling the targets themselves as
            // "instruction documents" sends the caller looking for rules inside
            // the source file it was about to commit, so name each list for what
            // it is.
            let docs =
                crate::ai::agents::load_scoped_project_instruction_docs_for_targets(&targets);
            let doc_line = if docs.is_empty() {
                String::new()
            } else {
                let doc_list = joined(docs.iter().map(|doc| doc.path.clone()).collect::<Vec<_>>());
                format!("Applicable instruction documents: {doc_list}\n")
            };
            format!(
                "Error: '{tool_name}' {SCOPED_INSTRUCTIONS_PAUSE_PREFIX}. \
Paused target(s): {target_list}\n\
{doc_line}\
No file was changed. If the runtime grants a recovery round, it will add the applicable instruction documents on the next model step; review those rules, then retry the mutation in a later tool round; do not repeat it in this batch. \
If this pause exhausts the scoped-preflight recovery budget, the runtime will stop tool calls instead: do not retry; summarize what was completed and list this mutation as remaining work."
            )
        }
    }
}

const PRESERVED_READ_STUB_PREFIX: &str = "[[PRESERVED_TOOL_OVERFLOW_STUB_V1]]";
const RAW_MESSAGE_JSON_PREFIX: &str = "raw_message_json:\n```json\n";

struct ArchivedReadAnchor {
    signature: String,
    previous_call_id: String,
    locator: String,
    window: Option<crate::ai::driver::turn_runtime::progress::ReadWindow>,
    use_line_numbers: bool,
}

/// Resolves projection pointers without making their visible text authoritative.
/// Every locator is accepted only after its saved bytes are tied back to the
/// canonical call and result. Archive reads are cached per suppression pass so a
/// folded group containing several reads is inspected only once.
struct ArchivedReadLocatorIndex<'a> {
    projection: &'a [Message],
    session_assets: Option<&'a Path>,
    archive_cache: HashMap<String, Option<Rc<str>>>,
    overflow_notes: Vec<Message>,
    overflow_loaded: bool,
}

impl<'a> ArchivedReadLocatorIndex<'a> {
    fn new(projection: &'a [Message], session_assets: Option<&'a Path>) -> Self {
        Self {
            projection,
            session_assets,
            archive_cache: HashMap::new(),
            overflow_notes: Vec::new(),
            overflow_loaded: false,
        }
    }

    fn locator_for(&mut self, call: &ToolCall, canonical_result: &str) -> Option<String> {
        let mut raw_stubs = Vec::new();
        let mut fold_archives = Vec::new();
        for message in self.projection {
            if message.role == "tool"
                && message.tool_call_id.as_deref() == Some(call.id.as_str())
                && let Some(text) = message.content.as_str()
            {
                raw_stubs.push(text.to_string());
            }
            if let Some(archive) = archived_fold_source_locator(
                message,
                &call.id,
                &call.function.name,
                &call.function.arguments,
                canonical_result,
            ) {
                fold_archives.push(archive.to_string());
            }
        }

        // A raw stub has no argument hash of its own. Require the surviving
        // projection call to identify the same invocation unambiguously; fold
        // archives perform the equivalent check against their saved messages.
        if !raw_stubs.is_empty() && !call_group_has_unique_call(self.projection, call) {
            raw_stubs.clear();
        }
        let mut locators = self.verify_candidates(call, canonical_result, raw_stubs, fold_archives);
        if locators.len() == 1 {
            return locators.pop();
        }
        if !locators.is_empty() {
            return None;
        }

        // A progressive evidence-window trim may have moved the fold note itself
        // into overflow-history.md. Its raw Message sidecar retains the same
        // content-bound provenance, so recover that note without restoring its body.
        self.load_overflow_notes();
        let fold_archives = self
            .overflow_notes
            .iter()
            .filter_map(|note| {
                archived_fold_source_locator(
                    note,
                    &call.id,
                    &call.function.name,
                    &call.function.arguments,
                    canonical_result,
                )
            })
            .collect();
        locators = self.verify_candidates(call, canonical_result, Vec::new(), fold_archives);
        (locators.len() == 1).then(|| locators.remove(0))
    }

    fn verify_candidates(
        &mut self,
        call: &ToolCall,
        canonical_result: &str,
        raw_stubs: Vec<String>,
        fold_archives: Vec<String>,
    ) -> Vec<String> {
        let mut locators = Vec::new();
        for stub in raw_stubs {
            if let Some(locator) = self.verify_raw_stub(&stub, canonical_result) {
                push_unique(&mut locators, locator);
            }
        }
        for archive in fold_archives {
            if let Some(locator) = self.verify_fold_archive(call, canonical_result, &archive) {
                push_unique(&mut locators, locator);
            }
        }
        locators
    }

    fn verify_raw_stub(&mut self, stub: &str, canonical_result: &str) -> Option<String> {
        let (locator, fingerprint) = preserved_read_stub_binding(stub)?;
        let archived = self.archive_text(locator)?;
        if archived.as_bytes() != canonical_result.as_bytes()
            || !sha256_hex(archived.as_bytes()).starts_with(fingerprint)
        {
            return None;
        }
        Some(locator.to_string())
    }

    fn verify_fold_archive(
        &mut self,
        call: &ToolCall,
        canonical_result: &str,
        fold_archive: &str,
    ) -> Option<String> {
        let archived = self.archive_text(fold_archive)?;
        let payloads = raw_message_json_payloads(&archived);
        if payloads.len() != 1 {
            return None;
        }
        let group = serde_json::from_str::<Vec<Message>>(payloads[0]).ok()?;
        if !call_group_has_unique_call(&group, call) {
            return None;
        }
        let mut results = group.iter().filter(|message| {
            message.role == "tool" && message.tool_call_id.as_deref() == Some(call.id.as_str())
        });
        let result = results.next()?.content.as_str()?;
        if results.next().is_some() {
            return None;
        }
        if result == canonical_result {
            return Some(fold_archive.to_string());
        }
        // The fold archive is a projection copy: a prior overflow pass may
        // already have replaced the full result with a more precise locator.
        self.verify_raw_stub(result, canonical_result)
    }

    fn load_overflow_notes(&mut self) {
        if self.overflow_loaded {
            return;
        }
        self.overflow_loaded = true;
        let locators = self
            .projection
            .iter()
            .filter(|message| message.role == ROLE_INTERNAL_NOTE)
            .filter_map(|message| message.content.as_str())
            .filter(|text| text.trim_start().starts_with("[archive-pointer-v2]"))
            .flat_map(|text| {
                text.lines().filter_map(|line| {
                    line.trim_start()
                        .strip_prefix("- archive_file_path: ")
                        .or_else(|| line.trim_start().strip_prefix("archive_file_path: "))
                        .map(str::trim)
                        .filter(|path| !path.is_empty())
                })
            })
            .map(str::to_string)
            .collect::<Vec<_>>();
        for locator in locators {
            let Some(archived) = self.archive_text(&locator) else {
                continue;
            };
            for payload in raw_message_json_payloads(&archived) {
                if let Ok(note) = serde_json::from_str::<Message>(payload)
                    && note.role == ROLE_INTERNAL_NOTE
                {
                    self.overflow_notes.push(note);
                }
            }
        }
    }

    fn archive_text(&mut self, locator: &str) -> Option<Rc<str>> {
        if let Some(cached) = self.archive_cache.get(locator) {
            return cached.clone();
        }
        let loaded = self
            .session_assets
            .and_then(|assets| resolve_session_archive(locator, assets))
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(Rc::<str>::from);
        self.archive_cache
            .insert(locator.to_string(), loaded.clone());
        loaded
    }
}

fn call_group_has_unique_call(messages: &[Message], call: &ToolCall) -> bool {
    let mut matching = messages
        .iter()
        .flat_map(|message| message.tool_calls.iter().flatten())
        .filter(|candidate| candidate.id == call.id);
    let Some(candidate) = matching.next() else {
        return false;
    };
    matching.next().is_none()
        && candidate.function.name == call.function.name
        && candidate.function.arguments == call.function.arguments
}

fn archived_fold_source_locator(
    note: &Message,
    call_id: &str,
    tool_name: &str,
    arguments: &str,
    result: &str,
) -> Option<String> {
    const FOLDED_TOOL_ORIGIN_PREFIX: &str = "runtime-origin:folded-tool-evidence:v1:";

    // The history module owns structural and content-hash validation. This
    // parser only reads the source binding after that validation succeeds.
    if !crate::ai::history::compress::has_valid_folded_tool_provenance(note) {
        return None;
    }
    let encoded = note
        .reasoning_content
        .as_deref()?
        .strip_prefix(FOLDED_TOOL_ORIGIN_PREFIX)?;
    let metadata = serde_json::from_str::<serde_json::Value>(encoded).ok()?;
    let source = metadata
        .get("sources")?
        .as_array()?
        .iter()
        .find(|source| source.get("id").and_then(serde_json::Value::as_str) == Some(call_id))?;
    let arguments_sha256 = sha256_hex(arguments.as_bytes());
    let result_sha256 = sha256_hex(result.as_bytes());
    if source.get("name").and_then(serde_json::Value::as_str) != Some(tool_name)
        || source
            .get("arguments_sha256")
            .and_then(serde_json::Value::as_str)
            != Some(arguments_sha256.as_str())
        || source
            .get("result_sha256")
            .and_then(serde_json::Value::as_str)
            != Some(result_sha256.as_str())
    {
        return None;
    }
    metadata
        .get("archive_file_path")?
        .as_str()
        .filter(|path| !path.is_empty())
        .map(str::to_string)
}

fn push_unique(values: &mut Vec<String>, value: String) {
    if !values.contains(&value) {
        values.push(value);
    }
}

fn resolve_session_archive(locator: &str, session_assets: &Path) -> Option<PathBuf> {
    use crate::ai::tools::storage::file_store::{
        is_bare_file_name, session_asset_for_alias, session_overflow_asset_for_bare_name,
    };

    let candidate = if locator.starts_with("session-asset:") {
        session_asset_for_alias(locator, session_assets)?
    } else if is_bare_file_name(locator) {
        session_overflow_asset_for_bare_name(locator, session_assets)?
    } else if Path::new(locator).is_absolute() {
        PathBuf::from(locator)
    } else {
        return None;
    };
    let root = session_assets.canonicalize().ok()?;
    let path = candidate.canonicalize().ok()?;
    (path.is_file() && path.starts_with(root)).then_some(path)
}

fn preserved_read_stub_binding(stub: &str) -> Option<(&str, &str)> {
    let mut lines = stub.trim_start().lines();
    if lines.next()? != PRESERVED_READ_STUB_PREFIX
        || !lines
            .next()?
            .starts_with("Output preserved for tool `read_file`")
    {
        return None;
    }
    let mut locators = lines.clone().filter_map(|line| {
        line.trim_start()
            .strip_prefix("- file_path: ")
            .map(str::trim)
            .filter(|path| !path.is_empty())
    });
    let locator = locators.next()?;
    if locators.next().is_some() {
        return None;
    }
    let fingerprint = lines.find_map(|line| {
        let rest = line.trim_start().strip_prefix("- fingerprint: sha=")?;
        let digest = rest.get(..12)?;
        (digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            && rest[12..].chars().next().is_none_or(char::is_whitespace))
        .then_some(digest)
    })?;
    Some((locator, fingerprint))
}

fn raw_message_json_payloads(mut text: &str) -> Vec<&str> {
    let mut payloads = Vec::new();
    while let Some(start) = text.find(RAW_MESSAGE_JSON_PREFIX) {
        let body = &text[start + RAW_MESSAGE_JSON_PREFIX.len()..];
        let Some(end) = body.find("\n```") else {
            break;
        };
        payloads.push(&body[..end]);
        text = &body[end + 4..];
    }
    payloads
}

fn sha256_hex(content: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(content)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn archived_read_window(
    call: &ToolCall,
    result: &Message,
) -> Option<crate::ai::driver::turn_runtime::progress::ReadWindow> {
    let round = [
        Message {
            role: "assistant".to_string(),
            content: serde_json::Value::Null,
            tool_calls: Some(vec![call.clone()]),
            tool_call_id: None,
            reasoning_content: None,
        },
        result.clone(),
    ];
    let mut windows = crate::ai::driver::turn_runtime::progress::extract_round_read_windows(&round);
    (windows.len() == 1).then(|| windows.remove(0))
}

fn read_file_uses_line_numbers(call: &ToolCall) -> Option<bool> {
    let args = serde_json::from_str::<serde_json::Value>(&call.function.arguments).ok()?;
    Some(
        crate::ai::tools::service::file::parse_read_file_window_args(&args)
            .ok()?
            .use_line_numbers,
    )
}

struct RequestedReadWindow {
    target: String,
    start: usize,
    end: usize,
    use_line_numbers: bool,
}

fn read_file_targets_session_asset(call: &ToolCall, session_assets: Option<&Path>) -> bool {
    let Ok(args) = serde_json::from_str::<serde_json::Value>(&call.function.arguments) else {
        return false;
    };
    let Ok(read_args) = crate::ai::tools::service::file::parse_read_file_window_args(&args) else {
        return false;
    };
    let path = read_args.file_path;
    if path.starts_with("session-asset:") {
        return true;
    }
    let Some(assets) = session_assets else {
        return false;
    };
    let candidate = if Path::new(path).is_absolute() {
        PathBuf::from(path)
    } else if crate::ai::tools::storage::file_store::is_bare_file_name(path) {
        let Some(path) =
            crate::ai::tools::storage::file_store::session_overflow_asset_for_bare_name(
                path, assets,
            )
        else {
            return false;
        };
        path
    } else {
        return false;
    };
    let Ok(root) = assets.canonicalize() else {
        return false;
    };
    candidate
        .canonicalize()
        .ok()
        .is_some_and(|path| path.starts_with(root))
}

fn requested_read_window(call: &ToolCall) -> Option<RequestedReadWindow> {
    let args = serde_json::from_str::<serde_json::Value>(&call.function.arguments).ok()?;
    let read_args = crate::ai::tools::service::file::parse_read_file_window_args(&args).ok()?;
    if read_args.file_path.starts_with("session-asset:") || read_args.char_offset > 0 {
        return None;
    }
    let start = usize::try_from(
        read_args
            .offset
            .max(crate::ai::tools::service::file::READ_FILE_DEFAULT_OFFSET),
    )
    .ok()?;
    let limit = usize::try_from(read_args.limit).ok()?;
    if limit == 0 {
        return None;
    }
    Some(RequestedReadWindow {
        target: crate::ai::driver::turn_runtime::progress::normalize_rescan_path(
            read_args.file_path,
        ),
        start,
        end: start.saturating_add(limit - 1),
        use_line_numbers: read_args.use_line_numbers,
    })
}

fn archived_read_file_suppression_message(
    previous_call_id: &str,
    locator: &str,
    covered_window: bool,
) -> String {
    let coverage = if covered_window {
        "the requested line window is fully covered by"
    } else {
        "the identical successful call is"
    };
    format!(
        "{DUPLICATE_READ_ONLY_SUPPRESSION_PREFIX}read_file' suppressed: {coverage} earlier call '{previous_call_id}', whose inline result was folded for context budget. Recover the saved historical result with `read_file` on `{locator}` instead of re-reading the original file. No file was read again and no archived body was reinserted."
    )
}

pub(in crate::ai::driver::turn_runtime) fn duplicate_read_only_suppressions(
    messages: &[Message],
    turn_messages: &[Message],
    tool_calls: &[ToolCall],
) -> HashMap<String, String> {
    let session_assets = crate::ai::tools::storage::file_store::current_session_assets_dir();
    duplicate_read_only_suppressions_at(
        messages,
        turn_messages,
        tool_calls,
        session_assets.as_deref(),
    )
}

#[cfg(test)]
pub(in crate::ai::driver::turn_runtime) fn duplicate_read_only_suppressions_with_assets(
    messages: &[Message],
    turn_messages: &[Message],
    tool_calls: &[ToolCall],
    session_assets: &Path,
) -> HashMap<String, String> {
    duplicate_read_only_suppressions_at(messages, turn_messages, tool_calls, Some(session_assets))
}

fn duplicate_read_only_suppressions_at(
    messages: &[Message],
    turn_messages: &[Message],
    tool_calls: &[ToolCall],
    session_assets: Option<&Path>,
) -> HashMap<String, String> {
    // If the current batch contains any call that cannot be proven read-only, the
    // order between reads and state changes cannot be guaranteed; in that case we
    // must really execute, not reuse old results.
    if tool_calls.iter().any(read_only_replay_invalidating_call) {
        return HashMap::new();
    }

    let mut archived_lookup = ArchivedReadLocatorIndex::new(messages, session_assets);
    let mut call_signatures = HashMap::new();
    let mut read_file_calls = HashMap::new();
    let mut invalidating_call_ids = HashSet::new();
    let mut seen_call_ids = HashSet::new();
    let mut seen_read_result_ids = HashSet::new();
    let mut ambiguous_read_call_ids = HashSet::new();
    let mut completed = HashMap::new();
    let mut archived_reads: Vec<ArchivedReadAnchor> = Vec::new();
    // Canonical history decides whether a call succeeded and whether later mutations
    // invalidate it. The projection supplies only a verified recovery locator.
    for message in turn_messages {
        // Synthetic user messages (image followups, etc.) are not real round boundaries
        // and must not reset the dedup state.
        if message.role == "user" && !is_runtime_synthetic_user_message(message) {
            call_signatures.clear();
            read_file_calls.clear();
            invalidating_call_ids.clear();
            seen_call_ids.clear();
            seen_read_result_ids.clear();
            ambiguous_read_call_ids.clear();
            completed.clear();
            archived_reads.clear();
            continue;
        }
        if let Some(previous_calls) = &message.tool_calls {
            for tool_call in previous_calls {
                if !seen_call_ids.insert(tool_call.id.as_str()) {
                    ambiguous_read_call_ids.insert(tool_call.id.as_str());
                    archived_reads.retain(|anchor| anchor.previous_call_id != tool_call.id);
                }
                if tool_call.function.name == "read_file" {
                    read_file_calls.insert(tool_call.id.as_str(), tool_call);
                }
                if let Some(signature) = read_only_tool_signature(tool_call) {
                    call_signatures.insert(tool_call.id.as_str(), signature);
                } else if read_only_replay_invalidating_call(tool_call) {
                    invalidating_call_ids.insert(tool_call.id.as_str());
                }
            }
        }
        if message.role == "tool"
            && let Some(call_id) = message.tool_call_id.as_deref()
        {
            if read_file_calls.contains_key(call_id) && !seen_read_result_ids.insert(call_id) {
                ambiguous_read_call_ids.insert(call_id);
                archived_reads.retain(|anchor| anchor.previous_call_id != call_id);
            }
            // Failure does not imply no side effects: a shell command may write a file
            // before exiting non-zero. Any unregistered call that returns conservatively
            // invalidates old snapshots.
            if invalidating_call_ids.contains(call_id) {
                completed.clear();
                archived_reads.clear();
                continue;
            }
            let Some(signature) = call_signatures.get(call_id) else {
                continue;
            };
            if !tool_result_completed_successfully(&message.content) {
                continue;
            }
            if tool_result_is_available_verbatim(messages, call_id, &message.content) {
                // Keep only the original call anchor, do not copy the old body; the
                // original result is already in the current request context.
                completed.insert(signature.clone(), call_id.to_string());
                continue;
            }
            let Some(call) = read_file_calls.get(call_id).copied() else {
                continue;
            };
            if ambiguous_read_call_ids.contains(call_id)
                || read_file_targets_session_asset(call, session_assets)
            {
                continue;
            }
            let Some(canonical_result) = message.content.as_str() else {
                continue;
            };
            let Some(locator) = archived_lookup.locator_for(call, canonical_result) else {
                continue;
            };
            let Some(use_line_numbers) = read_file_uses_line_numbers(call) else {
                continue;
            };
            archived_reads.push(ArchivedReadAnchor {
                signature: signature.clone(),
                previous_call_id: call_id.to_string(),
                locator,
                window: archived_read_window(call, message),
                use_line_numbers,
            });
        }
    }

    tool_calls
        .iter()
        .filter_map(|tool_call| {
            let signature = read_only_tool_signature(tool_call)?;
            if let Some(previous_call_id) = completed.get(&signature) {
                return Some((
                    tool_call.id.clone(),
                    duplicate_read_only_suppression_message(
                        &tool_call.function.name,
                        previous_call_id,
                    ),
                ));
            }
            if tool_call.function.name != "read_file" {
                return None;
            }
            if let Some(anchor) = archived_reads
                .iter()
                .rev()
                .find(|anchor| anchor.signature == signature)
            {
                return Some((
                    tool_call.id.clone(),
                    archived_read_file_suppression_message(
                        &anchor.previous_call_id,
                        &anchor.locator,
                        false,
                    ),
                ));
            }
            let requested = requested_read_window(tool_call)?;
            let anchor = archived_reads.iter().rev().find(|anchor| {
                anchor.use_line_numbers == requested.use_line_numbers
                    && anchor.window.as_ref().is_some_and(|window| {
                        !window.has_partial_line
                            && window.target == requested.target
                            && window.start <= requested.start
                            && window.start.saturating_add(window.line_fingerprints.len())
                                > requested.end
                    })
            })?;
            Some((
                tool_call.id.clone(),
                archived_read_file_suppression_message(
                    &anchor.previous_call_id,
                    &anchor.locator,
                    true,
                ),
            ))
        })
        .collect()
}

pub(in crate::ai::driver::turn_runtime) fn read_only_replay_invalidating_call(
    tool_call: &ToolCall,
) -> bool {
    read_only_tool_signature(tool_call).is_none()
}

pub(in crate::ai::driver::turn_runtime) const DUPLICATE_READ_ONLY_SUPPRESSION_PREFIX: &str =
    "Duplicate read-only call to '";

pub(in crate::ai::driver::turn_runtime) fn duplicate_read_only_suppression_message(
    tool_name: &str,
    previous_call_id: &str,
) -> String {
    format!(
        "Duplicate read-only call to '{tool_name}' suppressed: identical successful call '{previous_call_id}' is already present in the current request context. Reuse that earlier result; execute again only after relevant state changes or with different arguments."
    )
}

#[cfg(test)]
pub(in crate::ai::driver::turn_runtime) fn duplicate_read_only_call_ids(
    messages: &[Message],
    tool_calls: &[ToolCall],
) -> HashSet<String> {
    duplicate_read_only_suppressions(messages, messages, tool_calls)
        .into_keys()
        .collect()
}

#[cfg(test)]
pub(in crate::ai::driver::turn_runtime) fn duplicate_read_only_call_ids_with_context(
    messages: &[Message],
    turn_messages: &[Message],
    tool_calls: &[ToolCall],
) -> HashSet<String> {
    duplicate_read_only_suppressions(messages, turn_messages, tool_calls)
        .into_keys()
        .collect()
}

pub(in crate::ai::driver::turn_runtime) fn tool_result_is_available_verbatim(
    messages: &[Message],
    call_id: &str,
    canonical_content: &serde_json::Value,
) -> bool {
    messages.iter().any(|message| {
        message.role == "tool"
            && message.tool_call_id.as_deref() == Some(call_id)
            && message.content == *canonical_content
    })
}

pub(in crate::ai::driver::turn_runtime) fn tool_result_completed_successfully(
    content: &serde_json::Value,
) -> bool {
    let text = content.as_str().unwrap_or_default().trim_start();
    !text.starts_with("Error:")
        && !text.starts_with("Exit code:")
        && !text.starts_with(DUPLICATE_READ_ONLY_SUPPRESSION_PREFIX)
}

pub(in crate::ai::driver::turn_runtime) fn read_only_tool_signature(
    tool_call: &ToolCall,
) -> Option<String> {
    if !crate::ai::tools::tool_allows_same_turn_replay(&tool_call.function.name) {
        return None;
    }

    let mut args: serde_json::Value = serde_json::from_str(&tool_call.function.arguments)
        .unwrap_or_else(|_| serde_json::Value::String(tool_call.function.arguments.clone()));
    // execute_command is only replayable within the same turn when the command can be
    // proven read-only — results of mutating commands (cargo test, git commit, etc.) must
    // not be treated as reusable evidence, or state changes would be masked.
    // The read-only check includes cargo-verify subcommands (needed for evidence-fingerprint
    // normalization); but for same-turn replay, build-verification output contains volatile
    // progress/duration lines and the latest state must be observed, so exclude them here.
    if tool_call.function.name == "execute_command" {
        let command = crate::ai::tools::service::execute_command_arg(&args)?;
        if !crate::ai::driver::turn_runtime::checkpoint::execute_command_is_read_only(command)
            || crate::ai::driver::turn_runtime::checkpoint::command_is_cargo_verify(command)
        {
            return None;
        }
        let command = command.to_string();
        if let Some(object) = args.as_object_mut() {
            object.remove("cmd");
            object.insert("command".to_string(), serde_json::Value::String(command));
        }
    }
    // Normalize read_file paths so `./x` and `x` count as the same read, using
    // the same path normalization as progress evidence fingerprints. Validate
    // with the handler parser so unsupported calls cannot be replayed or suppressed.
    if tool_call.function.name == "read_file" {
        crate::ai::tools::service::file::parse_read_file_window_args(&args).ok()?;
        if let Some(obj) = args.as_object_mut() {
            for key in ["file_path", "path"] {
                if let Some(value) = obj.get_mut(key) {
                    if let Some(path) = value.as_str() {
                        *value = serde_json::Value::String(
                            crate::ai::driver::turn_runtime::progress::normalize_rescan_path(path),
                        );
                    }
                }
            }
        }
    }
    let args_json = serde_json::to_string(&args).unwrap_or_else(|_| args.to_string());
    Some(format!("{}\n{}", tool_call.function.name, args_json))
}

/// `knowledge_search` is reusable read-only fact within one user turn. The generic
/// duplicate protection only compares whole batches; here we suppress re-searches per
/// single semantic signature, so other valid tools in the same batch are not rejected
/// as collateral. Any knowledge write invalidates old searches and allows searching again.
pub(in crate::ai::driver::turn_runtime) fn duplicate_knowledge_search_call_ids(
    messages: &[Message],
    tool_calls: &[ToolCall],
) -> HashSet<String> {
    if tool_calls.iter().any(knowledge_store_mutated) {
        return HashSet::new();
    }

    let mut result_by_id: HashMap<&str, &str> = HashMap::new();
    for message in messages {
        if message.role != "tool" {
            continue;
        }
        if let (Some(id), Some(content)) =
            (message.tool_call_id.as_deref(), message.content.as_str())
        {
            result_by_id.insert(id, content);
        }
    }

    let mut completed_searches = HashSet::new();
    for message in messages.iter().rev() {
        // Synthetic user messages (evidence handoffs, etc.) are not real round boundaries
        // and must not cut the reverse scan.
        if message.role == "user" && !is_runtime_synthetic_user_message(message) {
            break;
        }
        let Some(previous_calls) = message.tool_calls.as_ref() else {
            continue;
        };
        if previous_calls.iter().any(knowledge_store_mutated) {
            break;
        }
        for previous in previous_calls {
            let Some(signature) = knowledge_search_signature(previous) else {
                continue;
            };
            let Some(result) = result_by_id.get(previous.id.as_str()).copied() else {
                continue;
            };
            if !result.trim_start().starts_with("Error:") {
                completed_searches.insert(signature);
            }
        }
    }

    let mut duplicate_ids = HashSet::new();
    for tool_call in tool_calls {
        let Some(signature) = knowledge_search_signature(tool_call) else {
            continue;
        };
        if !completed_searches.insert(signature) {
            duplicate_ids.insert(tool_call.id.clone());
        }
    }
    duplicate_ids
}

pub(in crate::ai::driver::turn_runtime) fn knowledge_search_signature(
    tool_call: &ToolCall,
) -> Option<String> {
    if tool_call.function.name != "knowledge_search" {
        return None;
    }
    let args = serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments).ok()?;
    let query = args.get("query")?.as_str()?.trim();
    if query.is_empty() {
        return None;
    }
    let category = args
        .get("category")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|category| !category.is_empty())
        .unwrap_or("");
    let limit = args
        .get("limit")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(10);
    Some(format!(
        "{}\n{}\n{limit}",
        query.to_lowercase(),
        category.to_lowercase()
    ))
}

pub(in crate::ai::driver::turn_runtime) fn knowledge_store_mutated(tool_call: &ToolCall) -> bool {
    match tool_call.function.name.as_str() {
        "knowledge_save" | "knowledge_forget" => true,
        "knowledge_consolidate" => {
            serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments)
                .ok()
                .is_some_and(|args| {
                    args.get("action").and_then(serde_json::Value::as_str) == Some("execute")
                })
        }
        _ => false,
    }
}

pub(in crate::ai::driver::turn_runtime) fn duplicate_knowledge_search_message() -> String {
    "Error: this knowledge_search was already completed with the same query in the current user turn. Reuse its result; search again only after knowledge changes or with a materially different query.".to_string()
}
