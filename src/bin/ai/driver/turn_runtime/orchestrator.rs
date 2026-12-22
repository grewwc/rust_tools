// =============================================================================
// Turn Orchestrator - Main Turn Execution Coordinator
// =============================================================================
// This module contains run_turn(), the main entry point for executing a single turn.
//
// Flow:
//   1. prepare_turn(): Build initial messages
//   2. Loop (max_iterations):
//        - Call LLM with current messages
//        - Execute any tool calls
//        - Handle results and add back to messages
//   3. finalize_turn(): Build final response
//   4. Return TurnOutcome (Quit, Success, or Error)
// =============================================================================

use std::path::PathBuf;
use std::time::{Duration, Instant};

use rust_tools::commonw::FastSet;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ai::{history, mcp::SharedMcpClient, types::App};

use super::{
    CompressionReport,
    finalize::finalize_turn,
    iteration::{
        execute_turn_iteration, finish_interrupted_turn, refresh_skill_turn_for_iteration,
    },
    llm_summary_budget::LlmSummaryBudget,
    persistence::{persist_pending_turn_messages, persist_pending_turn_messages_for_model},
    prepare::{TurnQuestionOrigin, prepare_turn},
    tool_result::{
        CORRUPTED_REASONING_FINISH_REASON, DEGENERATE_REPETITION_FINISH_REASON, FinalGateState,
        append_empty_response_retry_note, audit_evidence_gate_action, completion_evidence_state,
        completion_tool_result_succeeded, handle_iteration_execution_for_model,
        is_evidence_gated_audit_agent, tool_call_is_successful_mutation_candidate,
    },
    turn_signals::{SignalKind, TurnSignalBudget},
    types::{IterationExecution, TurnLoopStep, TurnOutcome, TurnPreparation},
};

/// Final text when a sub-agent's request budget expires before either the original
/// request or its wrap-up round produced visible output.
const SUBAGENT_REQUEST_BUDGET_EMPTY_RESULT: &str = "[subagent-request-budget] The model request exceeded its wall-clock budget before \
     producing a final answer. No verified conclusions were returned; inspect the persisted \
     sub-agent history for partial evidence.";

/// Tool-call loop detection windows:
/// - soft: 4 consecutive rounds with an identical (tool_name, normalized_args) pair trigger a
///   reflection prompt
/// - hard: 6 consecutive identical rounds after the soft prompt force convergence and stop the
///   tool loop
const TOOL_LOOP_SOFT_WINDOW: usize = 4;
const TOOL_LOOP_HARD_WINDOW: usize = 6;
/// Upper bound on history-image digest backfills per turn. A digest that never reached
/// history metadata is retried on every later turn (natural backoff, never a per-round
/// retry loop), a few at a time so one repair turn cannot fire an unbounded burst of
/// vision-model requests.
const MAX_IMAGE_DIGEST_BACKFILLS_PER_TURN: usize = 2;

/// Where a backfilled digest comes from.
enum DigestSource<'a> {
    /// Production: one dedicated, tool-disabled VL request per pending image.
    Vl { app: &'a App, model: &'a str },
    /// Test stand-in: canned digest per batch entry, so the consume -> persist contract can
    /// be exercised without a network round trip or a vision-capable registered model.
    #[cfg(test)]
    Canned { values: &'a [Option<String>] },
}

/// Persists digests for this turn's pending image messages, bounded by
/// `MAX_IMAGE_DIGEST_BACKFILLS_PER_TURN` and skipped entirely for models that cannot see
/// images. Each digest is written as soon as it is obtained, so the next turn's load
/// replaces that image instead of re-sending it; an entry whose fetch fails is not written
/// and stays on the caller's pending list for a later turn.
async fn backfill_pending_image_digests(
    history_file: &std::path::Path,
    pending: &[crate::ai::request::PendingImageDigest],
    model: &str,
    limit: usize,
    source: DigestSource<'_>,
) -> usize {
    let mut stored = 0usize;
    // The batch position is read only by the test stand-in arm below, so a non-test build would
    // otherwise flag the binding as unused.
    #[cfg_attr(not(test), allow(unused_variables))]
    for (index, entry) in crate::ai::request::backfill_batch(pending, model, limit)
        .iter()
        .enumerate()
    {
        let digest = match &source {
            DigestSource::Vl { app, model } => {
                crate::ai::request::describe_image_for_digest(app, model, &entry.image_paths).await
            }
            #[cfg(test)]
            DigestSource::Canned { values } => values.get(index).cloned().flatten(),
        };
        if let Some(digest) = digest {
            let _ = history::upsert_image_digest_sqlite(
                history_file,
                &entry.fingerprint,
                &digest,
                &entry.image_paths,
            );
            stored += 1;
        }
    }
    stored
}

/// Approximate low-yield repetition window: N consecutive rounds that call the same tool on the
/// same target resource (ignoring paging args such as offset/limit) count as a hit. This catches
/// real bloat that byte-exact detection misses, such as repeatedly paging through the same file or
/// re-running lookups that only tweak paging parameters. A single gentle prompt is injected first;
/// if the model keeps hammering the same coarse target for a long time (especially directory-probing
/// `execute_command` calls), it escalates to a hard stop to avoid burning hundreds of rounds.
const TOOL_LOOP_COARSE_WINDOW: usize = 5;
const TOOL_LOOP_COARSE_HARD_WINDOW: usize = 8;
const TOOL_SIGNATURE_HISTORY_LIMIT: usize = TOOL_LOOP_COARSE_HARD_WINDOW + 2;
/// Re-scan thresholds for repeated "read from the top" on the same target. Pagination loops that
/// change offset/limit/page width every round (always starting from the top of the same file) make
/// the whole-round signature never match, evading the exact/coarse/target full-round checks; here we
/// accumulate "reads started from the top" per target — the 3rd triggers a soft prompt and the 4th a
/// hard stop. write_file/apply_patch on the target clears the count (re-reading from the top after
/// an edit is legitimate). The count is neither cleared by soft prompts nor reset by made_progress.
// P1-2: two consecutive "read from the top" calls on the same file fire the soft prompt early,
// steering the model away from paging-style re-reads as soon as possible.
const TARGET_RESCAN_SOFT_THRESHOLD: u32 = 2;
const TARGET_RESCAN_HARD_THRESHOLD: u32 = 4;
/// Read-from-top count window (in rounds): when a target has not been read from the top for more
/// than this many rounds, its count expires and restarts from 1. A real paging loop re-reads the
/// same file from the top every round or every other round, so the count never expires and
/// necessarily triggers within 4 rounds; a legitimate re-read spread across many rounds after
/// context compression expires the count and never accumulates to the hard threshold.
const TARGET_RESCAN_WINDOW_ROUNDS: usize = 8;
/// Redundant-window re-read count window (in rounds): when a target has not produced a redundant
/// read for more than this many rounds, its count expires on the next redundant read and restarts
/// from 1. Coverage is retained: only the escalation episode decays, not the evidence used to judge
/// whether a returned window is redundant.
const REDUNDANT_READ_WINDOW_ROUNDS: usize = 8;
/// Redundant-window re-read thresholds. A `read_file` window whose every returned complete line
/// matches the earlier content fingerprints cannot add information. Changed overlapping content,
/// paging (advancing windows), and reading a new target never count. The 3rd redundant
/// read on one target injects an advisory that names the recovery path (copy the needed lines into
/// a durable note once instead of re-deriving them from the same window); the 6th forces wrap-up.
/// Any direct edit, successful or failed, clears the whole table because the model is acting.
const REDUNDANT_READ_SOFT_THRESHOLD: u32 = 3;
const REDUNDANT_READ_HARD_THRESHOLD: u32 = 6;
const TASK_ANCHOR_MAX_QUESTION_CHARS: usize = 220;

/// Argument keys treated as "volatile paging/window" and stripped when computing coarse signatures.
/// After stripping, different paginations of the same file or different result caps of the same
/// lookup collapse into the same coarse signature.
const VOLATILE_ARG_KEYS: &[&str] = &["offset", "limit", "page", "cursor", "max_results"];

/// First fixed threshold for tool-round checkpoints. The default turn hard budget is 4096; the
/// 16 / 32 / 64 checkpoint tiers only schedule convergence, never disable tools, and the
/// accumulated round count is not reset by mutation.
const TOOL_ROUND_CHECKPOINT: usize = 16;
const TOOL_ROUND_CHECKPOINT_MULTIPLIERS: [usize; 3] = [1, 2, 4];
/// Retry prompt stream failures, plus long attempts that already delivered meaningful model
/// output. A productive attempt (visible text, reasoning, or tool-call arguments) stays on the
/// fast ladder regardless of elapsed time; without progress, only prompt failures are retried
/// so replaying minutes of hidden reasoning cannot multiply the provider's full silence
/// allowance.
const MAX_STREAM_ERROR_RETRIES: usize = 4;
const MAX_RETRYABLE_STREAM_ATTEMPT_SECS: u64 = 60;
/// Spaced recovery rounds after the fast stream-error ladder is exhausted. Load-related stream
/// drops usually clear within tens of seconds, so back-to-back resends land inside the fault
/// window; a bounded number of backed-off rounds recovers the turn without letting a dead
/// provider hang it forever. The budget bounds one stuck stretch, not the whole turn: a
/// delivered response (final answer or tool call) resets it, so a later outage in the same
/// turn gets the same bounded budget instead of an exhausted one. Failed or partial
/// executions (empty response, truncation, timeout, wrap-up) keep consuming the stretch.
const MAX_STREAM_RECOVERY_ROUNDS: usize = 3;
const STREAM_RECOVERY_BACKOFF_BASE_SECS: u64 = 5;
const STREAM_RECOVERY_BACKOFF_MAX_SECS: u64 = 45;

fn should_retry_stream_error(
    consecutive_failures: usize,
    attempt_elapsed: Duration,
    had_meaningful_progress: bool,
) -> bool {
    consecutive_failures <= MAX_STREAM_ERROR_RETRIES
        && (had_meaningful_progress
            || attempt_elapsed <= Duration::from_secs(MAX_RETRYABLE_STREAM_ATTEMPT_SECS))
}

/// Exponential backoff between stream recovery rounds: 5s, 10s, 20s, 40s, then capped at
/// [`STREAM_RECOVERY_BACKOFF_MAX_SECS`].
fn stream_recovery_backoff(round: usize) -> Duration {
    let shift = round.saturating_sub(1).min(4) as u32;
    Duration::from_secs(
        STREAM_RECOVERY_BACKOFF_BASE_SECS
            .saturating_mul(1u64 << shift)
            .min(STREAM_RECOVERY_BACKOFF_MAX_SECS),
    )
}
/// Retry cap for consecutive truncation-like failures: output cap hit, incomplete response,
/// or malformed tool-call JSON. stream_error uses its own separate cap and does not count
/// toward this one. Malformed tool-call JSON shares the budget but gets a JSON-correction
/// note and never disables thinking.
const MAX_MODEL_TRUNCATION_RETRIES: usize = 5;
/// A malformed provider envelope gets one clean replay. Repeating the same protocol leak means
/// the adapter/model pair is not converging, so more retries would only repeat an untrusted response.
const PROVIDER_CONTROL_LEAK_MAX_ATTEMPTS: usize = 2;
/// Retry cap for consecutive degenerate-repetition stops (the model loops on one phrase in
/// reasoning or visible content). This is deliberately separate from MAX_MODEL_TRUNCATION_RETRIES:
/// effort/max_tokens downgrades cannot fix a content-triggered loop — the model re-generates the
/// same loop from the same context — so retrying 3 times like a length truncation just burns budget
/// (the incident session burned 12+ generations across 4 turns without converging). Budget per
/// turn: the original generation + ONE corrective retry carrying the dedicated
/// `tool_followup:degenerate_repetition` note, then finalize honestly with the collected reasoning.
const DEGENERATE_REPETITION_MAX_ATTEMPTS: usize = 2;
/// Retry cap for consecutive corrupted-reasoning stops (decoded replacement/control characters
/// or leaked special-token placeholders). Like degenerate repetition, this is content-triggered
/// corruption: the effort/max_tokens ladder cannot fix it, so it gets one corrective retry and
/// then finalizes honestly. The original generation + one retry keeps a transient provider
/// decode failure recoverable without looping on a provider that keeps emitting garbage.
const CORRUPTED_REASONING_MAX_ATTEMPTS: usize = 2;
/// Ratio threshold of reasoning to completion tokens: at or above it, the truncation is classified
/// as "reasoning ate the budget", where lowering reasoning_effort directly shortens the chain of
/// thought and frees budget for visible text; below it, the truncation is mostly caused by overly
/// long visible text, so downgrading yields nothing (the model is not reasoning) and only a shrink
/// prompt should be injected.
const REASONING_BUDGET_DOMINANCE_RATIO: f64 = 0.5;

/// === Progress Budget (information-gain progress budget) ===
/// This is a third layer on top of the exact/coarse loop detectors, governing divergent loops whose
/// parameters change every round but never advance the task — the first two layers judge by
/// "signature repetition" and structurally cannot catch bloat that searches new symbols / reads new
/// files every round while converging to nothing (real case: a "delete method" change request that
/// spent 60+ consecutive rounds only reading/retrieving with zero apply_patch).
///
/// Core idea: charge by "information gain" — a behavioral signal — not by "number of actions".
/// Touching a new target resource this round (successfully reading / retrieving a new target) or
/// calling a mutation-class tool counts as progress; failed calls (no target) and repeatedly
/// re-examining the same target do not. We no longer guess task intent from the user's question
/// text. Early exploration is nearly free; the further along, the more "continuing without
/// progress" must be justified explicitly. The thing being penalized is "unexplained,
/// progress-free repetition", not exploration itself.
///
/// Free-exploration rounds: before this many rounds, even continuous no-progress never prompts
/// (locating code before deleting it, or exploring an unfamiliar codebase first, is normal).
const PROGRESS_FREE_EXPLORE_ROUNDS: usize = 20;
/// Allow a few undelegated tool-work rounds before the scheduling advisory, independently
/// of target breadth and the generic exploration grace.
const REQUIRED_DELEGATION_WORK_ROUNDS: usize = 3;
/// Touching many distinct read-only resources without converging suggests the task may be sliding
/// from "gathering key evidence" into "endlessly expanding branches". This threshold injects a
/// single non-blocking breadth check only; it never counts new targets as no-progress, so
/// legitimate exploration space in large investigations is preserved.
const READ_ONLY_BREADTH_CHECK_TARGETS: usize = 32;
/// Read-only breadth hard-stop resource threshold. `seen_targets` counts distinct resources
/// (query and search-pattern variants on one file collapse to a single resource) and is monotonic,
/// so repeatedly searching one large file cannot inflate breadth. The ceiling is only half the
/// hard stop: it must also be accompanied by the evidence-stall gate below, because a broad
/// investigation that keeps yielding new evidence is legitimate exploration, not divergence. Any
/// project mutation disables this brake for the remainder of the turn.
const READ_ONLY_BREADTH_HARD_STOP_TARGETS: usize = 96;
/// Consecutive post-free-exploration rounds without new evidence required before the breadth
/// ceiling forces convergence. Touching a new resource whose result adds no new evidence (for
/// example an empty or deduplicated read) does not reset this count; any new evidence fingerprint,
/// project mutation, or delivered subagent output does, while plan/task coordination rounds do not.
const READ_ONLY_BREADTH_HARD_STALL_ROUNDS: usize = 3;
/// Grace window: after a soft prompt, if the model offers a materially different justification (new
/// target / changed reasoning fingerprint), escalation is paused within this window, giving it room
/// to keep exploring.
const PROGRESS_GRACE_WINDOW: usize = 6;
/// After a low-progress episode is interrupted by real progress, at least this many rounds must pass
/// before a soft prompt may be injected again, so complex tasks do not keep receiving the same
/// convergence prompt in the normal "explore → small progress → explore again" rhythm.
const PROGRESS_EPISODE_COOLDOWN: usize = 16;
/// Extra consecutive no-progress rounds required to escalate from "soft prompt / ledger" to
/// "hard-stop convergence".
const PROGRESS_NO_PROGRESS_HARD_MARGIN: usize = 16;
/// Scoped-instruction preflight uses a separate budget for pauses that introduce a new target;
/// repeated pauses of an already-seen target do not consume it. This cap stops the model from
/// indefinitely extending a single turn by switching to new directories.
const MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS: usize = 8;
/// Repeats do not consume the new-target budget, and pause rounds return before the
/// iteration-limit branch, so this total-grant cap provides the hard bound on a
/// pause-only loop.
const MAX_SCOPED_PREFLIGHT_TOTAL_GRACE_ROUNDS: usize = MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS * 2;

#[derive(Default)]
struct ScopedPreflightTargets {
    required: Vec<std::path::PathBuf>,
}

impl ScopedPreflightTargets {
    fn required(&self) -> &[std::path::PathBuf] {
        &self.required
    }

    fn record_pause(&mut self, targets: Vec<std::path::PathBuf>) {
        self.required = targets;
    }
}

/// Records what this turn made resident in the system prompt (scoped
/// instruction directories, session-tools guidance), so the next turn starts
/// from the same prompt instead of dropping instructions the model already
/// followed. Writes only when the turn added something; ephemeral one-shot
/// sessions are deleted on exit and are skipped.
fn persist_prompt_residency(
    app: &App,
    one_shot_mode: bool,
    skill_turn: &crate::ai::driver::skill_runtime::SkillTurnGuard,
) {
    if one_shot_mode && app.cli.session.is_none() {
        return;
    }
    let changed_dirs = skill_turn.changed_scoped_instruction_dirs();
    let guidance_added = skill_turn.session_context_guidance_newly_rendered();
    if changed_dirs.is_none() && !guidance_added {
        return;
    }
    let path = &app.session_history_file;
    let mut residency = crate::ai::history::read_prompt_residency_sqlite(path)
        .ok()
        .flatten()
        .unwrap_or_default();
    if let Some(dirs) = changed_dirs {
        residency.scoped_instruction_dirs = dirs.to_vec();
    }
    residency.session_context_guidance |= guidance_added;
    if let Err(error) = crate::ai::history::write_prompt_residency_sqlite(path, &residency) {
        crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
            "[Warning] failed to persist prompt residency: {error}"
        ));
    }
}

// These submodules are stored as siblings of orchestrator.rs. Note the crate also has a module with
// the same name, driver::thinking::orchestrator; on a name collision rustc resolves this module's
// submodules by "directory-style" paths (looking under an orchestrator/ directory), so #[path] must
// pin them to the sibling files explicitly, otherwise E0583 is raised.

#[path = "checkpoint.rs"]
pub(crate) mod checkpoint;
#[path = "loop_detection.rs"]
mod loop_detection;
#[path = "notes.rs"]
mod notes;
#[path = "progress.rs"]
pub(crate) mod progress;

use checkpoint::*;
use loop_detection::*;
pub(super) use notes::record_force_final_reason;
use notes::*;
use progress::*;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "side_note_injection_tests.rs"]
mod side_note_injection_tests;

#[cfg(test)]
#[path = "session_e2e_tests.rs"]
mod session_e2e_tests;

#[cfg(test)]
#[path = "digest_backfill_tests.rs"]
mod digest_backfill_tests;

#[derive(Default)]
struct TurnOutputState {
    assistant_text: String,
    assistant_recorded: bool,
    request_error_detail: Option<String>,
    response_model: Option<String>,
    terminal_dedupe_candidate: Option<String>,
    validation_status: Option<crate::ai::request::TransientStatusLine>,
    had_tool_error: bool,
}

struct TurnRetryState {
    consecutive_empty_responses: usize,
    consecutive_truncations: usize,
    consecutive_stream_errors: usize,
    /// Spaced recovery rounds consumed in the current stuck stretch. Reset only when a model
    /// response is delivered (final answer or tool call), not on every non-truncated iteration:
    /// an EmptyResponse or a timeout wrap-up is not a recovery.
    stream_recovery_rounds: usize,
    consecutive_provider_control_leaks: usize,
    /// Consecutive degenerate-repetition stops (reasoning/content loop) in this turn. Separate
    /// budget from consecutive_truncations: the effort ladder cannot fix content-triggered loops,
    /// so this caps retries independently (see DEGENERATE_REPETITION_MAX_ATTEMPTS).
    consecutive_degenerate_repetitions: usize,
    /// Consecutive corrupted-reasoning stops (decoded garbage or leaked tokenizer placeholders).
    /// Independent budget from the truncation ladder for the same reason: retrying with more
    /// tokens or lower effort does not make a corrupt token stream decodable.
    consecutive_corrupted_reasoning: usize,
    saved_effort_override: Option<Option<crate::ai::provider::ReasoningEffort>>,
    saved_thinking_disabled: bool,
    saved_max_tokens_override: Option<u32>,
    max_tokens_downgraded: bool,
}

impl TurnRetryState {
    fn capture(app: &App) -> Self {
        Self {
            consecutive_empty_responses: 0,
            consecutive_truncations: 0,
            consecutive_stream_errors: 0,
            stream_recovery_rounds: 0,
            consecutive_provider_control_leaks: 0,
            consecutive_degenerate_repetitions: 0,
            consecutive_corrupted_reasoning: 0,
            saved_effort_override: app.cli.reasoning_effort_override,
            saved_thinking_disabled: app.cli.thinking_disabled_override,
            saved_max_tokens_override: app.cli.max_tokens_override,
            max_tokens_downgraded: false,
        }
    }

    fn restore_overrides(&self, app: &mut App) {
        app.cli.reasoning_effort_override = self.saved_effort_override;
        app.cli.thinking_disabled_override = self.saved_thinking_disabled;
        app.cli.max_tokens_override = self.saved_max_tokens_override;
    }

    /// Reset the consecutive-failure counters after a non-truncated iteration completes.
    fn note_normal_iteration(&mut self) {
        self.consecutive_truncations = 0;
        self.consecutive_stream_errors = 0;
        self.consecutive_provider_control_leaks = 0;
        self.consecutive_corrupted_reasoning = 0;
    }

    /// Reset the spaced stream-recovery budget when the execution actually delivered a
    /// model response. Failed or partial executions keep consuming the current stretch.
    fn note_iteration_execution(&mut self, execution: &IterationExecution) {
        if matches!(
            execution,
            IterationExecution::FinalResponse(_) | IterationExecution::ToolCall(_)
        ) {
            self.stream_recovery_rounds = 0;
        }
    }
}

#[derive(Default)]
struct TurnSupervisor {
    iteration: usize,
    skip_tool_signature_rounds: usize,
    loop_breaker_injected: bool,
    hard_loop_stop_injected: bool,
    coarse_loop_note_injected: bool,
    next_tool_round_checkpoint_level: usize,
    iteration_limit_note_injected: bool,
    /// Total granted scoped-preflight pause rounds, including repeats; this is the
    /// effective iteration-budget extension and is capped by
    /// `MAX_SCOPED_PREFLIGHT_TOTAL_GRACE_ROUNDS`.
    scoped_preflight_grace_rounds: usize,
    /// Pause rounds that introduced at least one new target and therefore consumed
    /// the distinct-target budget.
    scoped_preflight_target_rounds: usize,
    /// Targets whose first pause already consumed a grace round; a repeated pause of
    /// the same target does not consume the distinct-target budget. Keys are the
    /// paths as reported by the tool call, so alternate spellings can count
    /// separately; the total-grant cap bounds that case.
    scoped_preflight_seen_targets: FastSet<PathBuf>,
    task_anchor_injected: bool,
    tool_signature_history: Vec<Vec<String>>,
    tool_signature_history_coarse: Vec<Vec<String>>,
    /// History of per-round "coarse target resource" sets (same read_file file / same coarse
    /// execute_command, ignoring paging args). Catches loops where whole-round signatures never match
    /// but the same target is repeatedly probed inside different tool batches — plain whole-round
    /// signature comparison cannot handle such mixed batches (adding one decoy tool per round evades it).
    tool_target_history: Vec<Vec<String>>,
    target_repeat_note_injected: bool,
    progress: ProgressLedger,
    /// One shared advisory budget across every turn-health detector.
    signal_budget: TurnSignalBudget,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolLoopSignal {
    None,
    /// Approximate low-yield repetition: the same tool keeps hitting the same target resource (ignoring
    /// paging args). Prompt gently once.
    Coarse,
    /// The same target resource is probed repeatedly across mixed tool rounds: whole-round signatures
    /// all differ (each round weaves in different decoy tools), evading the exact/coarse whole-round
    /// comparison, but a particular read_file target appears in every round of the window. Prompt gently
    /// once.
    TargetRepeat,
    /// The same target is repeatedly re-read from the top (a loop that keeps varying the paging width
    /// and mixing in new archive paths each round). Prompt gently once.
    TargetRescan(String, u32),
    /// The same target has been re-read from the top past the hard threshold: switch to no-tool handoff
    /// and force an answer.
    TargetRescanHard(String, u32),
    /// A `read_file` window returned complete lines matching their earlier content fingerprints,
    /// so the call adds no information. Prompt once per
    /// target and name the durable-note recovery path instead of re-reading.
    RedundantRead(String, u32),
    /// Redundant window re-reads passed the hard threshold: switch to no-tool handoff and force an
    /// answer.
    RedundantReadHard(String, u32),
    /// `execute_command` spins idly on the same coarse target for too long; force convergence directly.
    CoarseHard,
    Soft,
    Hard,
    /// Progress Budget level one: several consecutive rounds with no information gain (no new target and
    /// no substantive action) inject a reflective soft prompt without blocking tools.
    LowProgressSoft,
    /// Progress Budget level two: still no progress after the soft prompt, ask for a lightweight
    /// decision ledger (confirmed facts / open questions / candidate and ruled-out branches), still not
    /// a hard block.
    LowProgressLedger,
    /// Progress Budget level three: still no consecutive progress after the soft prompt and ledger,
    /// switch to no-tool handoff mode.
    LowProgressHard,
    /// A required-delegation parent has kept exploring without making its first delegation call.
    DelegationRequired,
    /// Many distinct targets have been covered; remind the model to first summarize current evidence
    /// and the single critical gap.
    ReadOnlyBreadth,
    /// A broad investigation without a project mutation has stopped producing new evidence.
    /// Switch to no-tool handoff and force an answer.
    ReadOnlyBreadthHard,
}

impl ToolLoopSignal {
    /// Name and severity used by the shared signal budget / decision log.
    /// `None` means no intervention (the detector matched nothing). Only
    /// convergence-enforcing hard stops are [`SignalKind::HardStop`]; every
    /// soft nudge shares the advisory budget so detectors cannot pile
    /// independent prompts onto the same turn. Suppressing a soft nudge only
    /// drops that nudge — hard stops are detected independently of whether
    /// their soft precursor was injected, so convergence is preserved.
    fn intervention(&self) -> Option<(&'static str, SignalKind)> {
        match self {
            Self::None => None,
            Self::Coarse => Some(("coarse", SignalKind::Advisory)),
            Self::TargetRepeat => Some(("target_repeat", SignalKind::Advisory)),
            Self::TargetRescan(..) => Some(("target_rescan", SignalKind::Advisory)),
            Self::TargetRescanHard(..) => Some(("target_rescan_hard", SignalKind::HardStop)),
            Self::RedundantRead(..) => Some(("redundant_read", SignalKind::Advisory)),
            Self::RedundantReadHard(..) => Some(("redundant_read_hard", SignalKind::HardStop)),
            Self::CoarseHard => Some(("coarse_hard", SignalKind::HardStop)),
            Self::Soft => Some(("exact_soft", SignalKind::Advisory)),
            Self::Hard => Some(("exact_hard", SignalKind::HardStop)),
            Self::LowProgressSoft => Some(("low_progress_soft", SignalKind::Advisory)),
            Self::LowProgressLedger => Some(("low_progress_ledger", SignalKind::Advisory)),
            Self::LowProgressHard => Some(("low_progress_hard", SignalKind::HardStop)),
            Self::DelegationRequired => Some(("delegation_required", SignalKind::Advisory)),
            Self::ReadOnlyBreadth => Some(("read_only_breadth", SignalKind::Advisory)),
            Self::ReadOnlyBreadthHard => Some(("read_only_breadth_hard", SignalKind::HardStop)),
        }
    }
}

/// Advisory state belongs to the user turn and survives recursive bodies. It does not
/// waive delegation tracking.
#[derive(Default)]
struct DelegationAdvisoryState {
    skipped: bool,
    injected: bool,
}

impl DelegationAdvisoryState {
    fn observe_assistant_text(&mut self, text: &str) {
        const PREFIX: &str = "Delegation skip:";
        self.skipped |= text.lines().any(|line| {
            line.trim()
                .get(..PREFIX.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(PREFIX))
        });
    }

    fn observe_current_turn_messages(&mut self, messages: &[history::Message]) {
        let start = history::last_real_user_index(messages).map_or(0, |index| index + 1);
        for message in &messages[start..] {
            if message.role != "assistant" {
                continue;
            }
            match &message.content {
                serde_json::Value::String(text) => self.observe_assistant_text(text),
                serde_json::Value::Array(parts) => {
                    for part in parts {
                        if part.get("type").and_then(serde_json::Value::as_str) == Some("text")
                            && let Some(text) = part.get("text").and_then(serde_json::Value::as_str)
                        {
                            self.observe_assistant_text(text);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn observe_execution(&mut self, execution: &IterationExecution) {
        let response = match execution {
            IterationExecution::ToolCall(execution) => &execution.stream_result,
            IterationExecution::FinalResponse(response)
            | IterationExecution::Truncated(response)
            | IterationExecution::RequestDeadlineExceeded(response) => response,
            _ => return,
        };
        // Read the raw response before projection truncation so a same-round skip takes effect.
        // The request projection may truncate narration; canonical history preserves the full text.
        self.observe_assistant_text(&response.assistant_text);
    }

    fn try_inject(&mut self) -> bool {
        if self.skipped || self.injected {
            return false;
        }
        self.injected = true;
        true
    }
}

/// Runtime state for the Progress Budget, held on `TurnSupervisor`. Charged by "information gain"
/// rather than number of actions; only "unexplained, progress-free repetition" is penalized.
/// Progress is a behavioral signal: touching a new target resource this round or calling a
/// mutation-class tool (`round_has_mutation`) counts as advancing; task intent is no longer guessed
/// from the user's question text.
#[derive(Default)]
struct ProgressLedger {
    /// Accumulated distinct read-only resources touched ("new target = information gain" judgment).
    /// Query/search-pattern variants on the same file collapse to one resource.
    seen_targets: FxHashSet<String>,
    /// Distinct successful reads and command payloads, independent of target or mutation intent.
    seen_evidence_fingerprints: FxHashSet<u64>,
    /// Consecutive no-progress rounds. Cleared whenever any round is judged as progress.
    consecutive_no_progress: usize,
    /// Consecutive post-free-exploration rounds without a new evidence fingerprint. Reset by new
    /// evidence, project mutation, or delivered subagent output; plan/task coordination rounds and
    /// new but information-free resources do not reset it.
    evidence_stalled_rounds: usize,
    /// Previous round's reasoning fingerprint (a fingerprint change after a soft prompt is treated as a
    /// new justification and granted grace).
    last_reasoning_fp: Option<u64>,
    /// Iteration until which grace lasts: no escalation before this point, giving the model room to
    /// keep exploring.
    grace_until_iteration: usize,
    /// A reasoning change buys at most one grace per turn, preventing endless renewal by rewriting the
    /// justification every round.
    grace_consumed: bool,
    soft_injected: bool,
    ledger_injected: bool,
    hard_injected: bool,
    read_only_breadth_injected: bool,
    delegation_required: bool,
    delegation_calls_this_turn: usize,
    delegation_advisory: DelegationAdvisoryState,
    /// Tool-work rounds before the first delegation; advisory suppression, progress, and
    /// truncation resets preserve the count.
    work_rounds_before_delegation: usize,
    /// Whether any project mutation happened this turn. Once true, the pure read-only divergence hard
    /// stop permanently yields (read+modify tasks are not bound by that brake). plan / task lifecycle
    /// counts only as progress and does not set this. Set monotonically, never cleared by reset.
    observed_project_mutation_this_turn: bool,
    /// One-shot gate for the pure read-only divergence hard stop (`ReadOnlyBreadthHard` fires once).
    read_only_breadth_hard_injected: bool,
    /// Earliest iteration at which a new low-progress episode may inject soft again. Substantive
    /// progress resets the current episode but keeps this cooldown, preventing complex tasks from being
    /// interrupted by the same prompt repeatedly.
    next_episode_iteration: usize,
    /// Per-target "read from the top" re-scan counts (re-scan detection). Tuple field one is the number
    /// of reads-from-top within the window; field two is the iteration of the last read-from-top (if a
    /// target has not been read from the top for more than TARGET_RESCAN_WINDOW_ROUNDS rounds the count
    /// expires and restarts). Decoupled from signature history: neither soft clearing the history nor a
    /// new target resetting the no-progress counter affects it; any write_file/apply_patch substantive
    /// change this round clears the whole table (re-reading from the top after an edit is legitimate
    /// and must not be misjudged as a paging loop).
    from_top_reads: FxHashMap<String, (u32, usize)>,
    /// Targets that already received a TargetRescan soft prompt (once per target per round).
    rescan_note_injected: FxHashSet<String>,
    /// Per-target complete line content fingerprints from actual `read_file` results. A changed
    /// overlapping line invalidates the entire target's old coverage before recording new lines.
    read_coverage: FxHashMap<String, FxHashMap<usize, [u8; 32]>>,
    /// Per-target redundant window re-read counts and the iteration of the last billed read. Unlike
    /// `consecutive_no_progress`, counts are not reset by new bytes from other windows or new targets;
    /// a direct edit or changed overlap clears them. A count expires lazily when the next redundant
    /// read is more than REDUNDANT_READ_WINDOW_ROUNDS rounds after the last billed read.
    redundant_read_counts: FxHashMap<String, (u32, usize)>,
    /// Targets that already received the redundant-read advisory.
    redundant_read_note_targets: FxHashSet<String>,
}

impl ProgressLedger {
    fn observe_delegation_calls(&mut self, tool_calls: &[crate::ai::types::ToolCall]) -> bool {
        if !self.delegation_required {
            return false;
        }
        let mut inject_advisory = false;
        for tool_call in tool_calls {
            match tool_call.function.name.as_str() {
                "task_spawn" => {
                    self.delegation_calls_this_turn =
                        self.delegation_calls_this_turn.saturating_add(1);
                }
                "apply_patch" | "patch_file" | "write_file" => {
                    if self.delegation_calls_this_turn == 0 && self.delegation_advisory.try_inject()
                    {
                        inject_advisory = true;
                    }
                }
                _ => {}
            }
        }
        inject_advisory
    }

    fn observe_delegation_exploration(
        &mut self,
        tool_calls: &[crate::ai::types::ToolCall],
    ) -> ToolLoopSignal {
        if !self.delegation_required || self.delegation_calls_this_turn > 0 {
            return ToolLoopSignal::None;
        }
        // Direct mutations already have their own delegation advisory. Shell commands must
        // still count as parent work when the loop detector cannot classify them as read-only.
        let has_direct_mutation = tool_calls.iter().any(|tool_call| {
            let name = tool_call.function.name.as_str();
            is_direct_file_mutation_tool(name) || name == "patch_file"
        });
        let has_tool_work = tool_calls.iter().any(|tool_call| {
            let name = tool_call.function.name.as_str();
            !crate::ai::tools::is_subagent_orchestration_tool_name(name)
                && !matches!(name, "plan" | "plan_read" | "plan_update")
        });
        if has_direct_mutation || !has_tool_work {
            return ToolLoopSignal::None;
        }
        self.work_rounds_before_delegation = self.work_rounds_before_delegation.saturating_add(1);
        if self.work_rounds_before_delegation < REQUIRED_DELEGATION_WORK_ROUNDS
            || !self.delegation_advisory.try_inject()
        {
            return ToolLoopSignal::None;
        }
        ToolLoopSignal::DelegationRequired
    }

    /// Judge this round's complete `read_file` lines against the content actually returned earlier.
    /// Only fully covered, matching lines prove a redundant read. That is the one repeat pattern the
    /// signature, target-repeat, and from-top detectors all miss while the model cycles through a
    /// few files with a new window each round.
    ///
    /// Coverage accumulates during free exploration but signals never fire there: orientation
    /// re-reads are legitimate. A direct edit clears the table; changed overlapping content also
    /// invalidates the target regardless of which command or background task changed the file.
    fn observe_round_reads(
        &mut self,
        messages: &[crate::ai::history::Message],
        iteration: usize,
        free_explore_rounds: usize,
    ) -> ToolLoopSignal {
        // A direct edit invalidates every covered range: later reads return different bytes. Clear
        // before inspecting this round's reads, and record nothing for the round, so a read that ran
        // before the edit cannot leave coverage describing pre-edit content.
        if round_has_direct_mutation_tool(messages) {
            self.read_coverage.clear();
            self.redundant_read_counts.clear();
            self.redundant_read_note_targets.clear();
            return ToolLoopSignal::None;
        }
        let mut signal = ToolLoopSignal::None;
        let mut billed_targets = FxHashSet::default();
        for window in extract_round_read_windows(messages) {
            let coverage = self.read_coverage.entry(window.target.clone()).or_default();
            let content_changed =
                window
                    .line_fingerprints
                    .iter()
                    .enumerate()
                    .any(|(i, fingerprint)| {
                        coverage
                            .get(&window.start.saturating_add(i))
                            .is_some_and(|old| old != fingerprint)
                    });
            if content_changed {
                // A changed overlap proves the old target snapshot is stale. Clear its coverage,
                // count, and prompt mark together before installing the actual returned lines.
                coverage.clear();
                self.redundant_read_counts.remove(&window.target);
                self.redundant_read_note_targets.remove(&window.target);
            }
            let covered = window
                .line_fingerprints
                .iter()
                .enumerate()
                .all(|(i, fingerprint)| {
                    coverage.get(&window.start.saturating_add(i)) == Some(fingerprint)
                });
            if !covered {
                coverage.extend(
                    window
                        .line_fingerprints
                        .into_iter()
                        .enumerate()
                        .map(|(i, fingerprint)| (window.start.saturating_add(i), fingerprint)),
                );
                continue;
            }
            // The unrecorded partial line may differ; matching complete lines cannot prove
            // that the entire result is redundant.
            if window.has_partial_line || iteration <= free_explore_rounds {
                continue;
            }
            // Multiple covered windows for one target in a single round are one redundant-read
            // episode. Later windows still participate in coverage and content-change checks above.
            if !billed_targets.insert(window.target.clone()) {
                continue;
            }
            let entry = self
                .redundant_read_counts
                .entry(window.target.clone())
                .or_insert((0, iteration));
            if iteration.saturating_sub(entry.1) > REDUNDANT_READ_WINDOW_ROUNDS {
                entry.0 = 0;
                // A fresh episode must receive its own soft notice before escalating to hard-stop.
                self.redundant_read_note_targets.remove(&window.target);
            }
            entry.0 += 1;
            entry.1 = iteration;
            let reads = entry.0;
            if reads >= REDUNDANT_READ_HARD_THRESHOLD {
                return ToolLoopSignal::RedundantReadHard(window.target, reads);
            }
            if reads >= REDUNDANT_READ_SOFT_THRESHOLD
                && self
                    .redundant_read_note_targets
                    .insert(window.target.clone())
            {
                signal = ToolLoopSignal::RedundantRead(window.target, reads);
            }
        }
        signal
    }

    /// Reset the escalation ladder: clear the no-progress counter and the one-shot soft/ledger/hard/grace
    /// state so billing restarts from zero. Shared by two scenarios:
    /// 1. Truncation retry (mark_truncation_skip): after a truncation clears history, re-reading is
    ///    expected behavior; keep the same semantics as mark_truncation_skip in the exact/coarse
    ///    detectors so a new loop after truncation recovery cannot skip the soft prompt straight to
    ///    hard-stop.
    /// 2. Substantive progress (the made_progress branch of assess_progress): when the model responds
    ///    to a soft prompt with an action that genuinely advances the task, treat it as "this round's
    ///    nudge worked" and grant a full fresh budget instead of continuing to accumulate — otherwise,
    ///    in long tasks, one early divergence makes every later convergence nudge slide toward
    ///    hard-stop faster.
    fn reset_escalation(&mut self) {
        self.consecutive_no_progress = 0;
        self.soft_injected = false;
        self.ledger_injected = false;
        self.hard_injected = false;
        self.grace_until_iteration = 0;
        self.grace_consumed = false;
    }

    /// Truncation is an external constraint; it must not inherit the previous episode's prompt cooldown.
    fn reset_after_truncation(&mut self) {
        self.reset_escalation();
        self.next_episode_iteration = 0;
        self.evidence_stalled_rounds = 0;
        // Truncation drops active context; re-reading previously seen content is legitimate
        // rebuilding, so it must count as evidence again instead of tripping the stall gate.
        self.seen_evidence_fingerprints.clear();
        // Re-reading from the top after truncation recovery is legitimate context rebuilding: the re-scan
        // counts and prompt marks must be cleared together with the history, otherwise the first read-from-top
        // after recovery inherits stale counts and jumps straight to hard-stop.
        // Note this must not be merged into reset_escalation: the substantive-progress path must not clear
        // these counts (new targets in mixed rounds keep resetting the no-progress counter; the re-scan
        // counts are exactly the independent defense against that escape).
        self.from_top_reads.clear();
        self.rescan_note_injected.clear();
        // Truncation clears the conversation, so the model must re-read windows it already saw to
        // rebuild context. Keeping coverage or counts would judge that recovery as redundant reads
        // and could hard-stop the turn during legitimate context rebuilding.
        self.read_coverage.clear();
        self.redundant_read_counts.clear();
        self.redundant_read_note_targets.clear();
    }
}

impl TurnSupervisor {
    fn next_iteration(&mut self) -> usize {
        self.iteration = self.iteration.saturating_add(1);
        self.iteration
    }

    fn grant_scoped_preflight_grace(&mut self, targets: &[PathBuf]) -> bool {
        if self.scoped_preflight_grace_rounds >= MAX_SCOPED_PREFLIGHT_TOTAL_GRACE_ROUNDS {
            return false;
        }
        let introduces_new_target = targets
            .iter()
            .any(|target| !self.scoped_preflight_seen_targets.contains(target));
        if introduces_new_target {
            if self.scoped_preflight_target_rounds >= MAX_SCOPED_PREFLIGHT_GRACE_ROUNDS {
                return false;
            }
            self.scoped_preflight_target_rounds += 1;
        }
        // A repeated pause of an already-seen target does not consume the new-target
        // budget, but it is still a real model round. Pause rounds return before the
        // iteration-limit branch, so the total-grant cap above, not the effective
        // iteration budget, is what bounds a repeat-only loop.
        self.scoped_preflight_grace_rounds += 1;
        self.scoped_preflight_seen_targets
            .extend(targets.iter().cloned());
        true
    }

    fn effective_max_iterations(&self, max_iterations: usize) -> usize {
        max_iterations.saturating_add(self.scoped_preflight_grace_rounds)
    }

    /// After substantive task progress, drop the samples of the earlier ineffective loop and restore the
    /// soft → hard escalation ladder. Otherwise, when the model has already responded to the soft prompt
    /// by switching to effective actions, a later single repetition would skip soft and reuse the stale
    /// flags straight into hard-stop.
    fn reset_tool_loop_escalation(&mut self) {
        self.tool_signature_history.clear();
        self.tool_signature_history_coarse.clear();
        self.tool_target_history.clear();
        self.hard_loop_stop_injected = false;
        self.loop_breaker_injected = false;
        self.coarse_loop_note_injected = false;
        self.target_repeat_note_injected = false;
    }

    /// Reset tool-loop detection state on truncation retry: truncation is an external constraint
    /// (output cap / model availability fluctuation), so re-invoking the same tools on retry is expected
    /// behavior and must not count toward the loop-detection window. Truncation already has its own
    /// independent `consecutive_truncations` cap; loop detection need not add another layer.
    ///
    /// Clearing history plus skipping the current iteration's signature recording keeps truncation
    /// retries from being misjudged as a loop. All one-shot flags are reset: once truncation clears the
    /// history, the full soft/coarse/hard escalation ladder should restart from zero, otherwise a new
    /// loop formed after truncation recovery would skip the soft prompt straight to hard-stop.
    fn mark_truncation_skip(&mut self) {
        self.reset_tool_loop_escalation();
        self.skip_tool_signature_rounds += 1;
        self.progress.reset_after_truncation();
    }

    fn record_tool_signatures(
        &mut self,
        messages: &[crate::ai::history::Message],
        free_explore_rounds: usize,
    ) -> ToolLoopSignal {
        self.record_tool_signatures_for_progress(messages, messages, true, free_explore_rounds)
    }

    fn record_tool_signatures_for_progress(
        &mut self,
        messages: &[crate::ai::history::Message],
        progress_messages: &[crate::ai::history::Message],
        had_tool_call_execution: bool,
        free_explore_rounds: usize,
    ) -> ToolLoopSignal {
        if !had_tool_call_execution {
            return ToolLoopSignal::None;
        }
        let signature_messages = if progress_messages.is_empty() {
            messages
        } else {
            progress_messages
        };
        // Truncation-retry skip: after history is cleared, do not record this round's signature so
        // truncation retries are not misjudged as a tool loop. `skip_tool_signature_rounds` is incremented
        // by `mark_truncation_skip()` and decremented once per skipped round.
        if self.skip_tool_signature_rounds > 0 {
            self.skip_tool_signature_rounds -= 1;
            return ToolLoopSignal::None;
        }
        let Some(sigs) = extract_round_tool_signatures(signature_messages) else {
            return ToolLoopSignal::None;
        };
        // Observe returned content before call-pattern detectors can return early. Even an
        // advisory about repeated arguments must not leave coverage bound to an older snapshot.
        let redundant_signal = self.progress.observe_round_reads(
            signature_messages,
            self.iteration,
            free_explore_rounds,
        );
        self.tool_signature_history.push(sigs);
        if self.tool_signature_history.len() > TOOL_SIGNATURE_HISTORY_LIMIT {
            let drop = self.tool_signature_history.len() - TOOL_SIGNATURE_HISTORY_LIMIT;
            self.tool_signature_history.drain(0..drop);
        }
        if let Some(coarse) = extract_round_tool_signatures_coarse(signature_messages) {
            self.tool_signature_history_coarse.push(coarse);
            if self.tool_signature_history_coarse.len() > TOOL_SIGNATURE_HISTORY_LIMIT {
                let drop = self.tool_signature_history_coarse.len() - TOOL_SIGNATURE_HISTORY_LIMIT;
                self.tool_signature_history_coarse.drain(0..drop);
            }
        }
        // Target-level history: maintained in parallel with coarse signatures, used by the
        // target-intersection detection for mixed tool rounds. Bound by TOOL_SIGNATURE_HISTORY_LIMIT like
        // exact/coarse.
        self.tool_target_history
            .push(extract_round_probe_targets(signature_messages));
        if self.tool_target_history.len() > TOOL_SIGNATURE_HISTORY_LIMIT {
            let drop = self.tool_target_history.len() - TOOL_SIGNATURE_HISTORY_LIMIT;
            self.tool_target_history.drain(0..drop);
        }
        if !self.hard_loop_stop_injected
            && detect_tool_loop(&self.tool_signature_history, TOOL_LOOP_HARD_WINDOW)
        {
            self.hard_loop_stop_injected = true;
            return ToolLoopSignal::Hard;
        }
        if !self.loop_breaker_injected
            && detect_tool_loop(&self.tool_signature_history, TOOL_LOOP_SOFT_WINDOW)
        {
            self.loop_breaker_injected = true;
            // The soft prompt has explicitly asked to stop repeated calls. Clear the samples that
            // triggered it, giving the model a full hard window to respond instead of being forced
            // to converge after only two more rounds (in the old logic soft=4 and hard=6, leaving a
            // real response window of just two rounds).
            self.tool_signature_history.clear();
            // Design-hole fix: soft only cleared the exact samples; coarse/target history was left
            // intact, and their one-shot gates (coarse_loop_note_injected /
            // target_repeat_note_injected) were permanently blocked by the `!loop_breaker_injected`
            // check below — after soft, if the model keeps paging the same target with a different
            // parameter set, coarse/target could never fire again until the iteration cap converged
            // it. Here we re-arm both gates and clear the corresponding history so paging /
            // mixed-round loops that "change posture after soft" can still be caught by later
            // coarse/target detection (the prompt stays one-shot and soft-priority, adding no extra
            // pressure).
            self.coarse_loop_note_injected = false;
            self.target_repeat_note_injected = false;
            self.tool_signature_history_coarse.clear();
            self.tool_target_history.clear();
            return ToolLoopSignal::Soft;
        }
        if !self.hard_loop_stop_injected
            && detect_execute_command_coarse_loop(
                &self.tool_signature_history_coarse,
                TOOL_LOOP_COARSE_HARD_WINDOW,
            )
        {
            self.hard_loop_stop_injected = true;
            return ToolLoopSignal::CoarseHard;
        }
        // When neither the byte-exact soft nor hard triggers, look at the coarse level: bloat from
        // repeatedly paging the same target resource or fine-tuning lookup parameters is caught
        // here. Prompt once only, and yield to exact detection.
        if !self.coarse_loop_note_injected
            && detect_tool_loop(&self.tool_signature_history_coarse, TOOL_LOOP_COARSE_WINDOW)
        {
            self.coarse_loop_note_injected = true;
            return ToolLoopSignal::Coarse;
        }
        // Whole-round signatures (exact/coarse) require the whole-round sets to be equal, so they
        // miss mixed rounds that repeatedly probe the same target across different tool batches.
        // Target intersection fills the gap here: hitting the same target every round within the
        // window fires. Yields to all whole-round detections above and, like coarse, prompts only
        // once.
        if !self.target_repeat_note_injected
            && !self.coarse_loop_note_injected
            && detect_target_repeat_loop(&self.tool_target_history, TOOL_LOOP_COARSE_WINDOW)
        {
            self.target_repeat_note_injected = true;
            return ToolLoopSignal::TargetRepeat;
        }
        // Same-target "read from the top" re-scan detection: the last line of defense against
        // paging + width-changing + mixed-round loops. The three whole-round detections above all
        // require "whole-round signature sets equal / the same target co-occurring every round",
        // while this kind of loop changes offset/limit/page width every round and mixes in new
        // archive paths and execute_command calls, so the whole-round sets are never equal; after
        // soft fires, history is cleared and each round's new target resets the no-progress
        // counter. Here we accumulate read-from-top counts per target file (cat/head/
        // tail -c +1/read_file offset=1 …), independent of whole-round signature sets — no matter
        // how the page width changes or how many new targets are mixed in, the count is unaffected.
        // write_file/apply_patch on that file clears it (re-reading from the top after an edit is
        // legitimate). One soft prompt fires, then counting continues; the 4th read-from-top
        // hard-stops.
        // Substantive file changes this round (write_file/apply_patch, any target) → post-edit
        // verifying re-reads are legitimate, so clear the whole rescan table to keep multi-file
        // "read A, modify B" workflows from being misjudged as a paging loop. Note
        // round_has_mutation cannot be used: it treats non-read-only execute_command like sed/awk
        // as mutation, which would misjudge a sed read-only re-read as a "substantive change" and
        // neutralize rescan detection (command_reads_from_top, in contrast, treats `sed -n 1` as a
        // read-from-top).
        if !extract_round_mutated_targets(signature_messages).is_empty() {
            self.progress.from_top_reads.clear();
            self.progress.rescan_note_injected.clear();
        }
        let from_top_targets = extract_round_from_top_read_targets(signature_messages);
        let mut rescan_signal: Option<ToolLoopSignal> = None;
        for target in from_top_targets {
            let entry = self
                .progress
                .from_top_reads
                .entry(target.clone())
                .or_insert((0, self.iteration));
            // Window expiry: if more than WINDOW rounds have passed since the last read-from-top,
            // the old count is void and counting restarts.
            if self.iteration.saturating_sub(entry.1) > TARGET_RESCAN_WINDOW_ROUNDS {
                *entry = (0, self.iteration);
                // Decay = entering a new re-read episode: clear the soft-prompt mark for that
                // target in sync so every episode gets its own soft warning. Otherwise
                // rescan_note_injected keeps the previous episode's mark; when the second episode
                // accumulates to soft, insert returns false → skipping the soft prompt straight to
                // hard-stop, contradicting the soft→hard escalation invariant (the
                // mutation/truncation clear paths always clear the pair together).
                self.progress.rescan_note_injected.remove(&target);
            }
            entry.0 += 1;
            entry.1 = self.iteration;
            let reads = entry.0;
            if reads >= TARGET_RESCAN_HARD_THRESHOLD {
                rescan_signal = Some(ToolLoopSignal::TargetRescanHard(target, reads));
                break;
            }
            if reads >= TARGET_RESCAN_SOFT_THRESHOLD
                && self.progress.rescan_note_injected.insert(target.clone())
            {
                rescan_signal = Some(ToolLoopSignal::TargetRescan(target, reads));
            }
        }
        if let Some(signal) = rescan_signal {
            return signal;
        }
        // Redundant-window re-read detection: independent of round signatures. Paging advances the
        // window and never counts; repeating complete lines with matching content fingerprints
        // counts for that target until a direct edit or changed overlap clears it.
        if redundant_signal != ToolLoopSignal::None {
            return redundant_signal;
        }
        // When neither exact nor coarse catches a "signature repetition" loop, hand off to the
        // Progress Budget: it catches divergent loops whose parameters change every round but never
        // advance the task.
        self.assess_progress(messages, progress_messages, free_explore_rounds)
    }

    /// Progress Budget judgment: charged by "information gain" rather than number of actions.
    /// Called only as a fallback when the exact/coarse signature detection misses. Progress is a
    /// pure behavioral signal; intent is no longer guessed from question text:
    ///
    /// - Touching a new target resource this round (`extract_round_resource_targets` first
    ///   occurrence; query/search-pattern variants on one file are not new resources) → counts as
    ///   progress;
    /// - A successful read or command returning previously unseen evidence → counts as progress;
    /// - Or calling a mutation-class tool this round (`round_has_mutation`) → substantive action,
    ///   counts as progress.
    ///
    /// Within the free-exploration zone (iteration <= free_explore_rounds) nothing is charged at
    /// all; beyond it, escalation follows stable thresholds: soft prompt → fixed response window →
    /// ledger → hard stop. There is also an in-turn cooldown between soft episodes so complex tasks
    /// do not keep receiving the same prompt in their normal explore/advance rhythm.
    fn assess_progress(
        &mut self,
        messages: &[crate::ai::history::Message],
        progress_messages: &[crate::ai::history::Message],
        free_explore_rounds: usize,
    ) -> ToolLoopSignal {
        // Keep the three kinds of progress signals separate: ReadOnlyBreadth is triggered by new
        // resources; call-pattern history is cleared only after a new resource / mutation action.
        // When the same target returns new content, only the Progress Budget is reset, preserving
        // the exact/coarse detectors' one-shot ability to warn about repeated paging patterns.
        let round_had_mutation = round_has_mutation(progress_messages);
        let round_had_project_mutation = round_has_project_mutation(progress_messages);
        let round_had_delivered_task_output = round_has_delivered_task_output(progress_messages);
        let mut added_new_target = false;
        for t in extract_round_resource_targets(progress_messages) {
            if self.progress.seen_targets.insert(t) {
                added_new_target = true;
            }
        }
        let mut added_new_evidence = false;
        for fingerprint in extract_round_evidence_fingerprints(progress_messages) {
            if self.progress.seen_evidence_fingerprints.insert(fingerprint) {
                added_new_evidence = true;
            }
        }
        let made_progress = round_had_mutation || added_new_target || added_new_evidence;
        let round_tool_calls = progress_messages
            .iter()
            .rev()
            .find(|message| message.role == "assistant")
            .and_then(|message| message.tool_calls.as_deref())
            .unwrap_or_default();
        let delegation_signal = self
            .progress
            .observe_delegation_exploration(round_tool_calls);

        let reasoning_fp = extract_round_reasoning_fingerprint(progress_messages)
            .or_else(|| extract_round_reasoning_fingerprint(messages));
        // New evidence, a real project change, or delivered subagent output ends an evidence
        // stall; plan/task coordination rounds alone must not let broad read-only probing bypass
        // the breadth brake.
        if added_new_evidence || round_had_project_mutation || round_had_delivered_task_output {
            self.progress.evidence_stalled_rounds = 0;
        } else if self.iteration > free_explore_rounds {
            self.progress.evidence_stalled_rounds =
                self.progress.evidence_stalled_rounds.saturating_add(1);
        }
        // Only a real project change permanently disables the pure read-only divergence hard stop.
        // plan / task lifecycle is task progress, but it must not let later unbounded serial scans
        // bypass this last brake.
        if round_had_project_mutation {
            self.progress.observed_project_mutation_this_turn = true;
        }
        // Last brake for pure read-only divergence: the turn never modified the project, its
        // read-only resource breadth reached the ceiling, and recent rounds stopped producing new
        // evidence. Breadth alone is exploration, not divergence: a productive deep read/design
        // phase keeps resetting `evidence_stalled_rounds` and is not cut off mid-research.
        if !self.progress.read_only_breadth_hard_injected
            && !self.progress.observed_project_mutation_this_turn
            && self.iteration > free_explore_rounds
            && self.progress.seen_targets.len() >= READ_ONLY_BREADTH_HARD_STOP_TARGETS
            && self.progress.evidence_stalled_rounds >= READ_ONLY_BREADTH_HARD_STALL_ROUNDS
        {
            self.progress.read_only_breadth_hard_injected = true;
            return ToolLoopSignal::ReadOnlyBreadthHard;
        }
        if made_progress {
            // Any real progress ends the current low-progress episode; next_episode_iteration is
            // preserved so a brief advance does not immediately re-inject soft. Seen targets/evidence
            // also accumulate across rounds.
            let recovered_from_low_progress_episode = self.progress.soft_injected
                || self.progress.ledger_injected
                || self.progress.hard_injected
                || self.progress.grace_consumed
                || self.progress.grace_until_iteration > 0;
            if recovered_from_low_progress_episode {
                self.progress.next_episode_iteration = self
                    .progress
                    .next_episode_iteration
                    .max(self.iteration + PROGRESS_EPISODE_COOLDOWN);
                self.progress.reset_escalation();
            }
            // Only **structural** progress (new target / mutation action) with a previously injected
            // loop prompt clears the exact/coarse/target retry windows. New result content
            // already counts toward made_progress above (the Progress Budget does not escalate on
            // efficient paging), but signature / target history is **never** cleared: otherwise
            // repeatedly paging the same file would never fill the coarse window because every page
            // differs, bypassing the loop brake — exactly what the "progress hashes must ignore
            // offset/limit to prevent budget escape" invariant guards against.
            if (round_had_mutation || added_new_target)
                && (self.hard_loop_stop_injected
                    || self.loop_breaker_injected
                    || self.coarse_loop_note_injected
                    || self.target_repeat_note_injected)
            {
                self.reset_tool_loop_escalation();
            }
            self.progress.consecutive_no_progress = 0;
            self.progress.last_reasoning_fp = reasoning_fp;
            if !self.progress.read_only_breadth_injected
                && !round_had_mutation
                && added_new_target
                && self.iteration > free_explore_rounds
                && self.progress.seen_targets.len() >= READ_ONLY_BREADTH_CHECK_TARGETS
            {
                self.progress.read_only_breadth_injected = true;
                return ToolLoopSignal::ReadOnlyBreadth;
            }
            return delegation_signal;
        }

        if delegation_signal != ToolLoopSignal::None {
            return delegation_signal;
        }

        // Free-exploration zone: exploration is completely free — no charging, no escalation
        // (locating code before deleting it, or feeling out an unfamiliar codebase, is normal).
        // Only the reasoning fingerprint baseline is updated.
        if self.iteration <= free_explore_rounds {
            self.progress.last_reasoning_fp = reasoning_fp;
            return ToolLoopSignal::None;
        }

        self.progress.consecutive_no_progress += 1;

        // Every soft prompt is followed by a fixed response window. In the old logic only
        // models exposing reasoning_content with a changed fingerprint got grace; models that
        // do not emit reasoning would receive the ledger in the very next round. After the base
        // window ends, a new justification can extend it once more, but rolling renewal is not
        // allowed.
        let reasoning_changed =
            reasoning_fp.is_some() && reasoning_fp != self.progress.last_reasoning_fp;
        self.progress.last_reasoning_fp = reasoning_fp;
        if self.iteration < self.progress.grace_until_iteration {
            return ToolLoopSignal::None;
        }
        if self.progress.soft_injected && reasoning_changed && !self.progress.grace_consumed {
            self.progress.grace_until_iteration = self.iteration + PROGRESS_GRACE_WINDOW;
            self.progress.grace_consumed = true;
            return ToolLoopSignal::None;
        }

        let soft_threshold = no_progress_soft_threshold(self.iteration, free_explore_rounds);
        if self.progress.consecutive_no_progress < soft_threshold {
            return ToolLoopSignal::None;
        }

        // The escalation ladder proceeds strictly soft prompt → ledger → hard stop, each level
        // one-shot. Hard stop additionally requires consecutive no-progress to reach
        // soft_threshold + margin, so it cannot jump past the soft layers straight to
        // convergence.
        if !self.progress.soft_injected {
            if self.iteration < self.progress.next_episode_iteration {
                return ToolLoopSignal::None;
            }
            self.progress.soft_injected = true;
            self.progress.grace_until_iteration = self.iteration + PROGRESS_GRACE_WINDOW;
            self.progress.next_episode_iteration = self.iteration + PROGRESS_EPISODE_COOLDOWN;
            return ToolLoopSignal::LowProgressSoft;
        }
        if !self.progress.ledger_injected {
            self.progress.ledger_injected = true;
            return ToolLoopSignal::LowProgressLedger;
        }
        let hard_threshold = soft_threshold + PROGRESS_NO_PROGRESS_HARD_MARGIN;
        if self.progress.consecutive_no_progress >= hard_threshold && !self.progress.hard_injected {
            self.progress.hard_injected = true;
            return ToolLoopSignal::LowProgressHard;
        }
        ToolLoopSignal::None
    }

    /// Tiered tool-round checkpoints: keep the cumulative round count and inject different
    /// scheduling prompts at 16 / 32 / 64 (scaled by the first tier for small budgets) depending on
    /// the current work phase.
    fn maybe_inject_tool_round_checkpoint(
        &mut self,
        messages: &mut Vec<crate::ai::history::Message>,
        max_iterations: usize,
        phase: ToolRoundCheckpointPhase,
    ) -> Option<ToolRoundCheckpoint> {
        let level_index = self.next_tool_round_checkpoint_level;
        let threshold = tool_round_checkpoint_threshold(max_iterations, level_index)?;
        if self.iteration < threshold {
            return None;
        }
        self.next_tool_round_checkpoint_level += 1;
        let checkpoint = ToolRoundCheckpoint {
            level: ToolRoundCheckpointLevel::from_index(level_index),
            phase,
            threshold,
        };
        inject_tool_round_checkpoint_note(messages, self.iteration, checkpoint);
        Some(checkpoint)
    }

    fn maybe_inject_iteration_limit_note(
        &mut self,
        messages: &mut Vec<crate::ai::history::Message>,
        max_iterations: usize,
        force_final_response: bool,
    ) {
        if force_final_response && !self.iteration_limit_note_injected {
            self.iteration_limit_note_injected = true;
            inject_iteration_limit_reflect_note(messages, max_iterations);
        }
    }

    fn maybe_inject_task_anchor(
        &mut self,
        messages: &mut Vec<crate::ai::history::Message>,
        question: &str,
        reason: &str,
    ) {
        if self.task_anchor_injected {
            return;
        }
        self.task_anchor_injected = true;
        inject_task_anchor_note(messages, question, self.iteration, reason);
    }
}

/// Runs an ordinary turn without a generated command followup.
#[allow(clippy::too_many_arguments)]
pub(in crate::ai::driver) async fn run_turn(
    app: &mut App,
    mcp_client: &SharedMcpClient,
    skill_manifests: &[crate::ai::skills::SkillManifest],
    history_count: usize,
    question: String,
    attachments_text: String,
    reply_selectors: Vec<history::reply_reference::ReplySelector>,
    next_model: String,
    precomputed_ocr: Option<crate::ai::driver::model::OcrExtraction>,
    parked_foreground_wait_guard: Option<crate::ai::driver::signal::ParkedForegroundWaitGuard>,
    one_shot_mode: bool,
    should_quit: bool,
) -> Result<TurnOutcome, Box<dyn std::error::Error>> {
    run_turn_with_forced_followup(
        app,
        mcp_client,
        skill_manifests,
        history_count,
        question,
        None,
        false,
        attachments_text,
        reply_selectors,
        next_model,
        precomputed_ocr,
        parked_foreground_wait_guard,
        one_shot_mode,
        should_quit,
    )
    .await
}

#[crate::ai::agent_hang_span(
    "pre-fix",
    "A",
    "turn_runtime::run_turn",
    "[DEBUG] run_turn started",
    "[DEBUG] run_turn finished",
    {
        "history_count": history_count,
        "question_len": question.chars().count(),
        "model": next_model.as_str(),
        "one_shot_mode": one_shot_mode,
        "should_quit": should_quit,
    },
    {
        "ok": __agent_hang_result.is_ok(),
        "outcome": __agent_hang_result
            .as_ref()
            .map(|v| format!("{:?}", v))
            .unwrap_or_else(|err| err.to_string()),
        "elapsed_ms": __agent_hang_elapsed_ms,
    }
)]
pub(in crate::ai::driver) async fn run_turn_with_forced_followup(
    app: &mut App,
    mcp_client: &SharedMcpClient,
    skill_manifests: &[crate::ai::skills::SkillManifest],
    history_count: usize,
    mut question: String,
    forced_user_request: Option<String>,
    pending_side_note_turn: bool,
    attachments_text: String,
    reply_selectors: Vec<history::reply_reference::ReplySelector>,
    next_model: String,
    mut precomputed_ocr: Option<crate::ai::driver::model::OcrExtraction>,
    parked_foreground_wait_guard: Option<crate::ai::driver::signal::ParkedForegroundWaitGuard>,
    one_shot_mode: bool,
    should_quit: bool,
) -> Result<TurnOutcome, Box<dyn std::error::Error>> {
    // A session's SQLite file is writable by every process that opens it; the
    // serve daemon's per-session mutex only covers requests inside one daemon.
    // Hold a cross-process lease for the whole turn so a turn child that
    // outlives its daemon cannot race a new turn on the same history. Subagent
    // turns own private history files, so only top-level turns take the lease.
    let _turn_lease = if crate::ai::driver::runtime_ctx::current_subagent_depth() == 0 {
        aios_kernel::flock::TurnLease::acquire_for_history(
            &app.session_history_file,
            &app.session_id,
        )?
    } else {
        None
    };
    let frozen_replies = history::reply_reference::freeze(
        &app.session_history_file,
        &app.session_id,
        &reply_selectors,
    )?;
    let resume_turn = crate::ai::driver::runtime_ctx::is_resume_turn();
    if resume_turn {
        // Resume replays the original input and its assets from history.
        app.attached_image_files.clear();
    }
    let allow_commands = !resume_turn
        && crate::ai::driver::commands::command_routing_allowed(&reply_selectors)
        && crate::ai::driver::runtime_ctx::current_subagent_depth() == 0;
    if !reply_selectors.is_empty() {
        // Reference validation precedes auxiliary model calls as well.
        if !one_shot_mode {
            super::maybe_generate_session_title_for_input(app, &question).await;
        }
        if precomputed_ocr.is_none()
            && !app.attached_image_files.is_empty()
            && !crate::ai::models::is_vl_model(&next_model)
        {
            precomputed_ocr = crate::ai::driver::model::parse_attached_images_via_subagent(
                mcp_client,
                &app.config.vl_default_model,
                &app.attached_image_files,
            )
            .await
            .ok()
            .flatten();
        }
    }
    // Hot-reload config + theme at the turn boundary so `ai.theme` /
    // `ai.theme.file` edits (or edits to a custom theme JSON) apply on the
    // next user message without restarting the long-lived agent process.
    crate::commonw::configw::refresh();
    crate::ai::theme::refresh();
    // The derived history budget follows the model selected for this turn
    // (`/model`, agent routing, or per-input routing may have changed it), and
    // an edited `ai.history.max_chars` applies without a restart.
    app.config.history_max_chars = crate::ai::config::history_max_chars_for_model(
        &crate::commonw::configw::get_all_config(),
        &next_model,
    );

    // Step 3: turn-start hook (preserving the original pairing semantics; must fire before the
    // /audit shortcut). Allocate the real turn identity first (atomic increment in the session
    // SQLite), then fire the start hook, so on_turn_start / on_turn_end read the real
    // turn_index rather than a fake 0. Allocation failure = this round never started: return
    // directly without firing any lifecycle hook (the start/end pairing is preserved).
    let turn_index = history::reserve_turn_index(&app.session_history_file)?;
    app.fire_turn_start_hooks(turn_index);

    let audit_scope = if allow_commands
        && crate::ai::driver::commands::audit::parse_audit_command(&question).is_some()
    {
        crate::ai::driver::commands::audit::capture_previous_turn_scope(
            &app.session_history_file,
            &question,
        )
    } else {
        String::new()
    };
    let result = crate::ai::driver::commands::audit::AUDIT_SCOPE_CONTEXT.scope(audit_scope, async {
        let mut question_origin = if resume_turn {
            TurnQuestionOrigin::SchedulerResume
        } else if let Some(user_request) = forced_user_request {
            TurnQuestionOrigin::ForcedFollowup { user_request }
        } else if pending_side_note_turn {
            TurnQuestionOrigin::PendingSideNote
        } else {
            TurnQuestionOrigin::User
        };
        // Default audits retain the single foreground runner; only --deep enters planning.
        let (self_generated_audit, pending_audit) =
            if allow_commands {
                match crate::ai::driver::commands::audit::parse_audit_command(&question) {
                    Some(crate::ai::driver::commands::audit::AuditCommand::SelfGenerated {
                        fast, deep: false,
                    }) => (Some(fast), Some(PendingAudit::new(
                        crate::ai::driver::commands::audit::AuditCommand::SelfGenerated { fast, deep: false },
                    ))),
                    Some(crate::ai::driver::commands::audit::AuditCommand::Run {
                        instruction, fast, deep: false,
                    }) => match run_audit_subagent(app, &instruction, fast) {
                        Some(report) => {
                            question_origin = TurnQuestionOrigin::AuditFollowup {
                                user_request: Some(question.clone()),
                            };
                            question = crate::ai::driver::commands::audit::build_audit_fix_followup(
                                &instruction, &report,
                            );
                            (None, None)
                        }
                        None => {
                            return Err("audit subagent startup failed; requested audit coverage remains unresolved".into());
                        }
                    },
                    Some(command) => {
                        if let crate::ai::driver::commands::audit::AuditCommand::Run {
                            instruction, fast, ..
                        } = &command {
                            question = crate::ai::driver::commands::audit::build_audit_lead_request(
                                instruction, *fast, &app.current_model,
                            );
                        }
                        (None, Some(PendingAudit::new(command)))
                    }
                    None => (None, None),
                }
            } else {
                (None, None)
            };
        // Inject (session_id, turn_id) into task-local storage so downstream tool calls and
        // feedback write paths see the correct identity. turn_id is allocated atomically by the
        // session SQLite and covers normal, resume, and internal turns; it never repeats across
        // restarts or processes.
        let session_id = app.session_id.clone();
        let turn_id = turn_index;
        // Only the foreground main turn raises the "turn active" flag: child agents (sync /
        // background) hold their own private signal flags and always run under a
        // SUBAGENT_RESULT_SLOT scope, so they are excluded here. This flag makes Ctrl+C during
        // streaming=false gaps — prepare / thinking / phase switches / mid-turn compression —
        // cancel the current round instead of quitting the session. The guard is dropped
        // automatically when this future drops.
        let _foreground_turn_guard = (!crate::ai::driver::runtime_ctx::has_subagent_result_slot())
            .then(crate::ai::driver::signal::ForegroundTurnGuard::enter);
        if parked_foreground_wait_guard
            .is_some_and(crate::ai::driver::signal::ParkedForegroundWaitGuard::finish)
        {
            let _ = crate::ai::driver::runtime_ctx::SCHEDULER_WAKE
                .try_with(|wake| wake.interrupted.set(true));
            question.push_str("\n\n");
            question.push_str(
                crate::ai::driver::agent_routing::PARKED_FOREGROUND_INTERRUPT_MESSAGE,
            );
        }
        crate::ai::driver::runtime_ctx::TURN_IDENTITY
            .scope((session_id, turn_id), async {
                if allow_commands
                    && (crate::ai::driver::commands::compact::try_handle_compact_command(app, &question).await?
                        || crate::ai::driver::commands::distill_session::try_handle_distill_session_command(app, &question).await)
                {
                    return Ok(if should_quit { TurnOutcome::Quit } else { TurnOutcome::Continue });
                }
                // enable_tools' per-turn state must track the entire future rather than relying only on
                // run_turn_body's happy-path tail cleanup; abort / early returns also Drop it.
                let _enable_turn_guard =
                    crate::ai::tools::enable_tools::EnableTurnStateGuard::enter();
                // Rendering must run against a blocking stdout: `O_NONBLOCK` is a
                // file-status flag of the shared terminal description, so a stale flag
                // turns render writes into `EAGAIN` as soon as the pty buffer fills,
                // which the stream path reports as a failed request.
                crate::ai::driver::input::ensure_stdout_blocking();
                // Keep same-terminal side-note input listening (Ctrl+G) active for the whole turn
                // (prepare / streaming / thinking / tool execution / finalize). The RAII guard drops when
                // this future ends, restoring the canonical terminal so prompt_user input boxes between
                // turns are not affected by leftover cbreak. Sub-agents (depth>0) / background (terminal
                // output suppressed) / non-tty stdin are excluded by side_note_input_enabled(); no other
                // stdin consumer exists inside a turn (the input box only opens between turns, and
                // request_user_input only sets a flag without reading stdin), so cbreak owning stdin for
                // the whole duration has no conflicts.
                let _side_note_input =
                    if crate::ai::stream::side_note_input::side_note_input_enabled() {
                        Some(
                            crate::ai::stream::side_note_input::SideNoteInputGuard::spawn(
                                app.session_history_file.clone(),
                                app.session_id.clone(),
                                app.active_persona.id.clone(),
                                app.current_model.clone(),
                            ),
                        )
                    } else {
                        None
                    };
                // Pin decision-log persistence to the session that owns this
                // turn. `session_history_file` may point at a subagent child
                // history, and a concurrent session switch can retarget the
                // process-wide path; neither may reroute this turn's records.
                let decision_log_target = crate::ai::driver::decision_log::turn_persist_target(
                    &app.config.history_file,
                    &app.session_id,
                );
                crate::ai::driver::runtime_ctx::DECISION_LOG_TARGET
                    .scope(
                        decision_log_target,
                        async {
                            let fallback = pending_audit.clone();
                            let turn = run_turn_body(
                            app,
                            mcp_client,
                            skill_manifests,
                            history_count,
                            turn_index,
                            question,
                            question_origin,
                            attachments_text.clone(),
                            frozen_replies.clone(),
                            next_model.clone(),
                            precomputed_ocr,
                            one_shot_mode,
                            self_generated_audit,
                            pending_audit,
                            should_quit,
                            DelegationAdvisoryState::default(),
                            LlmSummaryBudget::default(),
                            );
                            if fallback.is_none() {
                                return turn.await;
                            }
                            let result = turn.await.map_err(|error| error.to_string());
                            match result {
                                Ok(outcome) => Ok(outcome),
                                Err(error) => {
                                    if let Some(pending) = fallback
                                        && let Some(report) = pending.recover_lead_error_with(
                                            app.last_turn_interrupted, |instruction, fast| {
                                                crate::ai::driver::print::print_line(&format!(
                                                    "\n[audit] Lead planning failed: {error}; running the original foreground audit."
                                                ));
                                                run_audit_scope_round(app, instruction, fast, None, true)
                                            },
                                        )
                                    {
                                        if let Some(report) = report {
                                            let crate::ai::driver::commands::audit::AuditCommand::Run { instruction, .. } = &pending.command else { unreachable!() };
                                            let fix_question = crate::ai::driver::commands::audit::build_audit_round_followup(instruction, &report, 1);
                                            return run_turn_body(
                                                app, mcp_client, skill_manifests, history_count, turn_index,
                                                fix_question, TurnQuestionOrigin::AuditFollowup { user_request: None },
                                                attachments_text, frozen_replies, next_model, None,
                                                one_shot_mode, None, pending.next_round(), should_quit,
                                                DelegationAdvisoryState::default(), LlmSummaryBudget::default(),
                                            ).await;
                                        }
                                        return Err(format!("audit lead planning failed and foreground startup failed: {error}").into());
                                    }
                                    Err(error.into())
                                }
                            }
                        },
                    )
                    .await
            })
            .await
    })
    .await;

    // Step 3: turn-end hook. Covers every return path (including the /audit shortcut), paired
    // with the start hook.
    app.fire_turn_end_hooks(turn_index);

    result
}

/// Run the audit subagent in the foreground and print its terminal report.
/// Returns the full report for the lead-agent fix loop, or `None` when the
/// subagent could not start (nothing to fix). `/audit` auto-fixes by default:
/// the caller feeds the returned report into the normal model loop instead of
/// ending the turn.
fn run_audit_subagent(app: &App, instruction: &str, fast: bool) -> Option<String> {
    // By default only cwd/skills are inherited, keeping unrelated parent conversation and
    // memory out of the audit task. But the subagent cannot see the parent conversation at
    // all, so it must be told explicitly what the main agent has changed: several
    // requirements are often modified in parallel, and only by seeing the current workspace
    // diff can the subagent judge which changes belong to this audit.
    let prompt = crate::ai::driver::commands::audit::build_audit_prompt(instruction);
    let description = if fast {
        format!("/audit --fast {instruction}")
    } else {
        format!("/audit {instruction}")
    };
    // fast mode: the audit-fast agent (fewer steps) carries the lightweight audit contract;
    // the model is pinned to the current session model (bypassing the automatic tier bump
    // from prompt-difficulty classification) and thinking is pinned to high; the timeout
    // shrinks accordingly.
    let agent_name = if fast { "audit-fast" } else { "audit" };
    let (hard_timeout, wrap_up_lead_time) = if fast {
        (
            crate::ai::driver::commands::audit::FAST_AUDIT_SUBAGENT_HARD_TIMEOUT,
            Some(crate::ai::driver::commands::audit::FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME),
        )
    } else {
        (
            crate::ai::driver::commands::audit::AUDIT_SUBAGENT_HARD_TIMEOUT,
            Some(crate::ai::driver::commands::audit::AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME),
        )
    };
    let mut args = serde_json::json!({
        "description": description,
        "prompt": prompt,
        "agent": agent_name,
    });
    if fast {
        args["model"] = serde_json::Value::String(app.current_model.clone());
        args["reasoning_effort"] = serde_json::Value::String("high".to_string());
    }
    match crate::ai::driver::tools::execute_direct_subagent_task(
        "slash-audit",
        &args,
        hard_timeout,
        wrap_up_lead_time,
    ) {
        Ok(result) => {
            crate::ai::driver::print::print_line(&format!(
                "\n{}",
                crate::ai::driver::commands::audit::terminal_audit_result(&result.content)
            ));
            Some(crate::ai::driver::commands::audit::audit_report_for_fix(
                &result.content,
            ))
        }
        Err(error) => {
            crate::ai::driver::print::print_line(&format!(
                "\n[audit] Unable to start audit subagent: {error}"
            ));
            None
        }
    }
}

#[derive(Clone)]
struct PendingAudit {
    command: crate::ai::driver::commands::audit::AuditCommand,
    round: u8,
    dispatch_attempted: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl PendingAudit {
    fn new(command: crate::ai::driver::commands::audit::AuditCommand) -> Self {
        Self {
            command,
            round: 1,
            dispatch_attempted: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    fn is_deep(&self) -> bool {
        matches!(
            self.command,
            crate::ai::driver::commands::audit::AuditCommand::Run { deep: true, .. }
                | crate::ai::driver::commands::audit::AuditCommand::SelfGenerated {
                    deep: true,
                    ..
                }
        )
    }

    fn mark_dispatch(&self) {
        self.dispatch_attempted
            .store(true, std::sync::atomic::Ordering::Release);
    }

    fn fallback_after_lead_error(&self, interrupted: bool) -> bool {
        self.is_deep()
            && !interrupted
            && self.round == 1
            && matches!(
                self.command,
                crate::ai::driver::commands::audit::AuditCommand::Run { .. }
            )
            && !self
                .dispatch_attempted
                .load(std::sync::atomic::Ordering::Acquire)
    }

    fn recover_lead_error_with<T>(
        &self,
        interrupted: bool,
        run: impl FnOnce(&str, bool) -> T,
    ) -> Option<T> {
        if !self.fallback_after_lead_error(interrupted) {
            return None;
        }
        let crate::ai::driver::commands::audit::AuditCommand::Run {
            instruction, fast, ..
        } = &self.command
        else {
            return None;
        };
        self.mark_dispatch();
        Some(run(instruction, *fast))
    }

    fn next_round(&self) -> Option<Self> {
        (self.is_deep() && self.round < 2).then(|| Self {
            round: self.round + 1,
            ..self.clone()
        })
    }
}

struct AuditDispatch {
    instruction: String,
    fast: bool,
    scopes: Option<Vec<String>>,
}

/// Plans and startup fallback must be consumed before any final response is committed.
fn pending_audit_dispatch_before_finalization(
    pending: Option<&PendingAudit>,
    assistant_text: &str,
    turn_messages: &[history::Message],
    interrupted: bool,
) -> Result<Option<AuditDispatch>, String> {
    let Some(pending) = pending.filter(|_| !interrupted) else {
        return Ok(None);
    };
    if !pending.is_deep() {
        return match &pending.command {
            crate::ai::driver::commands::audit::AuditCommand::SelfGenerated { fast, .. }
                if !crate::ai::driver::commands::audit::turn_successfully_spawned_audit_subagent(turn_messages) => {
                    Ok(Some(AuditDispatch {
                        instruction: assistant_text.to_string(),
                        fast: *fast,
                        scopes: None,
                    }))
                }
            _ => Ok(None),
        };
    }
    let plan = if pending.round == 1 {
        crate::ai::driver::commands::audit::parse_audit_scope_plan(assistant_text)
    } else if assistant_text.contains("<audit_plan>") {
        crate::ai::driver::commands::audit::parse_audit_followup_scope_plan(assistant_text)
    } else {
        return Ok(None);
    };
    let scopes = match plan {
        Ok(scopes) => Some(scopes),
        Err(error) if pending.round == 1 => {
            crate::ai::driver::print::print_line(&format!(
                "\n[audit] Lead scope plan unavailable: {error}; running the original foreground audit."
            ));
            None
        }
        Err(error) => return Err(format!("audit round-two plan rejected: {error}")),
    };
    match &pending.command {
        crate::ai::driver::commands::audit::AuditCommand::Run {
            instruction, fast, ..
        } => Ok(Some(AuditDispatch {
            instruction: instruction.clone(),
            fast: *fast,
            scopes,
        })),
        crate::ai::driver::commands::audit::AuditCommand::SelfGenerated { fast, .. } => {
            if scopes.is_none() {
                if crate::ai::driver::commands::audit::turn_successfully_spawned_audit_subagent(
                    turn_messages,
                ) {
                    return Ok(None);
                }
                crate::ai::driver::print::print_line(
                    "\n[audit] No audit child started successfully; running the foreground fallback.",
                );
            }
            Ok(Some(AuditDispatch {
                instruction: assistant_text.to_string(),
                fast: *fast,
                scopes,
            }))
        }
    }
}

/// Persist intermediate model output without rendering or publishing a committed serve body.
fn persist_audit_intermediate_output(
    app: &App,
    output: &TurnOutputState,
    response_model: &str,
    turn_messages: &mut Vec<history::Message>,
    one_shot_mode: bool,
    persisted_turn_messages: &mut usize,
) {
    if !output.assistant_recorded && !output.assistant_text.trim().is_empty() {
        turn_messages.push(history::Message {
            role: "assistant".into(),
            content: serde_json::Value::String(output.assistant_text.clone()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }
    persist_pending_turn_messages_for_model(
        app,
        response_model,
        one_shot_mode,
        turn_messages,
        persisted_turn_messages,
    );
}

enum TurnBodyStage {
    Finished(TurnOutcome),
    AuditFollowup {
        question: String,
        pending_audit: Option<PendingAudit>,
        delegation_advisory: DelegationAdvisoryState,
        llm_summary_budget: LlmSummaryBudget,
    },
}

/// Use the foreground runner for every scope so timeout, cancellation and V1 recovery stay shared.
fn run_audit_scope_round(
    app: &App,
    instruction: &str,
    fast: bool,
    scopes: Option<&[String]>,
    allow_startup_fallback: bool,
) -> Option<String> {
    use crate::ai::driver::{commands::audit, runtime_ctx};
    let fallback = audit::foreground_audit_fallback(instruction, fast, &app.current_model);
    let invocations = scopes
        .map(|scopes| {
            audit::foreground_audit_invocations(instruction, scopes, fast, &app.current_model)
        })
        .unwrap_or_default();
    let context = runtime_ctx::try_current();
    let cwd = runtime_ctx::effective_cwd().ok();
    let identity = runtime_ctx::TURN_IDENTITY.try_with(Clone::clone).ok();
    let handle = tokio::runtime::Handle::current();
    let run = |invocation: &audit::ForegroundAuditInvocation| {
        let Some(context) = &context else {
            return Err("foreground audit requires DRIVER_CTX".into());
        };
        let _runtime = handle.enter();
        let execute = || {
            crate::ai::driver::tools::execute_direct_subagent_task(
                &invocation.tool_call_id,
                &invocation.args,
                invocation.hard_timeout,
                invocation.wrap_up_lead_time,
            )
        };
        runtime_ctx::DRIVER_CTX.sync_scope(context.clone(), || {
            let execute = || match &identity {
                Some(identity) => runtime_ctx::TURN_IDENTITY.sync_scope(identity.clone(), execute),
                None => execute(),
            };
            match &cwd {
                Some(cwd) => runtime_ctx::SUBAGENT_CWD.sync_scope(cwd.clone(), execute),
                None => execute(),
            }
        })
    };
    let results = if invocations.len() > 1 {
        tokio::task::block_in_place(|| {
            execute_audit_round_with(&invocations, &fallback, allow_startup_fallback, &run)
        })
    } else {
        execute_audit_round_with(&invocations, &fallback, allow_startup_fallback, &run)
    };
    let mut reports = Vec::new();
    let mut started = false;
    for result in results {
        match result {
            Ok(result) => {
                started = true;
                crate::ai::driver::print::print_line(&format!(
                    "\n{}",
                    audit::terminal_audit_result(&result.content)
                ));
                reports.push(audit::audit_report_for_fix(&result.content));
            }
            Err(error) => {
                crate::ai::driver::print::print_line(&format!(
                    "\n[audit] Unable to start audit scope: {error}"
                ));
                reports.push(format!(
                    "Audit scope startup failed; coverage remains unresolved: {error}"
                ));
            }
        }
    }
    started.then(|| reports.join("\n\n===== Next audit scope =====\n\n"))
}

/// Attempt the prepared scopes together; only actual runner results can suppress startup fallback.
fn execute_audit_round_with(
    invocations: &[crate::ai::driver::commands::audit::ForegroundAuditInvocation],
    fallback: &crate::ai::driver::commands::audit::ForegroundAuditInvocation,
    allow_startup_fallback: bool,
    run: &(
         impl Fn(
        &crate::ai::driver::commands::audit::ForegroundAuditInvocation,
    ) -> Result<crate::ai::types::ToolResult, String>
         + Sync
     ),
) -> Vec<Result<crate::ai::types::ToolResult, String>> {
    if invocations.is_empty() {
        return vec![run(fallback)];
    }
    let mut results = if invocations.len() == 1 {
        vec![run(&invocations[0])]
    } else {
        std::thread::scope(|scope| {
            let handles = invocations
                .iter()
                .map(|invocation| scope.spawn(|| run(invocation)))
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err("foreground audit scope runner panicked".into()))
                })
                .collect::<Vec<_>>()
        })
    };
    if allow_startup_fallback && results.iter().all(Result::is_err) {
        results.push(run(fallback));
    }
    results
}

#[cfg(test)]
mod audit_orchestration_tests {
    use super::*;
    use crate::ai::driver::commands::audit;
    use crate::ai::types::{FunctionCall, ToolCall, ToolResult};
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    fn successful_audit_spawn_messages() -> Vec<history::Message> {
        vec![
            history::Message {
                role: "assistant".into(),
                content: serde_json::Value::Null,
                tool_calls: Some(vec![ToolCall {
                    id: "successful-audit-spawn".into(),
                    tool_type: "function".into(),
                    function: FunctionCall {
                        name: "task_spawn".into(),
                        arguments: r#"{"tasks":[{"agent":"audit"}]}"#.into(),
                    },
                }]),
                tool_call_id: None,
                reasoning_content: None,
            },
            history::Message {
                role: "tool".into(),
                content: serde_json::json!({
                    "tasks": [{"status": "spawned", "agent": "audit", "task_id": "audit-child", "pid": 1}]
                })
                .to_string()
                .into(),
                tool_calls: None,
                tool_call_id: Some("successful-audit-spawn".into()),
                reasoning_content: None,
            },
        ]
    }

    #[test]
    fn audit_orchestration_self_generated_plan_dispatches_scopes() {
        let pending = PendingAudit::new(audit::AuditCommand::SelfGenerated {
            fast: true,
            deep: true,
        });
        let plan = r#"Review the generated change. <audit_plan>{"scopes":["producer invariant","consumer invariant"]}</audit_plan>"#;
        for messages in [Vec::new(), successful_audit_spawn_messages()] {
            let dispatch =
                pending_audit_dispatch_before_finalization(Some(&pending), plan, &messages, false)
                    .unwrap()
                    .expect("a valid self-generated plan must dispatch its scopes");
            assert_eq!(dispatch.instruction, plan);
            assert!(dispatch.fast);
            assert_eq!(
                dispatch.scopes.unwrap(),
                ["producer invariant", "consumer invariant"]
            );
        }
    }

    #[test]
    fn audit_orchestration_self_generated_missing_or_invalid_plan_uses_foreground_fallback() {
        let pending = PendingAudit::new(audit::AuditCommand::SelfGenerated {
            fast: false,
            deep: true,
        });
        for text in [
            "Review the generated change",
            "<audit_plan>invalid</audit_plan>",
        ] {
            let dispatch =
                pending_audit_dispatch_before_finalization(Some(&pending), text, &[], false)
                    .unwrap()
                    .expect("an unavailable plan with no child must use the foreground fallback");
            assert_eq!(dispatch.instruction, text);
            assert!(!dispatch.fast);
            assert!(dispatch.scopes.is_none());
            assert!(
                pending_audit_dispatch_before_finalization(
                    Some(&pending),
                    text,
                    &successful_audit_spawn_messages(),
                    false,
                )
                .unwrap()
                .is_none()
            );
        }
    }

    #[test]
    fn audit_orchestration_self_generated_followup_requires_trigger_and_changed_axis() {
        let pending = PendingAudit::new(audit::AuditCommand::SelfGenerated {
            fast: false,
            deep: true,
        })
        .next_round()
        .expect("deep self-generated audits must allow a second round");
        assert_eq!(pending.round, 2);
        assert!(pending.next_round().is_none());
        let plan = r#"<audit_plan>{"scopes":["new consumer invariant"],"triggers":[{"trigger":"T1","evidence":"consumer coverage gap remains"}],"changed_axis":"previously unread consumer"}</audit_plan>"#;
        let dispatch = pending_audit_dispatch_before_finalization(Some(&pending), plan, &[], false)
            .unwrap()
            .expect("a compliant followup plan must dispatch");
        assert_eq!(dispatch.scopes.unwrap(), ["new consumer invariant"]);
        for invalid in [
            r#"<audit_plan>{"scopes":["repeat"]}</audit_plan>"#.to_string(),
            plan.replace("\"T1\"", "\"T4\""),
            plan.replace("consumer coverage gap remains", ""),
            plan.replace("previously unread consumer", ""),
        ] {
            let error =
                pending_audit_dispatch_before_finalization(Some(&pending), &invalid, &[], false)
                    .err()
                    .expect("round two must validate triggers, evidence, and changed axis");
            assert!(
                error.starts_with("audit round-two plan rejected: "),
                "{error}"
            );
        }
        assert!(
            pending_audit_dispatch_before_finalization(
                Some(&pending),
                "Verified dispositions are closed",
                &[],
                false,
            )
            .unwrap()
            .is_none()
        );
        assert!(
            pending_audit_dispatch_before_finalization(Some(&pending), plan, &[], true)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn audit_orchestration_preflight_rejection_still_dispatches_foreground_fallback() {
        let args = serde_json::json!({"tasks": [{"agent": "audit", "description": "review"}]});
        let error = crate::ai::tools::task_tools::execute_task_spawn(&args).unwrap_err();
        assert!(error.contains("Missing 'prompt'"), "{error}");
        let attempted = history::Message {
            role: "assistant".into(),
            content: serde_json::Value::Null,
            tool_calls: Some(vec![ToolCall {
                id: "rejected-spawn".into(),
                tool_type: "function".into(),
                function: FunctionCall {
                    name: "task_spawn".into(),
                    arguments: args.to_string(),
                },
            }]),
            tool_call_id: None,
            reasoning_content: None,
        };
        let rejected = history::Message {
            role: "tool".into(),
            content: serde_json::Value::String(format!("Error: {error}")),
            tool_calls: None,
            tool_call_id: Some("rejected-spawn".into()),
            reasoning_content: None,
        };
        assert!(!audit::turn_successfully_spawned_audit_subagent(&[
            attempted, rejected
        ]));
        let fallback =
            audit::foreground_audit_fallback("original instruction", false, "test-model");
        let calls = AtomicUsize::new(0);
        let results = execute_audit_round_with(&[], &fallback, true, &|invocation| {
            calls.fetch_add(1, Ordering::Relaxed);
            assert_eq!(invocation.tool_call_id, "slash-audit");
            assert!(
                invocation.args["prompt"]
                    .as_str()
                    .unwrap()
                    .contains("original instruction")
            );
            Ok(ToolResult {
                tool_call_id: invocation.tool_call_id.clone(),
                content: "foreground audit started".into(),
                task_report: None,
            })
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(results[0].is_ok());
    }

    #[test]
    fn audit_orchestration_failed_scoped_starts_use_original_foreground_fallback() {
        let scopes = vec!["producer invariant".into(), "consumer invariant".into()];
        let invocations =
            audit::foreground_audit_invocations("original", &scopes, false, "test-model");
        let fallback = audit::foreground_audit_fallback("original", false, "test-model");
        let calls = AtomicUsize::new(0);
        let results = execute_audit_round_with(&invocations, &fallback, true, &|invocation| {
            calls.fetch_add(1, Ordering::Relaxed);
            if invocation.tool_call_id != "slash-audit" {
                return Err("scope startup rejected".into());
            }
            Ok(ToolResult {
                tool_call_id: invocation.tool_call_id.clone(),
                content: "fallback started".into(),
                task_report: None,
            })
        });
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(results.iter().filter(|result| result.is_err()).count(), 2);
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
    }

    #[test]
    fn audit_orchestration_lead_error_fallback_and_round_limit() {
        let pending = PendingAudit::new(audit::AuditCommand::Run {
            instruction: "original".into(),
            fast: false,
            deep: true,
        });
        assert!(pending.fallback_after_lead_error(false));
        assert!(!pending.fallback_after_lead_error(true));
        let calls = AtomicUsize::new(0);
        assert_eq!(
            pending.recover_lead_error_with(false, |instruction, fast| {
                calls.fetch_add(1, Ordering::Relaxed);
                assert_eq!(instruction, "original");
                assert!(!fast);
                "foreground recovery"
            }),
            Some("foreground recovery")
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(
            pending
                .recover_lead_error_with(false, |_, _| panic!(
                    "must not duplicate a dispatched audit"
                ))
                .is_none()
        );
        assert!(!pending.fallback_after_lead_error(false));
        let round_two = pending.next_round().unwrap();
        assert_eq!(round_two.round, 2);
        assert!(round_two.next_round().is_none());
        assert!(!round_two.fallback_after_lead_error(false));
        let fallback = audit::foreground_audit_fallback("original", false, "test-model");
        let scoped = audit::foreground_audit_invocations(
            "original",
            &["new consumer".into()],
            false,
            "test-model",
        );
        let calls = AtomicUsize::new(0);
        let results = execute_audit_round_with(&scoped, &fallback, false, &|_| {
            calls.fetch_add(1, Ordering::Relaxed);
            Err("round two startup rejected".into())
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(results[0].is_err());
    }

    #[test]
    fn audit_orchestration_parallel_scopes_keep_timeout_wrap_up_and_v1_recovery() {
        let scopes = audit::parse_audit_scope_plan(
            r#"<audit_plan>{"scopes":["producer invariant","consumer invariant"]}</audit_plan>"#,
        )
        .unwrap();
        let invocations =
            audit::foreground_audit_invocations("original", &scopes, true, "test-model");
        let fallback = audit::foreground_audit_fallback("original", true, "test-model");
        assert_eq!(
            fallback.hard_timeout,
            audit::FAST_AUDIT_SUBAGENT_HARD_TIMEOUT
        );
        assert_eq!(
            fallback.wrap_up_lead_time,
            Some(audit::FAST_AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME)
        );
        assert_eq!(fallback.args["model"], "test-model");
        assert_eq!(fallback.args["reasoning_effort"], "high");
        let started = Arc::new(Barrier::new(2));
        let results = execute_audit_round_with(&invocations, &fallback, true, &|invocation| {
            if invocation.tool_call_id == "slash-audit" {
                return Err("unexpected fallback after a timeout result".into());
            }
            started.wait();
            assert_eq!(invocation.hard_timeout, audit::AUDIT_SUBAGENT_HARD_TIMEOUT);
            assert_eq!(
                invocation.wrap_up_lead_time,
                Some(audit::AUDIT_SUBAGENT_WRAP_UP_LEAD_TIME)
            );
            assert_eq!(invocation.args["agent"], "audit");
            assert!(invocation.args.get("response_schema").is_none());
            let content = if invocation.tool_call_id.ends_with('1') {
                "SUBAGENT_TIMEOUT_RECOVERY_V1\nstatus: timed_out\npreserved_child_history: /tmp/audit-test.sqlite\nAUDIT_CHECKPOINT: named consumer gap\nError: exceeded hard timeout"
            } else {
                "Completed consumer audit"
            };
            Ok(ToolResult {
                tool_call_id: invocation.tool_call_id.clone(),
                content: content.into(),
                task_report: None,
            })
        });
        assert_eq!(results.len(), 2);
        let report = results
            .into_iter()
            .map(|result| audit::audit_report_for_fix(&result.unwrap().content))
            .collect::<Vec<_>>()
            .join("\n");
        let followup = audit::build_audit_round_followup("original", &report, 1);
        assert!(followup.contains("SUBAGENT_TIMEOUT_RECOVERY_V1"));
        assert!(followup.contains("AUDIT_CHECKPOINT: named consumer gap"));
        assert!(followup.contains("Completed consumer audit"));
    }

    #[test]
    fn audit_orchestration_serve_stays_open_through_both_rounds() {
        use crate::ai::background::{self, ServeLiveKind};
        let app = crate::ai::middleware::test_util::test_app();
        assert!(app.cli.session.is_none());
        let mut pending = Some(PendingAudit::new(audit::AuditCommand::Run {
            instruction: "review the request-owned change".into(),
            fast: false,
            deep: true,
        }));
        let first_plan = r#"<audit_plan>{"scopes":["source invariant"]}</audit_plan>"#;
        let second_plan = r#"<audit_plan>{"scopes":["new consumer invariant"],"triggers":[{"trigger":"T1","evidence":"consumer coverage gap remains"}],"changed_axis":"previously unread consumer"}</audit_plan>"#;
        let (_, frames) = background::capture_serve_frames(|| {
            background::with_serve_live_streaming_for_test(true, || {
                for plan in [first_plan, second_plan] {
                    // Existing deltas remain previews; no accepted body or done marker is sent.
                    background::publish_serve_frame(ServeLiveKind::Delta, plan);
                    let dispatch = pending_audit_dispatch_before_finalization(
                        pending.as_ref(),
                        plan,
                        &[],
                        false,
                    )
                    .unwrap()
                    .expect("both audit plans must dispatch before finalization");
                    let output = TurnOutputState {
                        assistant_text: plan.into(),
                        ..Default::default()
                    };
                    let mut messages = Vec::new();
                    persist_audit_intermediate_output(
                        &app,
                        &output,
                        "test-model",
                        &mut messages,
                        true,
                        &mut 0,
                    );
                    assert_eq!(messages[0].content.as_str(), Some(plan));
                    let invocations = audit::foreground_audit_invocations(
                        &dispatch.instruction,
                        dispatch.scopes.as_deref().unwrap(),
                        dispatch.fast,
                        "test-model",
                    );
                    let fallback = audit::foreground_audit_fallback(
                        &dispatch.instruction,
                        dispatch.fast,
                        "test-model",
                    );
                    let results =
                        execute_audit_round_with(&invocations, &fallback, true, &|invocation| {
                            Ok(ToolResult {
                                tool_call_id: invocation.tool_call_id.clone(),
                                content: "round evidence".into(),
                                task_report: None,
                            })
                        });
                    assert!(results[0].is_ok());
                    pending = pending.as_ref().unwrap().next_round();
                }
                assert!(pending.is_none());
                assert!(
                    pending_audit_dispatch_before_finalization(
                        pending.as_ref(),
                        "Verified dispositions are closed",
                        &[],
                        false,
                    )
                    .unwrap()
                    .is_none()
                );
            });
        });
        assert_eq!(frames.len(), 2);
        assert!(frames.iter().all(|(kind, _)| *kind == ServeLiveKind::Delta));

        // Pin the production boundary as well as the frame-free intermediate path above.
        let source = include_str!("orchestrator.rs");
        let body = source
            .rsplit_once("async fn run_turn_body_round(")
            .unwrap()
            .1;
        let classify = body
            .find("let audit_dispatch = pending_audit_dispatch_before_finalization(")
            .unwrap();
        let handoff = body.find("return Ok(TurnBodyStage::AuditFollowup").unwrap();
        let finalize = body.find("let outcome = finalize_turn(").unwrap();
        assert!(classify < handoff && handoff < finalize);
        assert!(
            !body.contains("run_turn_body("),
            "audit handoff must not recursively re-enter the turn"
        );
    }

    #[test]
    fn critical_premises_fallbacks_share_synchronous_delivery_boundary() {
        let source = include_str!("orchestrator.rs");
        let body = source
            .rsplit_once("async fn run_turn_body_round(")
            .unwrap()
            .1;
        assert_eq!(body.matches("finalize_turn(").count(), 1);
        let call = body.split_once("let outcome = finalize_turn(").unwrap().1;
        let call = call.split_once(".await?").unwrap().0;
        assert!(call.contains("&output.assistant_text"));
        assert!(call.contains("gate.has_pending_critical_premises()"));
        let outer = source
            .rsplit_once("async fn run_turn_body(")
            .unwrap()
            .1
            .split_once("async fn run_turn_body_round(")
            .unwrap()
            .0;
        assert_eq!(
            outer
                .matches("let mut gate = FinalGateState::default()")
                .count(),
            1
        );
        assert!(outer.contains("&mut gate,"));
        assert!(body.contains("gate: &mut FinalGateState"));
        assert!(!body.contains("FinalGateState::default()"));
        assert_eq!(
            body.matches("gate.begin_audit_followup(&turn_messages)")
                .count(),
            1
        );

        let source = include_str!("finalize.rs");
        let finalizer = source
            .split_once("pub(super) async fn finalize_turn(")
            .unwrap()
            .1;
        let prepare = finalizer
            .find("prepare_critical_premises_delivery(")
            .unwrap();
        let publish = finalizer
            .find("subagent_result_payload_for_parent(")
            .unwrap();
        let record = finalizer.find("ensure_final_assistant_recorded(").unwrap();
        assert!(prepare < publish && publish < record);
        // The helper ends at its column-0 closing brace; the doc comment of the
        // next item is not part of it and may be reworded independently.
        let helper = source
            .split_once("fn prepare_critical_premises_delivery")
            .unwrap()
            .1
            .split_once("\n}\n")
            .unwrap()
            .0;
        assert!(!helper.contains(".await"));
        assert!(!helper.contains("review_critical_premises"));
    }

    #[test]
    fn audit_default_explicit_bypasses_lead_planning_and_scope_dispatch() {
        let source = include_str!("orchestrator.rs");
        let routing = source
            .split("// Default audits retain the single foreground runner;")
            .nth(1)
            .unwrap();
        let legacy = routing
            .split("AuditCommand::Run {")
            .nth(1)
            .unwrap()
            .split("Some(command) =>")
            .next()
            .unwrap();
        assert!(legacy.contains("run_audit_subagent(app, &instruction, fast)"));
        assert!(legacy.contains("build_audit_fix_followup"));
        assert!(!legacy.contains("build_audit_lead_request"));
        assert!(!legacy.contains("run_audit_scope_round"));
        assert!(!legacy.contains("PendingAudit::new"));
    }

    #[test]
    fn audit_default_bare_fallback_precedes_finalization_and_requires_successful_spawn() {
        let source = include_str!("orchestrator.rs");
        let body = source
            .rsplit_once("async fn run_turn_body_round(")
            .unwrap()
            .1;
        let dispatch = body
            .find("let audit_dispatch = pending_audit_dispatch_before_finalization(")
            .unwrap();
        let runner = body
            .find("run_audit_subagent(app, &instruction, fast)")
            .unwrap();
        let handoff = body.find("return Ok(TurnBodyStage::AuditFollowup").unwrap();
        let finalize = body.find("let outcome = finalize_turn(").unwrap();
        assert!(dispatch < runner && runner < handoff && handoff < finalize);
        assert!(!body[finalize..].contains("run_audit_subagent("));
        assert!(body[runner..finalize].contains("No verified audit outcome was produced"));

        for input in [
            "/audit ",
            "/audit -f  ",
            "/audit --fast\t",
            "/audit --deep",
            "/audit --deep --fast ",
        ] {
            let pending = PendingAudit::new(audit::parse_audit_command(input).unwrap());
            for messages in [
                Vec::new(),
                vec![successful_audit_spawn_messages()[0].clone()],
            ] {
                assert!(
                    pending_audit_dispatch_before_finalization(
                        Some(&pending),
                        "Audit task specification only",
                        &messages,
                        false,
                    )
                    .unwrap()
                    .is_some(),
                    "{input}: no successful child must force fallback"
                );
            }
            assert!(
                pending_audit_dispatch_before_finalization(
                    Some(&pending),
                    "Audited result",
                    &successful_audit_spawn_messages(),
                    false,
                )
                .unwrap()
                .is_none()
            );
            assert!(
                pending_audit_dispatch_before_finalization(
                    Some(&pending),
                    "Interrupted",
                    &[],
                    true,
                )
                .unwrap()
                .is_none()
            );
        }
    }

    #[test]
    fn audit_orchestration_final_responses_keep_the_normal_finalization_path() {
        for command in [
            audit::AuditCommand::Run {
                instruction: "original".into(),
                fast: false,
                deep: false,
            },
            audit::AuditCommand::SelfGenerated {
                fast: true,
                deep: false,
            },
        ] {
            let legacy = PendingAudit::new(command);
            assert!(!legacy.fallback_after_lead_error(false));
            assert!(legacy.next_round().is_none());
            assert!(
                pending_audit_dispatch_before_finalization(
                    Some(&legacy),
                    "<audit_plan>invalid</audit_plan>",
                    &successful_audit_spawn_messages(),
                    false,
                )
                .unwrap()
                .is_none()
            );
        }
        assert!(
            pending_audit_dispatch_before_finalization(
                None,
                "<audit_plan>ordinary prose</audit_plan>",
                &[],
                false
            )
            .unwrap()
            .is_none()
        );
        let round_two = PendingAudit::new(audit::AuditCommand::Run {
            instruction: "original".into(),
            fast: false,
            deep: true,
        })
        .next_round()
        .unwrap();
        assert!(
            pending_audit_dispatch_before_finalization(
                Some(&round_two),
                "Verified disposition evidence",
                &[],
                false
            )
            .unwrap()
            .is_none()
        );
        assert!(
            pending_audit_dispatch_before_finalization(
                Some(&round_two),
                "<audit_plan>invalid</audit_plan>",
                &[],
                false
            )
            .is_err()
        );
    }
}

/// Drain pending side-notes for the current target and inject them into the LLM
/// context. Called at the top of every iteration so guidance queued in the file
/// is seen by the next LLM request. Applies to foreground tasks and subagents
/// alike; subagents are targeted via task-local SUBAGENT_TASK_ID (falling back to
/// the AIOS_SUBAGENT_TASK_ID / SUBAGENT_TASK_ID env vars).
///
/// A `/bg`-family draft never reaches the queue: the side-note listener recognizes
/// it and detaches the terminal client itself, so only plain guidance is injected.
fn drain_side_notes_and_inject(
    app: &crate::ai::types::App,
    model: &str,
    parse_images: impl FnMut(
        &[String],
    ) -> Result<Option<crate::ai::driver::model::OcrExtraction>, String>,
    messages: &mut Vec<crate::ai::history::Message>,
    turn_messages: &mut Vec<crate::ai::history::Message>,
    persisted_turn_messages: &mut usize,
) -> Result<(), String> {
    let target = crate::ai::driver::side_note::current_target_id();
    let Some(batch) = crate::ai::driver::side_note::read_pending_side_notes(
        &app.session_history_file,
        target.as_deref(),
    )?
    else {
        return Ok(());
    };
    let assets_dir =
        crate::ai::driver::side_note::assets_dir_for_history(&app.session_history_file);
    let (canonical, injected) = crate::ai::driver::side_note::prepare_side_note_messages(
        batch.notes().to_vec(),
        model,
        &assets_dir,
        parse_images,
    )?;
    let n =
        crate::ai::driver::side_note::commit_side_note_snapshot(&batch, target.as_deref(), |_| {
            let previous_len = turn_messages.len();
            turn_messages.extend(canonical);
            // Even an ephemeral turn must commit queued input before clearing it.
            // The usual lifecycle cleanup still owns ephemeral-session removal.
            if !persist_pending_turn_messages(app, false, turn_messages, persisted_turn_messages) {
                turn_messages.truncate(previous_len);
                return Err("side-note canonical append failed; input remains queued".to_string());
            }
            messages.extend(injected);
            Ok(())
        })?;
    if n > 0 {
        crate::ai::driver::print::print_tool_note_line(
            "side-note",
            &format!("injected {n} note(s)"),
        );
    }
    Ok(())
}

/// Drain pending cross-session talk mail for this history file and inject it
/// into the LLM context. Called next to `drain_side_notes_and_inject` at the
/// top of every iteration. Subagent turns pass their own child history file,
/// so foreground mail never leaks into a subagent context.
fn drain_talk_and_inject(
    history_file: &std::path::Path,
    messages: &mut Vec<crate::ai::history::Message>,
    turn_messages: &mut Vec<crate::ai::history::Message>,
) {
    let pending = crate::ai::driver::talk::drain_talk(history_file);
    if pending.is_empty() {
        return;
    }
    {
        let injected = crate::ai::driver::talk::talk_to_messages(pending);
        let n = injected.len();
        messages.extend(injected.clone());
        turn_messages.extend(injected);
        crate::ai::driver::print::print_tool_note_line(
            "talk",
            &format!("injected {n} peer message(s)"),
        );
    }
}

/// Records the tools invoked by the current turn's last assistant message. `turn_messages`
/// contains only the canonical messages for this turn; `messages` is the full context
/// projection, so a failed first request must not inherit a previous turn's tool calls.
fn record_turn_tool_uses(
    turn_messages: &[crate::ai::history::Message],
    tools_used_this_turn: &mut rust_tools::cw::SkipSet<String>,
) {
    if let Some(last_assistant) = turn_messages.iter().rev().find(|m| m.role == "assistant")
        && let Some(tool_calls) = &last_assistant.tool_calls
    {
        for tc in tool_calls {
            tools_used_this_turn.insert(tc.function.name.clone());
        }
    }
}

async fn run_turn_body(
    app: &mut App,
    mcp_client: &SharedMcpClient,
    skill_manifests: &[crate::ai::skills::SkillManifest],
    history_count: usize,
    turn_index: usize,
    mut question: String,
    mut question_origin: TurnQuestionOrigin,
    attachments_text: String,
    frozen_replies: Vec<serde_json::Value>,
    next_model: String,
    mut precomputed_ocr: Option<crate::ai::driver::model::OcrExtraction>,
    one_shot_mode: bool,
    mut self_generated_audit: Option<bool>,
    mut pending_audit: Option<PendingAudit>,
    should_quit: bool,
    mut delegation_advisory: DelegationAdvisoryState,
    mut llm_summary_budget: LlmSummaryBudget,
) -> Result<TurnOutcome, Box<dyn std::error::Error>> {
    // Audit followups are internal stages of one logical turn, not new user turns.
    let mut gate = FinalGateState::default();
    loop {
        match run_turn_body_round(
            app,
            mcp_client,
            skill_manifests,
            history_count,
            turn_index,
            question,
            &question_origin,
            attachments_text.clone(),
            frozen_replies.clone(),
            next_model.clone(),
            precomputed_ocr.take(),
            one_shot_mode,
            self_generated_audit,
            pending_audit,
            should_quit,
            delegation_advisory,
            llm_summary_budget,
            &mut gate,
        )
        .await?
        {
            TurnBodyStage::Finished(outcome) => return Ok(outcome),
            TurnBodyStage::AuditFollowup {
                question: followup,
                pending_audit: next_audit,
                delegation_advisory: next_advisory,
                llm_summary_budget: next_budget,
            } => {
                question = followup;
                question_origin = TurnQuestionOrigin::AuditFollowup { user_request: None };
                self_generated_audit = None;
                pending_audit = next_audit;
                delegation_advisory = next_advisory;
                llm_summary_budget = next_budget;
            }
        }
    }
}

async fn run_turn_body_round(
    app: &mut App,
    mcp_client: &SharedMcpClient,
    skill_manifests: &[crate::ai::skills::SkillManifest],
    history_count: usize,
    turn_index: usize,
    question: String,
    question_origin: &TurnQuestionOrigin,
    attachments_text: String,
    frozen_replies: Vec<serde_json::Value>,
    next_model: String,
    precomputed_ocr: Option<crate::ai::driver::model::OcrExtraction>,
    one_shot_mode: bool,
    self_generated_audit: Option<bool>,
    pending_audit: Option<PendingAudit>,
    should_quit: bool,
    delegation_advisory: DelegationAdvisoryState,
    mut llm_summary_budget: LlmSummaryBudget,
    gate: &mut FinalGateState,
) -> Result<TurnBodyStage, Box<dyn std::error::Error>> {
    // Clear the previous round's interrupt flag at the start of every round so it
    // reflects only whether THIS round was interrupted by Ctrl+C.
    app.last_turn_interrupted = false;
    // Requesting user input is a turn-level side channel from the tool layer to the
    // driver; clear stale state first so an abnormally-exited previous round does not
    // carry its pending continuation into the current turn.
    crate::ai::tools::skill_tools::clear_pending_user_input_request();
    // The reasoning-items side channel is turn-scoped in-memory state: clear it at the
    // start of each round so the previous round's encrypted reasoning does not leak
    // into this round's request (its call_id would no longer match either).
    app.turn_reasoning_items.clear();
    app.turn_tool_errors.clear();
    let TurnPreparation {
        mut skill_turn,
        mut messages,
        mut persistable_context,
        mut turn_messages,
        mut persisted_turn_messages,
        max_iterations,
        pending_image_digests,
    } = match prepare_turn(
        app,
        mcp_client,
        skill_manifests,
        history_count,
        turn_index,
        &question,
        question_origin,
        &attachments_text,
        &frozen_replies,
        &next_model,
        precomputed_ocr,
    )
    .await
    {
        Ok(prep) => prep,
        Err(err) => return Err(err),
    };

    // The notice body is now in messages. Retries, tool routing, and runtime
    // task anchors consume the original question for a resumed turn.
    let question = if matches!(question_origin, TurnQuestionOrigin::SchedulerResume) {
        crate::ai::driver::runtime_ctx::scheduler_original_question()
    } else {
        question
    };

    // Bare commands receive the same frozen scope as explicit and deep audits.
    if let Some(fast) = self_generated_audit {
        crate::ai::driver::commands::audit::inject_self_generated_audit_note(&mut messages, fast);
        crate::ai::driver::print::print_tool_note_line(
            "audit",
            if fast {
                "/audit -f 未带指令：审计内容由 lead agent 自生成"
            } else {
                "/audit 未带指令：审计内容由 lead agent 自生成"
            },
        );
    }
    if let Some(crate::ai::driver::commands::audit::AuditCommand::SelfGenerated {
        fast,
        deep: true,
    }) = pending_audit.as_ref().map(|pending| &pending.command)
    {
        messages.push(history::Message {
            role: history::ROLE_INTERNAL_NOTE.into(),
            content: serde_json::Value::String(
                crate::ai::driver::commands::audit::build_audit_lead_request(
                    "Audit only the previous user turn's changes",
                    *fast,
                    &app.current_model,
                ),
            ),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        });
    }

    persist_pending_turn_messages(
        app,
        one_shot_mode,
        &turn_messages,
        &mut persisted_turn_messages,
    );

    // History-budget compression is owned by prepare_turn (it builds the projection with
    // summaries / overflow pointers according to history_max_chars); the mid-turn budget
    // path handles the fallback for very long rounds. Do not attach a second pipeline
    // pass here — whether really compressing or observe-only, it would add clone+infer
    // cost every turn, and a real second pass would drop unrecoverable context. The
    // pipeline module stays as optional test/observation infrastructure; callers mount it
    // explicitly per stage when needed.

    let mut supervisor = TurnSupervisor::default();
    supervisor.progress.delegation_advisory = delegation_advisory;
    supervisor.progress.delegation_required =
        crate::ai::driver::runtime_ctx::current_subagent_depth() == 0
            && crate::ai::skills::delegation_required(
                skill_turn.matched_skill_names(),
                skill_manifests,
            );
    let mut force_final_response = false;
    let mut pre_timeout_wrap_up_requested = false;
    let mut output = TurnOutputState::default();
    // Collect the names of explicit-enabled tools actually called this turn; used to age
    // out unused entries at the end of the turn.
    let mut tools_used_this_turn: rust_tools::cw::SkipSet<String> =
        rust_tools::cw::SkipSet::default();
    // Count stream-read-interruption truncations (stream_error) separately. They are
    // unrelated to overlong model output (network jitter / server-side stream drop), so
    // they neither participate in reasoning downgrades nor accumulate
    // consecutive_truncations; still, sustained stream drops need a bounded fallback, or
    // a background task with a usize::MAX iteration budget would retry forever.
    // Save the reasoning-effort override in effect when this turn starts (either the
    // user's explicit `/model effort` choice, or None = model default). Truncation
    // retries temporarily lower it to Low to give the output-token budget to actual
    // content; restore it uniformly at turn end (including all break exits) so the
    // user's session-level setting is never polluted.
    // Likewise save the runtime force-off switch: the reasoning-only recovery may set it
    // to force the thinking chain of always-thinking models off; truncation retries never
    // change it. Restore it at turn end so later turns are unaffected.
    // Similarly save the adaptive max_tokens override: on a zero-output truncation we
    // automatically lower max_tokens and retry. The downgrade is temporary — restore the
    // original value as soon as there is normal output (normal completion or normal
    // truncation), because the original value is itself reasonable (the first request
    // succeeded). Also restored as a safety net at turn end.
    let mut retry = TurnRetryState::capture(app);
    // VL image-digest (429 TPM mitigation) state: pending_digest_source holds the
    // untruncated raw text (including reasoning) of the previous round's tool-call
    // response, used as the source to piggyback the digest parse; once
    // image_digest_resolved is set, the image has either been replaced by a digest or,
    // when neither path could obtain one, kept as the user decided — in both cases we
    // stop retrying every round instead of repeatedly firing fallback requests.
    let mut pending_digest_source: Option<String> = None;
    let mut image_digest_resolved = false;
    // Cross-turn image digest: record this round's resolved digest (content fingerprint,
    // digest, original image paths); persist it into the history metadata table on
    // normal turn end, and on the next turn load history with the same fingerprint to
    // retrieve the digest and replace the old image, avoiding resending the previous
    // turn's image in the new round.
    let mut turn_digest: Option<(String, String, Vec<String>)> = None;
    // Mutation targets rejected by preflight must get prioritized scoped-instruction
    // budget at every subsequent prompt rebuild this turn; it cannot be consumed once,
    // because intermediate reads and mid-turn compression may make the same mutation
    // target disappear from observable history and get re-paused.
    // Preflight pause state persists across turns via `app.scoped_preflight_required`
    // (populated at turn end below): a mutation paused on the last iteration of a
    // previous turn must not be re-paused at the start of the next turn just because
    // the per-turn record was dropped.
    let mut scoped_preflight_targets = ScopedPreflightTargets {
        required: std::mem::take(&mut app.scoped_preflight_required),
    };
    let loop_result = 'turn: loop {
        let iteration = supervisor.next_iteration();
        let effective_max_iterations = supervisor.effective_max_iterations(max_iterations);
        if crate::ai::background::live_background_active() {
            app.cli.background = true;
        }
        // From round two onward, replace the images inlined in user messages of the
        // request projection with the textual digest produced in the previous round, to
        // avoid replaying base64 in the tool loop and tripping Doubao/Ark-side 429 TPM
        // rate limits. Prefer piggybacking the previous response to parse the digest;
        // fall back to a single one-off VL request with tools disabled; if both fail,
        // keep the original image. Only the request-projection messages change; the
        // canonical turn_messages are untouched. Placed before the mcp-lock block: the
        // fallback request contains .await and must never hold a std::Mutex across it.
        if !image_digest_resolved && iteration >= 2 {
            // Handle only THIS turn's user images: target the current real user message,
            // and only when it carries an image. The head of `messages` may load images
            // from earlier turns in history (only old images without a persisted digest,
            // e.g. legacy sessions — ones with a digest were already replaced with text
            // during prepare), and a `read_file` image followup is a later synthetic user
            // message carrying a different image. The digests we collect/generate describe
            // only this turn's attachments (instruction injection follows the current user
            // message, and the fallback uses app.attached_image_files = current turn), so
            // using them on either of those would mismatch. What we swap out here is this
            // turn's original attachment — replayed every round in the request projection
            // and exactly the digest target.
            if let Some(idx) =
                crate::ai::request::current_user_image_message_index(&messages, &turn_messages)
            {
                let image_paths = app.attached_image_files.clone();
                let digest = match pending_digest_source
                    .as_deref()
                    .and_then(crate::ai::request::parse_digest)
                {
                    Some(d) => Some(d),
                    None => {
                        crate::ai::request::describe_image_for_digest(
                            app,
                            &next_model,
                            &image_paths,
                        )
                        .await
                    }
                };
                if let Some(digest) = digest {
                    crate::ai::request::swap_images_with_digest(
                        &mut messages[idx].content,
                        &digest,
                        &image_paths,
                    );
                    // The instruction travelled as its own synthetic message so it
                    // stayed outside the current-user-input envelope; drop it with
                    // the image it described.
                    crate::ai::request::remove_digest_instruction_message(&mut messages);
                    // Cross-turn digest: record this round's digest into turn_digest; on normal turn
                    // completion it is persisted into the history metadata (see the Ok(_) branch below),
                    // and when the next turn loads history the fingerprint retrieves the digest to replace
                    // the old image, avoiding cross-turn image re-sends.
                    // The fingerprint must come from turn_messages (canonical), not the just-replaced
                    // messages[idx]: the request projection carries injected image-processing protocol
                    // instructions / reminders whose parts are not persisted, while the loading side
                    // (replace_old_images_with_persisted_digests) fingerprints the raw persisted content —
                    // only the canonical version matches. If turn_messages has no image-bearing user
                    // message (e.g. a resume turn dropped the image), skip silently without persisting.
                    if let Some(fp) =
                        crate::ai::request::last_image_user_message_fingerprint(&turn_messages)
                    {
                        turn_digest = Some((fp, digest, image_paths));
                    }
                }
                image_digest_resolved = true;
            } else {
                image_digest_resolved = true;
            }
        }
        {
            let mc = mcp_client.lock().unwrap();
            let scoped_project_instructions_ready = refresh_skill_turn_for_iteration(
                app,
                &mc,
                skill_manifests,
                &question,
                iteration,
                &mut skill_turn,
                scoped_preflight_targets.required(),
                &mut messages,
            );
            if !scoped_project_instructions_ready {
                let targets = scoped_preflight_targets
                    .required()
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                break 'turn Err(std::io::Error::other(format!(
                    "failed to load target-scoped project instructions before mutation: {targets}"
                ))
                .into());
            }
        }
        if crate::ai::driver::runtime_ctx::take_subagent_wrap_up_request() {
            pre_timeout_wrap_up_requested = true;
            record_force_final_reason(
                &mut messages,
                &mut turn_messages,
                "subagent_pre_timeout_wrap_up",
                iteration,
                None,
            );
            force_final_response = true;
            inject_subagent_pre_timeout_wrap_up_note(&mut messages);
        }
        // Side-note real-time guidance: at the top of every iteration, guidance queued in the file
        // is injected into context so the next LLM request sees it immediately. Applies to
        // foreground tasks and subagents alike; subagents are targeted via task-local
        // SUBAGENT_TASK_ID (falling back to the AIOS_SUBAGENT_TASK_ID / SUBAGENT_TASK_ID env vars).
        // A `/bg`-family draft never lands in the queue — the side-note listener handles it
        // directly — so every drained note is plain guidance.
        if let Err(error) = drain_side_notes_and_inject(
            app,
            &next_model,
            |images| {
                crate::ai::driver::model::parse_attached_images_for_input(
                    mcp_client,
                    &app.config.vl_default_model,
                    images,
                )
            },
            &mut messages,
            &mut turn_messages,
            &mut persisted_turn_messages,
        ) {
            break 'turn Err(error.into());
        }
        drain_talk_and_inject(&app.session_history_file, &mut messages, &mut turn_messages);
        supervisor
            .progress
            .delegation_advisory
            .observe_current_turn_messages(&turn_messages);
        let active_skill_name = skill_turn.primary_skill_name().map(str::to_string);
        let compression_report = CompressionReport::default();
        let mut response_model = None;
        let iteration_started_at = Instant::now();
        let execution = match execute_turn_iteration(
            app,
            &next_model,
            &mut response_model,
            &mut messages,
            &mut persistable_context,
            &mut llm_summary_budget,
            &turn_messages,
            one_shot_mode,
            &mut persisted_turn_messages,
            should_quit,
            force_final_response,
            output.terminal_dedupe_candidate.as_deref(),
            active_skill_name.as_deref(),
            iteration,
            compression_report,
        )
        .await
        {
            Ok(e) => e,
            Err(err) => break 'turn Err(err),
        };
        // Usage belongs only to the request snapshot that produced this response.
        // Consume missing usage too, before digest-only or wrap-up paths can skip
        // the normal response handler and leave a pending observation behind.
        let usage_prompt = match &execution {
            IterationExecution::Truncated(sr) | IterationExecution::FinalResponse(sr) => {
                Some((sr.usage_prompt_tokens, sr.usage_cached_prompt_tokens))
            }
            IterationExecution::ToolCall(tce) => Some((
                tce.stream_result.usage_prompt_tokens,
                tce.stream_result.usage_cached_prompt_tokens,
            )),
            _ => None,
        };
        let accepted_usage = app
            .last_known_prompt_tokens
            .as_mut()
            .is_some_and(|feedback| {
                feedback.record_usage(
                    &app.session_id,
                    response_model.as_deref(),
                    usage_prompt.map(|(prompt, _)| prompt),
                )
            });
        app.last_known_cached_prompt_tokens = usage_prompt
            .filter(|_| accepted_usage)
            .map(|(prompt, cached)| cached.min(prompt));
        if !accepted_usage {
            app.last_known_prompt_tokens = None;
        }
        // The pre-timeout wrap-up signal fires mid-model-request: abandon the current request
        // and enter a forced wrap-up iteration immediately instead of waiting for the current
        // (possibly very long) iteration to finish naturally. Consume the signal so the next
        // iteration's top does not inject it again.
        if matches!(&execution, IterationExecution::WrapUpFinal) {
            let _ = crate::ai::driver::runtime_ctx::take_subagent_wrap_up_request();
            pre_timeout_wrap_up_requested = true;
            record_force_final_reason(
                &mut messages,
                &mut turn_messages,
                "subagent_pre_timeout_wrap_up",
                iteration,
                None,
            );
            force_final_response = true;
            inject_subagent_pre_timeout_wrap_up_note(&mut messages);
            continue 'turn;
        }
        // A sub-agent model request that runs past its wall-clock budget is cut by
        // the iteration layer. Spend one no-tool wrap-up round on the evidence
        // already collected; if that round also expires, report the partial text
        // instead of issuing another request.
        // A delivered response ends the current stuck stretch and restores the spaced
        // stream-recovery budget. Record before the timeout wrap-up conversion below can
        // turn a RequestDeadlineExceeded partial into a FinalResponse: timeout text is not
        // a delivered response and keeps the stretch's budget.
        retry.note_iteration_execution(&execution);
        let execution = match execution {
            IterationExecution::RequestDeadlineExceeded(partial) => {
                if force_final_response {
                    let mut partial = partial;
                    if partial.assistant_text.trim().is_empty() {
                        // A cut-short audit may still have published AUDIT_CHECKPOINT
                        // records. Republish them as explicitly unverified partial
                        // evidence instead of discarding the whole run.
                        partial.assistant_text =
                            crate::ai::driver::audit_recovery::request_budget_recovery_text(
                                app.current_agent.as_str(),
                                &messages,
                            )
                            .unwrap_or_else(|| SUBAGENT_REQUEST_BUDGET_EMPTY_RESULT.to_string());
                    }
                    IterationExecution::FinalResponse(partial)
                } else {
                    // The parent's pre-timeout signal and this budget express the
                    // same intent; consume it so the next iteration does not inject
                    // a second wrap-up note.
                    let _ = crate::ai::driver::runtime_ctx::take_subagent_wrap_up_request();
                    pre_timeout_wrap_up_requested = true;
                    record_force_final_reason(
                        &mut messages,
                        &mut turn_messages,
                        "subagent_model_request_deadline",
                        iteration,
                        None,
                    );
                    force_final_response = true;
                    // Keep text that arrived before the cutoff (audit checkpoints,
                    // partial reports): the wrap-up round must see it.
                    if !partial.assistant_text.trim().is_empty() {
                        let assistant_message = history::Message {
                            role: "assistant".to_string(),
                            content: serde_json::Value::String(partial.assistant_text),
                            tool_calls: None,
                            tool_call_id: None,
                            reasoning_content: None,
                        };
                        messages.push(assistant_message.clone());
                        turn_messages.push(assistant_message);
                        // Persist before the wrap-up request: if the parent's hard timeout
                        // aborts this sub-agent mid-request, recovery reads only the
                        // persisted history and would otherwise lose the partial output.
                        persist_pending_turn_messages_for_model(
                            app,
                            response_model.as_deref().unwrap_or(&app.current_model),
                            one_shot_mode,
                            &turn_messages,
                            &mut persisted_turn_messages,
                        );
                    }
                    inject_subagent_request_budget_wrap_up_note(&mut messages);
                    continue 'turn;
                }
            }
            other => other,
        };
        let was_final_response = matches!(&execution, IterationExecution::FinalResponse(_));
        let had_tool_call_execution = matches!(&execution, IterationExecution::ToolCall(_));
        if let IterationExecution::RequestFailed(failure) = &execution {
            output.request_error_detail = Some(failure.detail.clone());
        }
        supervisor
            .progress
            .delegation_advisory
            .observe_execution(&execution);
        // Piggyback collection: while the image digest is unresolved, cache this round's
        // untruncated tool-call response text (assistant_text + reasoning_text). At the top
        // of the next loop round we try to parse a digest from it; a hit saves one fallback
        // request. The stream_result raw text must be used — the assistant narration
        // written back to messages is truncated to 800 chars and may cut off the digest's
        // trailing sentinel.
        if !image_digest_resolved && let IterationExecution::ToolCall(tce) = &execution {
            let sr = &tce.stream_result;
            pending_digest_source = Some(format!("{}\n{}", sr.assistant_text, sr.reasoning_text));
        }
        // Digest-only guard: the injected digest instruction can make the first round
        // return ONLY the image digest — no answer, no tool calls. The terminal strips
        // the digest, so ending the turn here looks like the model was interrupted and
        // answered nothing. Instead, cache the digest as the pending source and continue
        // the loop: the top of iteration 2 swaps the image for the digest and asks the
        // model again to answer the user's actual question. The guard only fires while
        // the image digest is unresolved (before iteration 2, since the swap block above
        // always resolves it by then) and never on a forced final (interrupt / iteration
        // limit / health hard-stop), so it can convert at most one round per turn.
        if !image_digest_resolved
            && !force_final_response
            && let IterationExecution::FinalResponse(sr) = &execution
        {
            let raw = format!("{}\n{}", sr.assistant_text, sr.reasoning_text);
            if crate::ai::request::is_digest_only_response(&raw) {
                pending_digest_source = Some(raw);
                continue 'turn;
            }
        }
        {
            let mc = mcp_client.lock().unwrap().routing_snapshot();
            // Empty-response retry count: give up after more than 5 consecutive empty
            // responses to avoid wasting iteration budget
            if matches!(execution, IterationExecution::EmptyResponse) {
                retry.consecutive_empty_responses += 1;
                if retry.consecutive_empty_responses > 5 {
                    crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                        "  ✗ {} consecutive empty responses; giving up retry",
                        retry.consecutive_empty_responses
                    ));
                    output.assistant_text = "[Model returned empty responses repeatedly; please retry or switch models]".to_string();
                    break 'turn Ok(None);
                }
                // Spaced retry instead of blind back-to-back resends: consecutive empty
                // responses are usually a short provider outage (HTTP 200, no content) that
                // clears within tens of seconds — every immediate retry lands inside the
                // fault window (observed: 6/6 failures, then a manual retry 15s later
                // succeeded). Back off exponentially (2s, 4s, 8s, then capped at 10s) so
                // later attempts land after recovery, and append an in-memory note so the
                // retried request body differs from the failed one (guards against
                // deterministic gateway/cache failures on byte-identical prompts). No model
                // downgrade here: the failure is transient, not a model-capability issue.
                append_empty_response_retry_note(&mut messages, retry.consecutive_empty_responses);
                const EMPTY_RESPONSE_RETRY_BACKOFF_BASE_SECS: u64 = 2;
                const EMPTY_RESPONSE_RETRY_BACKOFF_MAX_SECS: u64 = 10;
                let shift = retry.consecutive_empty_responses.saturating_sub(1).min(3) as u32;
                let backoff = Duration::from_secs(
                    EMPTY_RESPONSE_RETRY_BACKOFF_BASE_SECS
                        .saturating_mul(1u64 << shift)
                        .min(EMPTY_RESPONSE_RETRY_BACKOFF_MAX_SECS),
                );
                crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                    "  ▲ empty response #{}, backing off {}s before retrying",
                    retry.consecutive_empty_responses,
                    backoff.as_secs()
                ));
                if crate::ai::request::sleep_with_cancel(app, backoff).await {
                    // User interrupted (Ctrl+C) or shut down during the backoff: end the turn
                    // through the same path as a mid-stream cancel (finish_interrupted_turn).
                    // That flushes pending turn messages to canonical history and returns a
                    // TurnOutcome, so we must exit via `Ok(Some(outcome))` (which skips
                    // finalize_turn): a bare `Ok(None)` would hit finalize_turn's empty-text
                    // branch, which neither persists this turn's rounds nor shows anything but
                    // "no response". Goal-continuation logic keys on last_turn_interrupted
                    // (set inside finish_interrupted_turn) to keep goal mode.
                    let outcome = finish_interrupted_turn(
                        app,
                        one_shot_mode,
                        &turn_messages,
                        &mut persisted_turn_messages,
                        should_quit,
                    );
                    break 'turn Ok(Some(outcome));
                }
            } else {
                retry.consecutive_empty_responses = 0;
            }
            // Truncation retry count: give up when repeated truncations (output cap / truncated
            // tool JSON) still cannot converge, to avoid endless retries burning budget. The
            // threshold is 3: it gives the model two chances to shrink and rewrite.
            if let IterationExecution::Truncated(stream_result) = &execution {
                // Reset tool-loop detection: repeated calls during truncation retries are expected
                // behavior and must not be misjudged as a tool dead-loop that triggers a hard-stop
                // convergence.
                supervisor.mark_truncation_skip();

                let is_degenerate_repetition = stream_result
                    .finish_reason_value
                    .as_deref()
                    .is_some_and(|reason| reason == DEGENERATE_REPETITION_FINISH_REASON);
                let is_provider_control_leak = stream_result
                    .finish_reason_value
                    .as_deref()
                    .is_some_and(|reason| {
                        reason == crate::ai::stream::PROVIDER_CONTROL_LEAK_FINISH_REASON
                    });
                let is_corrupted_reasoning = stream_result
                    .finish_reason_value
                    .as_deref()
                    .is_some_and(|reason| reason == CORRUPTED_REASONING_FINISH_REASON);

                if is_provider_control_leak {
                    retry.consecutive_provider_control_leaks += 1;
                    retry.consecutive_truncations = 0;
                    retry.consecutive_degenerate_repetitions = 0;
                    retry.consecutive_stream_errors = 0;
                    if retry.consecutive_provider_control_leaks
                        >= PROVIDER_CONTROL_LEAK_MAX_ATTEMPTS
                    {
                        output.assistant_text =
                            "[Model response was malformed: provider control markers leaked into the reasoning channel twice. No tool calls from those responses were executed; please retry or switch models.]"
                                .to_string();
                        break 'turn Ok(None);
                    }
                    crate::ai::driver::print::print_tool_note_line(
                        "stream",
                        "provider control markers leaked into reasoning; discarding the response and retrying once",
                    );
                } else if is_corrupted_reasoning {
                    // Content-triggered corruption: the provider's token stream decoded
                    // into non-text. More tokens or lower effort cannot fix it, so it gets
                    // one automatic continuation retry and then an honest stop instead of
                    // the effort/max_tokens ladder.
                    retry.consecutive_corrupted_reasoning += 1;
                    retry.consecutive_truncations = 0;
                    retry.consecutive_degenerate_repetitions = 0;
                    retry.consecutive_stream_errors = 0;
                    if retry.consecutive_corrupted_reasoning >= CORRUPTED_REASONING_MAX_ATTEMPTS {
                        // The last automatic continuation carries no answer when the
                        // retry also corrupts; drop it so the turn does not end on a
                        // dangling synthetic user message.
                        if messages.last().is_some_and(|message| {
                            crate::ai::history::is_runtime_synthetic_user_message(message)
                                && message.content.as_str() == Some("continue")
                        }) {
                            messages.pop();
                        }
                        output.assistant_text =
                            "[Model output was stopped: the reasoning stream decoded into invalid text (replacement or control characters) on repeated attempts. Those generations were discarded instead of being persisted; the runtime already retried automatically. Please retry this request or switch models for the next turn.]"
                                .to_string();
                        break 'turn Ok(None);
                    }
                    crate::ai::driver::print::print_tool_note_line(
                        "stream",
                        "reasoning stream decoded into invalid text; discarding the response and retrying with a continuation turn",
                    );
                } else if is_degenerate_repetition {
                    // Separate failure mode from output-length truncation: the model looped on one
                    // phrase (reasoning or visible content), detected locally or reported by the
                    // server. The generic effort/max_tokens ladder cannot fix a content-triggered
                    // loop — the model re-generates the same loop from the same context — so do not
                    // burn extra downgraded generations on it.
                    retry.consecutive_degenerate_repetitions += 1;
                    // A degenerate stop is not a length truncation: keep the two budgets independent
                    // so a later length truncation still starts from the top of its own ladder.
                    retry.consecutive_truncations = 0;
                    if retry.consecutive_degenerate_repetitions
                        >= DEGENERATE_REPETITION_MAX_ATTEMPTS
                    {
                        // Budget exhausted (original generation + corrective retry). Finalize
                        // honestly: never burn more generations on a content-triggered loop, and
                        // never leave the misleading generic "shrink output" placeholder.
                        let partial_text = stream_result.assistant_text.trim();
                        let has_visible_text = !partial_text.is_empty();
                        crate::ai::driver::decision_log::log_degenerate_repetition_stop(
                            crate::ai::driver::decision_log::get_decision_log_store(),
                            &crate::ai::driver::runtime_ctx::current_session_id_or_empty(),
                            crate::ai::driver::runtime_ctx::current_turn_id_or_zero(),
                            &next_model,
                            retry.consecutive_degenerate_repetitions,
                            stream_result.reasoning_text.trim().chars().count(),
                        );
                        // Persist the stopped attempt's text + reasoning outside canonical history so
                        // the incident stays auditable without replaying looped content into future
                        // requests (same side table as user-interrupted streams).
                        if !stream_result.assistant_text.is_empty()
                            || !stream_result.reasoning_text.is_empty()
                        {
                            if let Err(error) =
                                crate::ai::history::append_interrupted_stream_diagnostic_sqlite(
                                    &app.session_history_file,
                                    &next_model,
                                    &stream_result.assistant_text,
                                    &stream_result.reasoning_text,
                                )
                            {
                                crate::ai::stream::side_note_input::print_output_stderr_line(
                                    &format!(
                                        "[Warning] Failed to save degenerate-repetition diagnostics: {error}"
                                    ),
                                );
                            }
                        }
                        if has_visible_text {
                            // The model produced real content and only its tail looped (the stream
                            // layer already stripped the repeated junk); accept the partial answer
                            // instead of discarding it.
                            crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                                "  ▲ {} degenerate-repetition stops; keeping the visible content produced so far",
                                retry.consecutive_degenerate_repetitions
                            ));
                            output.assistant_text = partial_text.to_string();
                        } else {
                            // No visible content at all: the loop consumed the whole generation in
                            // reasoning. Give an honest, actionable message plus the reasoning tail
                            // the detector saw, instead of the generic placeholder that misattributes
                            // the cause to output length.
                            crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                                "  ✗ {} degenerate-repetition stops; ending the turn with an explanation",
                                retry.consecutive_degenerate_repetitions
                            ));
                            let mut degraded = String::from(
                                "[Model output was stopped: the response stream repeated itself and the runtime \
                                 terminated the generation to avoid burning tokens and persisting junk. One corrective \
                                 retry did not converge — the repetition is triggered by the current conversation \
                                 context, not by the output budget.\n\
                                 Suggest: retry this request, lower the reasoning effort, or switch models for the next turn.]",
                            );
                            let reasoning = stream_result.reasoning_text.trim();
                            if !reasoning.is_empty() {
                                // Bounded tail excerpt: the tail is exactly what the detector sees,
                                // so show the user what the model was looping on.
                                const EXCERPT_CHARS: usize = 800;
                                let excerpt: String = reasoning
                                    .chars()
                                    .rev()
                                    .take(EXCERPT_CHARS)
                                    .collect::<Vec<_>>()
                                    .into_iter()
                                    .rev()
                                    .collect();
                                degraded
                                    .push_str("\n\n[Reasoning tail from the stopped attempt]\n");
                                degraded.push_str(&excerpt);
                            }
                            output.assistant_text = degraded;
                        }
                        // A degenerate stop also finalizes outside the normal FinalResponse gate
                        // path (same as the truncation partial-text acceptance above): run the
                        // evidence gate so a partial audit payload cannot bypass it.
                        if is_evidence_gated_audit_agent(app.current_agent.as_str()) {
                            let effective_cwd =
                                crate::ai::driver::runtime_ctx::effective_cwd().ok();
                            let _ = audit_evidence_gate_action(
                                app.current_agent.as_str(),
                                &mut messages,
                                &turn_messages,
                                &mut output.assistant_text,
                                effective_cwd.as_deref(),
                                true,
                                iteration,
                                effective_max_iterations,
                            );
                        }
                        break 'turn Ok(None);
                    }
                    // First occurrence: skip the effort/max_tokens ladder entirely — only the
                    // dedicated `tool_followup:degenerate_repetition` note (injected below by
                    // handle_iteration_execution_for_model → append_truncation_retry_note) can help
                    // a content-triggered loop; a downgraded retry would just re-loop.
                } else if stream_result.stream_error {
                    // Truncation caused by stream-read errors (network jitter / abnormal server stream
                    // drop). The model did not output too much, so lowering reasoning_effort or
                    // injecting a shrink prompt is pointless. It does not accumulate into
                    // consecutive_truncations (it is not the model's fault), but a separate counter,
                    // consecutive_stream_errors, provides a cap so persistent server stream drops do
                    // not retry forever.
                    retry.consecutive_truncations = 0;
                    retry.consecutive_stream_errors += 1;
                    let stream_attempt_elapsed = iteration_started_at.elapsed();
                    if !should_retry_stream_error(
                        retry.consecutive_stream_errors,
                        stream_attempt_elapsed,
                        stream_result.had_meaningful_progress,
                    ) {
                        if retry.stream_recovery_rounds >= MAX_STREAM_RECOVERY_ROUNDS {
                            // stderr is not forwarded in serve mode (only tailed for
                            // error detail), so print through the note line: the daemon
                            // forwards child stdout as progress events to the frontend.
                            crate::ai::driver::print::print_tool_note_line(
                                "stream",
                                &format!(
                                    "response-stream read interrupted after {:.1}s (consecutive #{}); giving up automatic retry",
                                    stream_attempt_elapsed.as_secs_f32(),
                                    retry.consecutive_stream_errors,
                                ),
                            );
                            output.assistant_text =
                                "[Response stream stalled too long or was interrupted repeatedly. Please retry later or switch models]"
                                    .to_string();
                            break 'turn Ok(None);
                        }
                        // The fast ladder is exhausted (too many consecutive drops, or one
                        // attempt already spent too long without producing any progress). Load spikes outlast
                        // back-to-back resends, so wait and restart the ladder instead of
                        // ending the turn; the recovery budget bounds one stuck stretch.
                        retry.stream_recovery_rounds += 1;
                        let backoff = stream_recovery_backoff(retry.stream_recovery_rounds);
                        crate::ai::driver::print::print_tool_note_line(
                            "stream",
                            &format!(
                                "response-stream read interrupted after {:.1}s (consecutive #{}); recovery round {}/{} after {}s backoff…",
                                stream_attempt_elapsed.as_secs_f32(),
                                retry.consecutive_stream_errors,
                                retry.stream_recovery_rounds,
                                MAX_STREAM_RECOVERY_ROUNDS,
                                backoff.as_secs(),
                            ),
                        );
                        if crate::ai::request::sleep_with_cancel(app, backoff).await {
                            // User interrupted (Ctrl+C) or shut down during the backoff:
                            // end through the mid-stream cancel path, which flushes this
                            // turn's rounds and marks last_turn_interrupted.
                            let outcome = finish_interrupted_turn(
                                app,
                                one_shot_mode,
                                &turn_messages,
                                &mut persisted_turn_messages,
                                should_quit,
                            );
                            break 'turn Ok(Some(outcome));
                        }
                        retry.consecutive_stream_errors = 0;
                    } else {
                        crate::ai::driver::print::print_tool_note_line(
                            "stream",
                            &format!(
                                "response-stream read interrupted promptly (consecutive #{}); auto-retrying, stopping after {MAX_STREAM_ERROR_RETRIES} retries…",
                                retry.consecutive_stream_errors
                            ),
                        );
                    }
                } else {
                    // Real truncation: the model hit the output cap or produced half-cut tool JSON.
                    retry.consecutive_stream_errors = 0;
                    retry.consecutive_truncations += 1;
                    let malformed_tool_call_only =
                        stream_result.is_malformed_tool_call_truncation();

                    if malformed_tool_call_only {
                        // The response completed; only its tool-call JSON was invalid. Do not touch
                        // max_tokens or reasoning effort: the problem is argument syntax, not output
                        // budget, and thinking must stay enabled. Restore a max_tokens downgrade left
                        // by an earlier zero-output truncation, then let the dedicated
                        // malformed-tool-call note drive the retry.
                        if retry.max_tokens_downgraded {
                            app.cli.max_tokens_override = retry.saved_max_tokens_override;
                            retry.max_tokens_downgraded = false;
                        }
                        crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                            "  ⚠ Malformed tool-call arguments (truncation #{}); retrying with a JSON-correction note (thinking left enabled)",
                            retry.consecutive_truncations
                        ));
                        crate::ai::driver::decision_log::log_truncation_downgrade(
                            crate::ai::driver::decision_log::get_decision_log_store(),
                            &crate::ai::driver::runtime_ctx::current_session_id_or_empty(),
                            crate::ai::driver::runtime_ctx::current_turn_id_or_zero(),
                            &next_model,
                            retry.consecutive_truncations,
                            stream_result.usage_reasoning_tokens,
                            stream_result.usage_completion_tokens,
                            false,
                            "malformed tool-call arguments; keeping effort/thinking, prompting valid JSON",
                        );
                    } else {
                        // Zero-output truncation detection requires no body or tools as well as
                        // completion=0 + finish_reason=length, since missing usage also defaults to zero.
                        // Such an empty response can mean the server rejected max_tokens (a relay/compatibility layer
                        // returns an empty response for an oversized max_tokens instead of an error).
                        // Lowering reasoning_effort or disabling thinking is useless here — the problem is
                        // not that the model outputs too much but that max_tokens itself is rejected by
                        // the server. Strategy: halve max_tokens and retry until the server accepts it.
                        let is_zero_completion = stream_result.usage_completion_tokens == 0
                            && stream_result.assistant_text.trim().is_empty()
                            && stream_result.reasoning_text.trim().is_empty()
                            && stream_result.tool_calls.is_empty()
                            && stream_result
                                .finish_reason_value
                                .as_deref()
                                .is_some_and(|r| r == "length");
                        if is_zero_completion {
                            let current_max = app
                                .cli
                                .max_tokens_override
                                .or_else(|| {
                                    crate::ai::models::max_output_tokens(&app.current_model)
                                })
                                .unwrap_or(32768);
                            let halved = (current_max / 2).max(4096);
                            crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                                "  ⚠ Zero-output truncation (completion=0); auto-downgrading max_tokens {} → {} and retrying",
                                current_max, halved
                            ));
                            app.cli.max_tokens_override = Some(halved);
                            retry.max_tokens_downgraded = true;
                        } else if retry.max_tokens_downgraded {
                            // Normal truncation (there was output but it was cut off): the server accepted the
                            // current max_tokens, so restore the original value to give later iterations a
                            // larger output budget.
                            app.cli.max_tokens_override = retry.saved_max_tokens_override;
                            retry.max_tokens_downgraded = false;
                        }

                        // Whether lowering reasoning_effort actually shortens the thought chain for this model.
                        // Model-level wire declarations take precedence over provider defaults: for example
                        // DashScope DeepSeek uses the enable_thinking switch, yet reasoning intensity is still
                        // governed by the top-level reasoning_effort. Only boolean-switch dialects without a
                        // declared effective effort wire need thinking disabled outright.
                        let effort_helps =
                            crate::ai::models::reasoning_effort_reduces_thinking(&next_model);

                        if effort_helps {
                            // Split truncation by type: distinguish "reasoning ate the budget" from "visible text
                            // too long". Judged by the server-reported reasoning_tokens share — when the reasoning
                            // share is high, downgrading is effective (it directly shortens the thought chain and
                            // hands budget to visible text); when the text is too long, downgrading cannot save the
                            // budget (the model is not reasoning) and only wastes quality, so the injected shrink
                            // prompt suffices. When reasoning_tokens is not reported (0) or completion is 0, treat
                            // it conservatively as "unknown" and fall through the downgrade ladder as a safety net,
                            // so the new logic does not regress providers that do not report usage details.
                            let reasoning_reported = stream_result.usage_reasoning_tokens > 0
                                && stream_result.usage_completion_tokens > 0;
                            let reasoning_dominant = reasoning_reported
                                && stream_result.usage_reasoning_tokens as f64
                                    / stream_result.usage_completion_tokens as f64
                                    >= REASONING_BUDGET_DOMINANCE_RATIO;
                            let text_too_long = reasoning_reported && !reasoning_dominant;

                            if !text_too_long {
                                // Progressive reasoning-effort downgrade, handing output budget from reasoning over to
                                // actual content. resolve_reasoning_effort reads this field live every iteration, so a
                                // change takes effect on the very next request.
                                //
                                // 1 truncation → High (slightly reduce reasoning overhead)
                                // 2 truncations → Medium (shorten the thought chain further)
                                // 3+ truncations → Low (the floor that keeps minimal reasoning ability)
                                //
                                // Compared with the old version, which zeroed it after 2 truncations (None/disabled)
                                // and castrated reasoning heavily, keeping reasoning ability is gentler: measured
                                // savings are ~15-20% of budget per effort tier, and the model keeps its ability to
                                // think. Thinking stays enabled at every retry tier; only effort is lowered.
                                // This ladder deliberately never sends `reasoning_effort: "none"`: an explicit none
                                // castrates reasoning entirely, while omitting the field makes the server fall back to
                                // its own default tier (gpt-5.x defaults to medium), raising the budget — neither is
                                // suitable as a truncation-convergence mechanism.
                                app.cli.reasoning_effort_override =
                                    Some(match retry.consecutive_truncations {
                                        1 => Some(crate::ai::provider::ReasoningEffort::High),
                                        2 => Some(crate::ai::provider::ReasoningEffort::Medium),
                                        _ => Some(crate::ai::provider::ReasoningEffort::Low),
                                    });
                                let note = if reasoning_dominant {
                                    "reasoning ate the output budget; downgrading effort to free budget for visible text"
                                } else {
                                    "reasoning usage unreported; conservative effort downgrade"
                                };
                                crate::ai::driver::decision_log::log_truncation_downgrade(
                                    crate::ai::driver::decision_log::get_decision_log_store(),
                                    &crate::ai::driver::runtime_ctx::current_session_id_or_empty(),
                                    crate::ai::driver::runtime_ctx::current_turn_id_or_zero(),
                                    &next_model,
                                    retry.consecutive_truncations,
                                    stream_result.usage_reasoning_tokens,
                                    stream_result.usage_completion_tokens,
                                    true,
                                    note,
                                );
                            } else {
                                // Visible-text-too-long truncation: do not lower effort (the model is not reasoning, so
                                // lowering it cannot save budget); rely only on the already-injected output_truncated
                                // shrink prompt to make the model produce less. Record the decision for later audit.
                                crate::ai::driver::decision_log::log_truncation_downgrade(
                                    crate::ai::driver::decision_log::get_decision_log_store(),
                                    &crate::ai::driver::runtime_ctx::current_session_id_or_empty(),
                                    crate::ai::driver::runtime_ctx::current_turn_id_or_zero(),
                                    &next_model,
                                    retry.consecutive_truncations,
                                    stream_result.usage_reasoning_tokens,
                                    stream_result.usage_completion_tokens,
                                    false,
                                    "visible text dominated the output budget; keeping effort, prompting shrink only",
                                );
                            }
                            // Thinking stays enabled at every retry tier: the ladder only lowers effort.
                            // A generation that still truncates at the cap is handled by the bounded retry
                            // limit below, never by forcing thinking off.
                        } else {
                            // Lowering effort does not work for this dialect (thinking is a boolean switch there, so
                            // there is no graded ladder to walk). Keep the user's thinking setting: truncation never
                            // flips thinking off. It keeps the bounded retry path with the injected shrink prompt for
                            // the next attempt, and once MAX_MODEL_TRUNCATION_RETRIES is reached the partial text
                            // (or the explicit "truncated repeatedly" placeholder) below.
                            // Record the condition so a retry that ends in truncated output stays auditable.
                            crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                                "  ⚠ Truncated output #{}: this model has no effort gradient to trade for budget; keeping thinking as configured",
                                retry.consecutive_truncations
                            ));
                            crate::ai::driver::decision_log::log_truncation_downgrade(
                                crate::ai::driver::decision_log::get_decision_log_store(),
                                &crate::ai::driver::runtime_ctx::current_session_id_or_empty(),
                                crate::ai::driver::runtime_ctx::current_turn_id_or_zero(),
                                &next_model,
                                retry.consecutive_truncations,
                                stream_result.usage_reasoning_tokens,
                                stream_result.usage_completion_tokens,
                                false,
                                "no effort gradient for this dialect; thinking left as configured",
                            );
                        }
                    }
                }

                let partial_text = stream_result.assistant_text.trim();
                let has_visible_text = !partial_text.is_empty();

                // The model produced visible text but keeps hitting the length cap (typically a
                // reasoning model whose reasoning fills the budget). Further retries usually do not
                // help — the model will keep producing content of the same length. After one downgraded
                // retry, accept the partial text as the final answer. stream_error scenarios do not
                // count toward consecutive_truncations, so they never reach this branch.
                if has_visible_text
                    && retry.consecutive_truncations >= MAX_MODEL_TRUNCATION_RETRIES
                    && !stream_result.stream_error
                {
                    crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                        "  ▲ {} consecutive truncated outputs; keeping the partial text produced so far",
                        retry.consecutive_truncations
                    ));
                    output.assistant_text = partial_text.to_string();
                    // A truncation finalizes outside the normal FinalResponse gate path. Audit
                    // reports must still be parsed or withheld here so a partial protocol payload
                    // cannot bypass the evidence gate and reach the user as a verified finding.
                    if is_evidence_gated_audit_agent(app.current_agent.as_str()) {
                        let effective_cwd = crate::ai::driver::runtime_ctx::effective_cwd().ok();
                        let _ = audit_evidence_gate_action(
                            app.current_agent.as_str(),
                            &mut messages,
                            &turn_messages,
                            &mut output.assistant_text,
                            effective_cwd.as_deref(),
                            true,
                            iteration,
                            effective_max_iterations,
                        );
                    }
                    break 'turn Ok(None);
                }

                // stream_error already reset consecutive_truncations to 0 above, so this branch is
                // unreachable for it.
                if retry.consecutive_truncations >= MAX_MODEL_TRUNCATION_RETRIES
                    && !stream_result.stream_error
                {
                    crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                        "  ✗ {} consecutive truncated responses; giving up retry",
                        retry.consecutive_truncations
                    ));
                    // Keep whatever partial text the model already produced (if any) — it is more valuable
                    // than discarding it outright.
                    output.assistant_text = if has_visible_text {
                        partial_text.to_string()
                    } else {
                        "[Model output truncated repeatedly; please shrink per-operation scope (e.g., write files in chunks) or switch models]"
                            .to_string()
                    };
                    break 'turn Ok(None);
                }
            } else {
                retry.note_normal_iteration();
                // Not a truncation: restore the max_tokens downgraded due to zero output.
                if retry.max_tokens_downgraded {
                    app.cli.max_tokens_override = retry.saved_max_tokens_override;
                    retry.max_tokens_downgraded = false;
                }
            }
            if crate::ai::background::live_background_active() {
                app.cli.background = true;
            }
            let inject_delegation_advisory = match &execution {
                IterationExecution::ToolCall(tool_call_execution) => supervisor
                    .progress
                    .observe_delegation_calls(&tool_call_execution.stream_result.tool_calls),
                _ => false,
            };
            let step = match handle_iteration_execution_for_model(
                app,
                response_model.as_deref().unwrap_or(&next_model),
                &question,
                &mc,
                mcp_client,
                execution,
                &mut messages,
                &mut turn_messages,
                one_shot_mode,
                &mut persisted_turn_messages,
                &mut output.assistant_text,
                &mut output.assistant_recorded,
                &mut force_final_response,
                &mut output.terminal_dedupe_candidate,
                &mut output.validation_status,
                gate,
                skill_turn.matched_skill_names().is_empty(),
                iteration,
                effective_max_iterations,
                retry.consecutive_truncations,
                &mut output.had_tool_error,
            ) {
                Ok(s) => s,
                Err(err) => break 'turn Err(err),
            };
            if inject_delegation_advisory {
                inject_delegation_required_advisory(&mut messages);
            }
            if matches!(step, TurnLoopStep::Continue) {
                drop(output.validation_status.take());
            }
            // Record the tool names this round's assistant actually invoked
            // before branching on the loop step. Cooperative yields exit
            // through `Return`, and those calls still count as use for
            // explicit-tool aging.
            record_turn_tool_uses(&turn_messages, &mut tools_used_this_turn);
            match step {
                TurnLoopStep::ScopedPreflightContinue(targets) => {
                    if supervisor.grant_scoped_preflight_grace(&targets) {
                        scoped_preflight_targets.record_pause(targets);
                        // This round performed no mutation and must not count toward progress/loop statistics.
                        continue 'turn;
                    }
                    // Once the separate preflight budget is exhausted, keep a safe rejection and converge,
                    // so switching directories repeatedly cannot indefinitely expand the iteration budget.
                    record_force_final_reason(
                        &mut messages,
                        &mut turn_messages,
                        "scoped_preflight_budget_exhausted",
                        iteration,
                        None,
                    );
                    force_final_response = true;
                    continue 'turn;
                }
                TurnLoopStep::Continue => {
                    let mut new_tools = crate::ai::tools::enable_tools::drain_pending_enable();
                    let pending_mcp = crate::ai::tools::enable_tools::drain_pending_mcp_names();
                    if !pending_mcp.is_empty() {
                        let mcp_all = mc.get_all_tools();
                        for tool in mcp_all {
                            if pending_mcp.iter().any(|n| n == &tool.function.name) {
                                new_tools.push(tool);
                            }
                        }
                    }
                    if !new_tools.is_empty() {
                        if let Some(ctx) = app.agent_context.as_mut() {
                            for tool in new_tools {
                                if !ctx
                                    .tools
                                    .iter()
                                    .any(|t| t.function.name == tool.function.name)
                                {
                                    ctx.tools.push(tool);
                                }
                            }
                        }
                    }
                }
                TurnLoopStep::Break => {
                    if was_final_response {
                        output.response_model.clone_from(&response_model);
                    }
                    break 'turn Ok(None);
                }
                TurnLoopStep::Return(outcome) => {
                    // Do not drain here: this exit bypasses normal finalization, so
                    // ordinary notes injected here would be removed from the queue
                    // without being persisted. Live `/bg` is handled directly by
                    // SideNoteInputGuard before this branch is reached.
                    break 'turn Ok(Some(outcome));
                }
            }
        }
        // ↓↓↓ Post-processing for the Continue branch (the mc lock has been released; awaiting is
        // safe) ↓↓↓
        let progress_messages = if had_tool_call_execution {
            current_tool_round_messages(&messages)
        } else {
            Vec::new()
        };

        // Context budgeting is owned by the request boundary
        // (`iteration::request_model_response`): it measures the request after
        // runtime notes, side notes and tool visibility are final, and compacts
        // only under token pressure. A pass here would measure an incomplete
        // request and run the same compaction twice per tool round.

        // === Tool-loop detection ===
        // If the execute layer has already decided to move to a final response, keep only the
        // iteration-limit scheduling and do not stack loop/progress/checkpoint prompts on top.
        // Conversely, a health hard-stop must not pose as an iteration limit either.
        let force_final_before_health = force_final_response;
        let tool_loop_signal = if force_final_before_health {
            ToolLoopSignal::None
        } else {
            supervisor.record_tool_signatures_for_progress(
                &messages,
                if progress_messages.is_empty() {
                    &messages
                } else {
                    &progress_messages
                },
                had_tool_call_execution,
                PROGRESS_FREE_EXPLORE_ROUNDS,
            )
        };
        // Every detector feeds one advisory budget and one decision record.
        // Hard stops bypass the budget; advisory notes are suppressed once the
        // per-turn allowance is exhausted so separate detectors cannot keep
        // stacking prompts on the same projection.
        let tool_loop_signal = match tool_loop_signal.intervention() {
            Some((name, kind)) => {
                if supervisor.signal_budget.admit(
                    &app.session_id,
                    turn_index,
                    supervisor.iteration,
                    name,
                    kind,
                ) {
                    tool_loop_signal
                } else {
                    ToolLoopSignal::None
                }
            }
            None => ToolLoopSignal::None,
        };
        let health_signal_injected = tool_loop_signal != ToolLoopSignal::None;
        match tool_loop_signal {
            ToolLoopSignal::None => {}
            ToolLoopSignal::Coarse => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "possible low-yield repetition detected (same target, paging only): injecting converge hint",
                );
                inject_coarse_loop_note(&mut messages);
            }
            ToolLoopSignal::TargetRepeat => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "possible low-yield repetition detected (same target across mixed tool rounds): injecting converge hint",
                );
                inject_target_repeat_loop_note(&mut messages);
            }
            ToolLoopSignal::TargetRescan(target, reads) => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    &format!(
                        "same file re-read from the beginning {reads} times (pagination loop): injecting converge hint (target: {target})"
                    ),
                );
                inject_target_rescan_note(&mut messages, &target, reads);
            }
            ToolLoopSignal::TargetRescanHard(target, reads) => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    &format!(
                        "same file re-read from the beginning past the hard threshold (pagination loop): switching to no-tool handoff (target: {target}, reads: {reads})"
                    ),
                );
                inject_target_rescan_hard_stop_note(&mut messages, &target, reads);
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "target-rescan-hard-stop",
                );
                record_force_final_reason(
                    &mut messages,
                    &mut turn_messages,
                    "target_rescan",
                    iteration,
                    Some(&target),
                );
                force_final_response = true;
            }
            ToolLoopSignal::CoarseHard => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "low-yield execute_command repetition hard-stop: switching to no-tool handoff",
                );
                inject_coarse_hard_loop_stop_note(&mut messages);
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "low-yield-hard-stop",
                );
                record_force_final_reason(
                    &mut messages,
                    &mut turn_messages,
                    "low_yield_repetition",
                    iteration,
                    None,
                );
                force_final_response = true;
            }
            ToolLoopSignal::RedundantRead(target, reads) => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    &format!(
                        "window of {target} re-read with unchanged content {reads} times: injecting converge hint"
                    ),
                );
                inject_redundant_read_note(&mut messages, &target, reads);
            }
            ToolLoopSignal::RedundantReadHard(target, reads) => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    &format!(
                        "window of {target} re-read with unchanged content past the hard threshold: switching to no-tool handoff (reads: {reads})"
                    ),
                );
                inject_redundant_read_hard_stop_note(&mut messages, &target, reads);
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "redundant-read-hard-stop",
                );
                record_force_final_reason(
                    &mut messages,
                    &mut turn_messages,
                    "redundant_read",
                    iteration,
                    Some(&target),
                );
                force_final_response = true;
            }
            ToolLoopSignal::Soft => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "tool-loop detected: injecting self-reflect prompt",
                );
                inject_loop_breaker_note(&mut messages);
                // Inject a task anchor once only for high-risk anomalies, to reduce the chance of
                // goal drift.
                supervisor.maybe_inject_task_anchor(&mut messages, &question, "tool-loop");
            }
            ToolLoopSignal::Hard => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "tool-loop hard-stop: switching to no-tool handoff",
                );
                inject_hard_loop_stop_note(&mut messages);
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "tool-loop-hard-stop",
                );
                record_force_final_reason(
                    &mut messages,
                    &mut turn_messages,
                    "tool_loop",
                    iteration,
                    None,
                );
                force_final_response = true;
            }
            ToolLoopSignal::LowProgressSoft => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "progress-budget: ambiguous recent progress, injecting one review prompt",
                );
                inject_low_progress_soft_note(&mut messages);
            }
            ToolLoopSignal::LowProgressLedger => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "progress-budget: no new measurable evidence after response window, requesting decision ledger",
                );
                inject_progress_ledger_note(&mut messages);
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "low-progress-ledger",
                );
            }
            ToolLoopSignal::ReadOnlyBreadth => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "read-only analysis breadth is high: requesting evidence summary before expanding further",
                );
                let delegation_required = crate::ai::skills::delegation_required(
                    skill_turn.matched_skill_names(),
                    skill_manifests,
                );
                inject_read_only_breadth_note(&mut messages, delegation_required);
            }
            ToolLoopSignal::DelegationRequired => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "required delegation is overdue: delegate discovery before continuing exploration",
                );
                inject_delegation_exploration_advisory(&mut messages);
            }
            ToolLoopSignal::LowProgressHard => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "progress-budget hard-stop: switching to no-tool handoff",
                );
                inject_low_progress_hard_stop_note(&mut messages);
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "low-progress-hard-stop",
                );
                record_force_final_reason(
                    &mut messages,
                    &mut turn_messages,
                    "progress_no_progress",
                    iteration,
                    None,
                );
                force_final_response = true;
            }
            ToolLoopSignal::ReadOnlyBreadthHard => {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    "read-only breadth hard-stop: evidence stalled after wide investigation, switching to no-tool handoff",
                );
                inject_read_only_breadth_hard_stop_note(&mut messages);
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "read-only-breadth-hard-stop",
                );
                record_force_final_reason(
                    &mut messages,
                    &mut turn_messages,
                    "read_only_breadth",
                    iteration,
                    None,
                );
                force_final_response = true;
            }
        }

        // === Tiered, phase-aware tool-round checkpoints ===
        // The phase is judged from the pre-compression current tool round while the accumulated
        // round count stays unchanged; a checkpoint only schedules the next step and never reports
        // the just-completed mutation as a failure. When a more specific health signal already
        // fired this round, the checkpoint is skipped so multiple convergence prompts do not stack.
        let effective_max_iterations = supervisor.effective_max_iterations(max_iterations);
        if had_tool_call_execution && !health_signal_injected && !force_final_before_health {
            let checkpoint_phase = tool_round_checkpoint_phase(&progress_messages, &turn_messages);
            if let Some(checkpoint) = supervisor.maybe_inject_tool_round_checkpoint(
                &mut messages,
                effective_max_iterations,
                checkpoint_phase,
            ) {
                crate::ai::driver::print::print_tool_note_line(
                    "agent-health",
                    &format!(
                        "tool-round checkpoint reached: round={} threshold={} level={} recent_progress={} action={}",
                        supervisor.iteration,
                        checkpoint.threshold,
                        checkpoint.level.label(),
                        checkpoint.phase.recent_progress(),
                        checkpoint.phase.action(),
                    ),
                );
                // Persist a one-line marker so post-hoc debugging can recover which
                // checkpoint the model saw; the full guidance stays transient.
                turn_messages.push(tool_round_checkpoint_record(
                    supervisor.iteration,
                    checkpoint,
                ));
                supervisor.maybe_inject_task_anchor(
                    &mut messages,
                    &question,
                    "tool-round-checkpoint",
                );
            }
        }

        // === Iteration-limit self-reflection ===
        // `completion_gate.rs` forces the final response when iteration >= max_iterations. At
        // that point, on top of the existing "Tool limit reached" system prompt, one more
        // specific reflection prompt is injected (only once, to avoid spamming).
        supervisor.maybe_inject_iteration_limit_note(
            &mut messages,
            effective_max_iterations,
            force_final_before_health && !pre_timeout_wrap_up_requested,
        );
        if force_final_before_health && !pre_timeout_wrap_up_requested {
            supervisor.maybe_inject_task_anchor(&mut messages, &question, "iteration-limit");
        }
    };

    // Restore the reasoning-effort override from before this turn: truncation retries may
    // have lowered it to Low temporarily; restore it uniformly here (covering every break
    // 'turn exit) so the downgrade does not leak into later turns and pollute the user's
    // session-level setting.
    retry.restore_overrides(app);
    // Final-gate status is transient and must not overlap terminal output from finalization.
    drop(output.validation_status.take());

    // Age out explicit-enabled tools that were not used this turn. After N consecutive
    // turns of idle use they are demoted, preventing "enabled once, welded forever".
    crate::ai::tools::enable_tools::age_unused_explicit_tools(tools_used_this_turn.iter());

    let loop_result = loop_result.map_err(|e: Box<dyn std::error::Error>| e.to_string());
    // Keep any still-uninjected pause targets for the next turn (injection is verified
    // against the system prompt on both sides: the next turn's first iteration re-checks
    // `scoped_project_instructions_missing` and skips documents already present, so the
    // carried list is self-correcting).
    app.scoped_preflight_required = scoped_preflight_targets.required().to_vec();
    persist_prompt_residency(app, one_shot_mode, &skill_turn);

    // A one-shot continuation is set up only when an active skill explicitly requested user
    // input through a tool AND this round ended normally. This avoids guessing from
    // natural-language question marks / keywords, and external skills need no manifest
    // changes.
    let requested_user_input = crate::ai::tools::skill_tools::take_pending_user_input_request();
    if requested_user_input && loop_result.is_ok() && !app.last_turn_interrupted {
        if !skill_turn.matched_skill_names().is_empty() {
            app.pending_skill_continuation = Some(crate::ai::types::PendingSkillContinuation {
                skill_names: skill_turn.matched_skill_names().to_vec(),
            });
        }
    }

    let final_skill_name = skill_turn.primary_skill_name().map(str::to_owned);
    skill_turn.restore_agent_context(app);

    match loop_result {
        Ok(Some(outcome)) => {
            app.last_turn_had_tool_calls = false;
            Ok(TurnBodyStage::Finished(outcome))
        }
        Ok(_) => {
            // Cross-turn image-digest persistence (only on the normal turn-completion path; the
            // interrupt / quit / error branches skip it, the digest is dropped, and the original
            // image is re-sent once next round). Digests parsed inside the tool loop were already
            // recorded in turn_digest; on a single-round response (no tool loop) the digest block
            // does not run, so instead parse the digest from the final reply text.
            let mut digest_to_persist = turn_digest.take();
            if digest_to_persist.is_none() {
                if let Some(digest) = crate::ai::request::parse_digest(&output.assistant_text) {
                    if let Some(fp) =
                        crate::ai::request::last_image_user_message_fingerprint(&turn_messages)
                    {
                        digest_to_persist = Some((fp, digest, app.attached_image_files.clone()));
                    }
                }
            }
            if let Some((fp, digest, paths)) = digest_to_persist {
                let _ = crate::ai::history::upsert_image_digest_sqlite(
                    &app.session_history_file,
                    &fp,
                    &digest,
                    &paths,
                );
            }

            // Cross-turn digest backfill: an image message whose digest never reached the
            // database (the carrying turn was interrupted, both digest paths failed, or the
            // metadata write failed) would otherwise be re-sent in full on every later
            // turn. Retry through the same fallback path and persist each digest as soon as
            // it is obtained, so the next turn's load replaces the image with its digest;
            // entries that still fail stay on the list for the next turn.
            let backfilled_digests = backfill_pending_image_digests(
                &app.session_history_file,
                &pending_image_digests,
                &next_model,
                MAX_IMAGE_DIGEST_BACKFILLS_PER_TURN,
                DigestSource::Vl {
                    app,
                    model: next_model.as_str(),
                },
            )
            .await;
            if backfilled_digests > 0 && crate::ai::driver::runtime_ctx::terminal_output_enabled() {
                crate::ai::stream::side_note_input::print_output_stderr_line(&format!(
                    "[image] backfilled {backfilled_digests} image digest(s) into history metadata"
                ));
            }
            // Audit plans are intermediate output. Dispatch and verification precede
            // finalize_turn, which alone may commit the body and close a serve response.
            let audit_dispatch = pending_audit_dispatch_before_finalization(
                pending_audit.as_ref(),
                &output.assistant_text,
                &turn_messages,
                app.last_turn_interrupted,
            )?;
            if let Some(AuditDispatch {
                fast,
                instruction,
                scopes,
            }) = audit_dispatch
            {
                let pending = pending_audit
                    .as_ref()
                    .expect("dispatch requires a pending audit");
                persist_audit_intermediate_output(
                    app,
                    &output,
                    output.response_model.as_deref().unwrap_or(&next_model),
                    &mut turn_messages,
                    one_shot_mode,
                    &mut persisted_turn_messages,
                );
                pending.mark_dispatch();
                let report = if pending.is_deep() {
                    run_audit_scope_round(
                        app,
                        &instruction,
                        fast,
                        scopes.as_deref(),
                        pending.round == 1,
                    )
                } else {
                    run_audit_subagent(app, &instruction, fast)
                };
                if let Some(report) = report {
                    let fix_question = if pending.is_deep() {
                        crate::ai::driver::commands::audit::build_audit_round_followup(
                            &instruction,
                            &report,
                            pending.round,
                        )
                    } else {
                        crate::ai::driver::commands::audit::build_audit_fix_followup(
                            &instruction,
                            &report,
                        )
                    };
                    gate.begin_audit_followup(&turn_messages);
                    return Ok(TurnBodyStage::AuditFollowup {
                        question: fix_question,
                        pending_audit: pending.next_round(),
                        delegation_advisory: supervisor.progress.delegation_advisory,
                        llm_summary_budget,
                    });
                }
                output.assistant_text = "[audit] Unable to start the requested audit subagent. No verified audit outcome was produced; coverage remains unresolved.".into();
                output.assistant_recorded = false;
                output.terminal_dedupe_candidate = None;
            }
            let outcome = finalize_turn(
                app,
                &next_model,
                output.response_model.as_deref().unwrap_or(&next_model),
                &question,
                &output.assistant_text,
                output.assistant_recorded,
                output.request_error_detail.as_deref(),
                output.terminal_dedupe_candidate.as_deref(),
                gate.has_pending_critical_premises(),
                final_skill_name.as_deref(),
                &mut turn_messages,
                one_shot_mode,
                &mut persisted_turn_messages,
                should_quit,
                output.had_tool_error,
            )
            .await?;
            Ok(TurnBodyStage::Finished(outcome))
        }
        Err(err_str) => Err(err_str.into()),
    }
}
