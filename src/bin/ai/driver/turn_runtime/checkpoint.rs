// Tool-round checkpoint phases and shell-command progress classification.

use super::*;
use crate::ai::tools::service::audit::{split_unquoted_command_segments, tokenize_shell_words};

pub(super) fn initial_tool_round_checkpoint(max_iterations: usize) -> usize {
    (max_iterations / 2).max(1).min(TOOL_ROUND_CHECKPOINT)
}

pub(super) fn tool_round_checkpoint_threshold(
    max_iterations: usize,
    level: usize,
) -> Option<usize> {
    let multiplier = *TOOL_ROUND_CHECKPOINT_MULTIPLIERS.get(level)?;
    let threshold = initial_tool_round_checkpoint(max_iterations).checked_mul(multiplier)?;
    if level > 0 && threshold >= max_iterations {
        return None;
    }
    Some(threshold)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolRoundCheckpointPhase {
    Explore,
    ImplementedNeedsVerification,
    VerifiedNeedsFinalization,
    RecoveringFromError,
}

impl ToolRoundCheckpointPhase {
    pub(super) fn recent_progress(self) -> &'static str {
        match self {
            Self::Explore => "read-only",
            Self::ImplementedNeedsVerification => "mutation",
            Self::VerifiedNeedsFinalization => "verification-success",
            Self::RecoveringFromError => "verification-failure",
        }
    }

    pub(super) fn action(self) -> &'static str {
        match self {
            Self::Explore => "choose-one-next-step",
            Self::ImplementedNeedsVerification => "verify-and-continue",
            Self::VerifiedNeedsFinalization => "checkpoint-and-continue",
            Self::RecoveringFromError => "fix-current-failure",
        }
    }

    pub(super) fn guidance(self) -> &'static str {
        match self {
            Self::Explore => {
                "Still in the read-only evidence-gathering phase: summarize confirmed facts. If they already settle the request, write the final answer now, because the evidence suffices rather than because of this checkpoint. Otherwise name the single remaining gap and pick only the one next step with the highest information gain; prefer a precise search or one sufficiently large read, and stop expanding the unrelated evidence surface. Then execute that step and continue the loop; do not stop after merely naming it."
            }
            Self::ImplementedNeedsVerification => {
                "State has recently been modified successfully: do not resume exploration or continue unrelated changes. If the change affects compilation or runtime behavior and no check covers it yet, run the narrowest check/test that covers it; otherwise (for example docs-only or comment-only edits) review the diff/status instead of running a build or test. Then continue with the next planned step. Wrap up only when the task itself is complete or you are genuinely blocked."
            }
            Self::VerifiedNeedsFinalization => {
                "Successful verification observed: record the verified work into plan notes so it survives across turns, then continue with the next planned step. Only wrap up when the task itself is complete or you are genuinely blocked; a checkpoint alone is never a reason to stop calling tools."
            }
            Self::RecoveringFromError => {
                "A recent change or verification failed: diagnose only the current failure and make one targeted fix/retry without expanding into unrelated issues; if still blocked, clearly report the blocker and wrap up."
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ToolRoundCheckpointLevel {
    Review,
    Restrict,
    Finalize,
}

impl ToolRoundCheckpointLevel {
    pub(super) fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Review,
            1 => Self::Restrict,
            _ => Self::Finalize,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Review => "review",
            Self::Restrict => "restrict",
            Self::Finalize => "finalize",
        }
    }

    pub(super) fn guidance(self) -> &'static str {
        match self {
            Self::Review => {
                "This is a one-time phase checkpoint that is not an error or a tool failure; it is a pacing reminder only. Do not end the turn or write a final answer because of this checkpoint: choose the next step, execute it, and keep working until the task is complete or you are genuinely blocked."
            }
            Self::Restrict => {
                "This is the second-level checkpoint: first list the remaining necessary work, then focus on the critical path and defer nice-to-haves; do not expand the task scope. You may keep calling tools: this checkpoint paces the turn but never ends it."
            }
            Self::Finalize => {
                "This is the third-level checkpoint: this turn has run long, so consolidate verified progress into plan notes or context checkpoints first so nothing is lost across turns. Then continue the critical path, or hand a clean continuation to the next turn if the remaining work fits better there. This checkpoint never forbids tool calls and never requires ending the turn: long tasks are expected to continue past it."
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ToolRoundCheckpoint {
    pub(super) level: ToolRoundCheckpointLevel,
    pub(super) phase: ToolRoundCheckpointPhase,
    pub(super) threshold: usize,
}

pub(super) fn checkpoint_tool_call_effects(tool_call: &crate::ai::types::ToolCall) -> (bool, bool) {
    if tool_call.function.name != "execute_command" {
        return (tool_call_is_successful_mutation_candidate(tool_call), false);
    }
    let effects = serde_json::from_str::<serde_json::Value>(&tool_call.function.arguments)
        .ok()
        .map(|args| super::super::iteration::execute_command_segment_effects_for_args(&args))
        .unwrap_or_default();
    (
        effects.iter().any(|effect| effect.project_mutation),
        effects
            .iter()
            .any(|effect| effect.scope_review || effect.behavior_check),
    )
}

pub(super) fn tool_round_checkpoint_phase(
    current_round: &[crate::ai::history::Message],
    turn_messages: &[crate::ai::history::Message],
) -> ToolRoundCheckpointPhase {
    let evidence = completion_evidence_state(turn_messages);
    let results: FxHashMap<&str, bool> = current_round
        .iter()
        .filter(|message| message.role == "tool")
        .filter_map(|message| {
            Some((
                message.tool_call_id.as_deref()?,
                completion_tool_result_succeeded(&message.content),
            ))
        })
        .collect();
    let mut relevant_failure = false;

    for tool_call in current_round
        .iter()
        .find(|message| message.role == "assistant")
        .and_then(|message| message.tool_calls.as_ref())
        .into_iter()
        .flatten()
    {
        let (mutation, verification) = checkpoint_tool_call_effects(tool_call);
        let Some(succeeded) = results.get(tool_call.id.as_str()).copied() else {
            continue;
        };
        if mutation || verification {
            // checkpoint cares only about the state of the last relevant action; an early failure fixed by a later
            // mutation + verification should not keep forcing Recovering.
            relevant_failure = !succeeded;
        }
    }

    if relevant_failure {
        ToolRoundCheckpointPhase::RecoveringFromError
    } else if evidence.successful_mutation && evidence.successful_post_mutation_verification {
        ToolRoundCheckpointPhase::VerifiedNeedsFinalization
    } else if evidence.successful_mutation {
        ToolRoundCheckpointPhase::ImplementedNeedsVerification
    } else {
        ToolRoundCheckpointPhase::Explore
    }
}

/// Classify a shell segment by program name and selected Git/Cargo options.
/// Unknown commands return false. This is a progress heuristic, not a guarantee
/// that arbitrary arguments, redirections, or subprocesses have no side effects.
/// The program basename is used; Git's `-C` and `-c` values are skipped.
pub(super) fn shell_segment_is_read_only(segment: &str) -> bool {
    let mut tokens = segment.split_whitespace();
    let Some(program) = tokens.next() else {
        return false;
    };
    let program = program.rsplit('/').next().unwrap_or(program);
    if program == "git" {
        let mut skip_next = false;
        for token in tokens {
            if skip_next {
                skip_next = false;
                continue;
            }
            if token == "-C" || token == "-c" {
                skip_next = true;
                continue;
            }
            if token.starts_with('-') {
                continue;
            }
            return GIT_READ_ONLY_SUBCOMMANDS.contains(&token);
        }
        return false;
    }
    // Cargo verification is classified as read-only for progress accounting even
    // though it can write build artifacts; repeated checks are not new source mutations.
    if program == "cargo" {
        return cargo_args_are_verification(tokens);
    }
    // `env` with a command operand launches that program rather than just displaying variables.
    if program == "env" {
        return tokens.all(|arg| matches!(arg, "-0" | "--null"));
    }
    READ_ONLY_COMMAND_PROGRAMS.contains(&program)
}

/// Cargo verification can write build artifacts, but not source fixes (`clippy --fix`, bare `fmt`).
fn cargo_args_are_verification<'a>(tokens: impl Iterator<Item = &'a str>) -> bool {
    let mut subcommand = None;
    let mut skip_next = false;
    let mut fix_flag = false;
    let mut check_flag = false;
    for token in tokens {
        if skip_next {
            skip_next = false;
            continue;
        }
        match token {
            "-C" | "-c" | "--config" | "--manifest-path" | "--target-dir" | "--lockfile-path" => {
                skip_next = true;
            }
            "--fix" => fix_flag = true,
            "--check" => check_flag = true,
            _ if token.starts_with('-') => {}
            _ if subcommand.is_none() => subcommand = Some(token),
            _ => {}
        }
    }
    match subcommand {
        Some("check" | "test" | "build" | "bench" | "doc" | "metadata" | "tree") => true,
        Some("clippy") => !fix_flag,
        Some("fmt") => check_flag,
        _ => false,
    }
}

/// A verification segment needs fresh execution and stable output fingerprints.
pub(crate) fn command_is_cargo_verify(command: &str) -> bool {
    split_unquoted_command_segments(command)
        .iter()
        .any(|segment| {
            let mut tokens = segment.command.split_whitespace();
            tokens.next().and_then(|word| word.rsplit('/').next()) == Some("cargo")
                && cargo_args_are_verification(tokens)
        })
}

/// Identify commands whose substantive segments all use an `echo` program.
///
/// Ignoring changing echo output keeps literal probes from refreshing the
/// no-progress budget. Any non-echo segment uses normal evidence accounting.
/// This only checks program names; it does not inspect echo arguments or expansions.
pub(crate) fn command_is_low_information_probe(command: &str) -> bool {
    let mut saw_echo = false;
    for segment in split_unquoted_command_segments(command) {
        if segment.command.is_empty() || shell_segment_is_nav_or_env(&segment.command) {
            continue;
        }
        let words = tokenize_shell_words(&segment.command);
        if words.first().and_then(|word| word.rsplit('/').next()) != Some("echo") {
            return false;
        }
        saw_echo = true;
    }
    saw_echo
}

/// Ignore `cd` and `export` segments when classifying substantive command work.
/// They alter the command's shell context rather than representing task progress.
pub(super) fn shell_segment_is_nav_or_env(segment: &str) -> bool {
    let mut tokens = segment.split_whitespace();
    let Some(program) = tokens.next() else {
        return false;
    };
    matches!(
        program.rsplit('/').next().unwrap_or(program),
        "cd" | "export"
    )
}

fn literal_query_operand(word: &str) -> bool {
    !word.is_empty()
        && !word.starts_with('-')
        && word.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~' | b':' | b' ')
        })
}

fn jq_query_args(args: &[String]) -> bool {
    let mut words = args.iter().map(String::as_str);
    while let Some(word) = words.next() {
        match word {
            "--arg" | "--argjson" => {
                if words.next().is_none() || words.next().is_none() {
                    return false;
                }
            }
            "--raw-output" | "--compact-output" | "--exit-status" | "--sort-keys" | "--slurp" => {}
            _ if word.starts_with('-') => {
                let flags = &word[1..];
                if flags.is_empty() || !flags.bytes().all(|flag| b"rcesSM".contains(&flag)) {
                    return false;
                }
            }
            // Only inline data queries. No external filter/module, null-input generator,
            // unknown option (even after the filter), or computed input filename.
            filter => {
                return (filter.starts_with(['.', '[', '{'])
                    || matches!(filter, "keys" | "keys_unsorted" | "length" | "to_entries")
                    || filter.starts_with("select(")
                    || filter.starts_with("map("))
                    && words.all(literal_query_operand);
            }
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReadCommandKind {
    Allowlisted,
    JqQuery,
}

fn classify_read_command(command: &str) -> Option<ReadCommandKind> {
    use crate::ai::tools::service::audit::{ShellJoin, command_prefix_is_read_only};

    let segments = split_unquoted_command_segments(command.trim());
    let mut substantive = segments
        .iter()
        .map(|s| s.command.as_str())
        .filter(|s| !s.is_empty() && !shell_segment_is_nav_or_env(s))
        .peekable();
    substantive.peek()?;
    if substantive.all(shell_segment_is_read_only) {
        return Some(ReadCommandKind::Allowlisted);
    }

    if command.contains('`')
        || ["$(", "${", "<(", ">(", "<<"]
            .iter()
            .any(|op| command.contains(op))
    {
        return None;
    }
    let mut has_jq = false;
    for (i, segment) in segments.iter().enumerate() {
        if segment.join == ShellJoin::Background || segment.has_redirection {
            return None;
        }
        let source = segment.command.as_str();
        if source.is_empty() && segment.join == ShellJoin::Sequence {
            continue;
        }
        let words = tokenize_shell_words(source);
        let (program, args) = words.split_first()?;
        if !literal_query_operand(program) {
            return None;
        }
        match program.rsplit('/').next()? {
            "cd" if program == "cd"
                && args.len() == 1
                && literal_query_operand(&args[0])
                && segment.join != ShellJoin::Pipe
                && !segments
                    .get(i + 1)
                    .is_some_and(|next| next.join == ShellJoin::Pipe) => {}
            "jq" if jq_query_args(args) && command_prefix_is_read_only(source, source.len()) => {
                has_jq = true;
            }
            _ if shell_segment_is_read_only(source)
                && command_prefix_is_read_only(source, source.len()) => {}
            _ => return None,
        }
    }
    has_jq.then_some(ReadCommandKind::JqQuery)
}

pub(crate) fn execute_command_is_read_only(command: &str) -> bool {
    classify_read_command(command).is_some()
}

pub(crate) fn execute_command_is_replayable_read(command: &str) -> bool {
    // Keep live queries and build checks out of same-turn replay.
    classify_read_command(command) == Some(ReadCommandKind::Allowlisted)
        && !command_is_cargo_verify(command)
}

/// Programs treated as read-only by the progress heuristic.
/// `sed` and `awk` stay excluded: even `sed -n` only disables default printing;
/// its program can still write (`w`) or execute commands (`e`).
pub(super) const READ_ONLY_COMMAND_PROGRAMS: &[&str] = &[
    "ls", "cat", "grep", "rg", "find", "fd", "head", "tail", "wc", "pwd", "echo", "stat", "tree",
    "file", "which", "type", "du", "df", "ps", "date", "env", "printenv", "sort", "uniq", "cut",
    "nl", "xxd", "od", "basename", "dirname", "realpath", "readlink", "less", "more", "diff",
    "cmp", "column",
];

/// Git subcommands treated as read-only by the progress heuristic.
/// Common mutating families such as `branch`, `tag`, `remote`, and `config`
/// are excluded; argument-dependent effects of listed subcommands are not checked.
pub(super) const GIT_READ_ONLY_SUBCOMMANDS: &[&str] = &[
    "status",
    "log",
    "diff",
    "show",
    "reflog",
    "blame",
    "describe",
    "rev-parse",
    "rev-list",
    "ls-files",
    "ls-tree",
    "cat-file",
    "shortlog",
    "whatchanged",
    "name-rev",
    "merge-base",
    "for-each-ref",
    "symbolic-ref",
    "count-objects",
    "diff-tree",
    "diff-index",
    "grep",
    "annotate",
];
