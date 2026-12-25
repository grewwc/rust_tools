use std::{
    cell::{Cell, RefCell},
    cmp::Ordering,
    fs,
    path::PathBuf,
    sync::{LazyLock, RwLock},
};

use rustyline::{
    Context, Editor, Helper,
    completion::{Completer, Pair},
    highlight::Highlighter,
    hint::Hinter,
    history::DefaultHistory,
    validate::Validator,
};

use crate::{
    ai::{
        driver::commands::session::is_top_level_export_output_path,
        tools::task_tools::{BackendId, backend_model_names},
    },
    commonw::utils::expanduser,
    cw::Trie,
};

pub(super) type LineEditor = Editor<CommandCompleter, DefaultHistory>;

static REPLY_CANDIDATES: LazyLock<RwLock<Vec<(i64, String)>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

static CURRENT_MODEL_HINT: LazyLock<RwLock<String>> = LazyLock::new(|| RwLock::new(String::new()));
/// Written by the driver after loading manifests. Completion sits on the hot path and must not rescan the disk on every Tab.
/// `None` means not yet initialized, kept as the compatibility fallback for unit tests and non-interactive calls.
static SKILL_NAME_CANDIDATES: LazyLock<RwLock<Option<Vec<CompletionCandidate>>>> =
    LazyLock::new(|| RwLock::new(None));
/// Same semantics as SKILL_NAME_CANDIDATES: `None` means the driver has not populated it yet,
/// and agent-name completion then falls back synchronously to a disk scan (otherwise Tab before the first input of a new session has no candidates).
static AGENT_NAME_CANDIDATES: LazyLock<RwLock<Option<Vec<CompletionCandidate>>>> =
    LazyLock::new(|| RwLock::new(None));
/// Remote serve sessions from the last `/sessions` listing in serve-chat:
/// `(id, title)` pairs in listing order (row number = index + 1). Written by
/// the serve-chat client after each successful listing; empty in the local
/// REPL, where no `/resume` command exists, so completion there is a no-op.
static SERVE_SESSION_CANDIDATES: LazyLock<RwLock<Vec<(String, String)>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

/// Checkpoint names of the current session, newest-first. The driver refreshes
/// this cache before each interactive prompt and after checkpoint mutations, so
/// Tab completion never needs to scan the disk itself.
static CHECKPOINT_NAME_CANDIDATES: LazyLock<RwLock<Vec<String>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));
static CHECKPOINT_BRANCH_CANDIDATES: LazyLock<RwLock<Vec<String>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

/// Command words the running client adds on top of [`COMMANDS_TRIE`]: serve-chat
/// registers commands of its own (`/resume`, `/bg`, ...), while the local REPL
/// registers `/proxy`. Kept apart from the trie so neither client is offered
/// the other's commands.
static EXTRA_COMMAND_WORDS: LazyLock<RwLock<Vec<String>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

pub(in crate::ai) struct RemoteSubagentCompletion {
    pub(in crate::ai) backends: Vec<BackendId>,
    pub(in crate::ai) model_names: Box<dyn Fn(BackendId) -> Vec<String>>,
}

thread_local! {
    static CURRENT_SUBAGENT_BACKEND: Cell<BackendId> = const { Cell::new(BackendId::KERNEL) };
    static REMOTE_SUBAGENT_COMPLETION: RefCell<Option<RemoteSubagentCompletion>> =
        const { RefCell::new(None) };

    /// Serve-chat `/cd` completion hook. When set, Tab after `/cd` asks this
    /// provider instead of listing the client's local disk: the serve-chat
    /// client installs a closure that fetches directory candidates from the
    /// remote server (`GET /cd-candidates`), because the session working
    /// directory lives there. The provider returns ready-to-insert candidate
    /// strings in the same shape as [`cd_fragment_candidates`]. The local REPL
    /// leaves this empty and keeps the disk path.
    ///
    /// Thread-local on purpose: the serve-chat client is a single-threaded
    /// REPL (the completer runs synchronously on its input thread), so the
    /// hook must not leak process-global completion state into other threads —
    /// the local REPL in the same process, or parallel tests, always see the
    /// disk path.
    static REMOTE_CD_CANDIDATES: RefCell<Option<Box<dyn Fn(&str) -> Vec<String>>>> =
        RefCell::new(None);
}

/// Shared top-level command prefixes for "/" and ":" completion.
static COMMANDS_TRIE: LazyLock<Trie> = LazyLock::new(|| {
    let mut trie = Trie::new();
    for &cmd in &[
        "/help",
        ":help",
        "/h",
        ":h",
        "/history",
        ":history",
        "/distill-session",
        ":distill-session",
        "/usage",
        ":usage",
        "/share",
        ":share",
        "/git",
        ":git",
        "/model",
        "/memo",
        ":memo",
        "/export",
        ":export",
        "/import",
        ":import",
        "/export-md",
        ":export-md",
        ":model",
        "/effort",
        ":effort",
        "/audit",
        ":audit",
        "/use",
        ":use",
        "/subagent",
        ":subagent",
        "/reset",
        ":reset",
        "/changes",
        ":changes",
        "/diff",
        ":diff",
        "/discuss",
        ":discuss",
        "/agent",
        ":agent",
        "/personas",
        ":personas",
        "/plugin",
        ":plugin",
        "/sessions",
        ":sessions",
        "/ss",
        ":ss",
        "/task",
        ":task",
        "/close",
        ":close",
        "/fork",
        ":fork",
        "/goal",
        ":goal",
        "/proc",
        ":proc",
        "/skills",
        ":skills",
        "/mark",
        ":mark",
        "/unmark",
        ":unmark",
        "/archive",
        ":archive",
        "/title",
        ":title",
        "/cd",
        ":cd",
        "/dirs",
        ":dirs",
        "/pwd",
        ":pwd",
        "/theme",
        ":theme",
    ] {
        trie.insert(cmd);
    }
    trie
});

/// Trie holding all CLI options starting with "--" and "-" (short forms included) to support option completion.
static FLAGS_TRIE: LazyLock<Trie> = LazyLock::new(|| {
    let mut trie = Trie::new();
    for flag in &[
        // bool options
        "--clear",
        "--new-session",
        "--new",
        "--resume",
        "-r",
        "--list-tools",
        "--list-mcp-tools",
        "--list-skills",
        "--list-agents",
        "--no-skills",
        "--help",
        "-h",
        "--interactive",
        "-i",
        "--consolidate-knowledge",
        "--distill-session",
        "--distill-dry-run",
        "--distill-limit",
        "--note-search",
        "-ns",
        "--generate-completions",
        // string/int options
        "--model",
        "-m",
        "--agent",
        "-a",
        "--session",
        "-ss",
        "--files",
        "-f",
        "--mcp-config",
        "--reasoning-effort",
        "-re",
        "--note",
        "-n",
        "--note-delete",
        "-nd",
        "--note-edit",
        "-ne",
    ] {
        trie.insert(flag);
    }
    trie
});

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::ai) struct CompletionCandidate {
    pub(in crate::ai) display: String,
    pub(in crate::ai) replacement: String,
}

#[derive(Clone, Default)]
pub(in crate::ai) struct CommandCompleter;

impl CommandCompleter {
    pub(in crate::ai) fn set_reply_candidates(candidates: Vec<(i64, String)>) {
        if let Ok(mut guard) = REPLY_CANDIDATES.write() {
            *guard = candidates;
        }
    }

    pub(in crate::ai) fn set_current_model_hint(model: &str) {
        if let Ok(mut guard) = CURRENT_MODEL_HINT.write() {
            *guard = model.trim().to_string();
        }
    }

    pub(crate) fn current_model_hint() -> Option<String> {
        CURRENT_MODEL_HINT
            .read()
            .ok()
            .map(|guard| guard.trim().to_string())
            .filter(|model| !model.is_empty())
    }

    /// Update the skill completion cache from the runtime manifest snapshot.
    pub(in crate::ai) fn set_skill_manifests(manifests: &[crate::ai::skills::SkillManifest]) {
        if let Ok(mut guard) = SKILL_NAME_CANDIDATES.write() {
            *guard = Some(Self::skill_candidates_from_manifests(manifests));
        }
    }

    /// Update the skill completion cache from remote name/description pairs.
    /// Serve-chat owns this path: the server skill list backs Tab completion
    /// so `/skills` and `@skills` suggest what a remote turn can force.
    /// Empty descriptions render as the bare name, matching local manifests.
    pub(in crate::ai) fn set_skill_name_descriptions(entries: Vec<(String, String)>) {
        if let Ok(mut guard) = SKILL_NAME_CANDIDATES.write() {
            *guard = Some(Self::skill_candidates_from_name_descriptions(entries));
        }
    }

    /// Build skill candidates from remote name/description pairs. Pure helper
    /// behind [`Self::set_skill_name_descriptions`]; kept separate so tests
    /// cover the display shape without touching the global cache.
    fn skill_candidates_from_name_descriptions(
        entries: Vec<(String, String)>,
    ) -> Vec<CompletionCandidate> {
        entries
            .into_iter()
            .filter(|(name, _)| !name.trim().is_empty())
            .map(|(name, description)| {
                let trimmed = description.trim();
                let display = if trimmed.is_empty() {
                    name.clone()
                } else {
                    format!("{name} · {trimmed}")
                };
                CompletionCandidate {
                    display,
                    replacement: name,
                }
            })
            .collect()
    }

    /// Update the switchable-agent completion cache from the runtime manifest snapshot.
    pub(in crate::ai) fn set_agent_manifests(manifests: &[crate::ai::agents::AgentManifest]) {
        if let Ok(mut guard) = AGENT_NAME_CANDIDATES.write() {
            *guard = Some(Self::agent_candidates_from_manifests(manifests));
        }
    }

    /// Update the serve-session completion cache from the last `/sessions`
    /// listing (serve-chat only). Entries are `(id, title)` in listing order.
    pub(in crate::ai) fn set_serve_session_candidates(entries: Vec<(String, String)>) {
        if let Ok(mut guard) = SERVE_SESSION_CANDIDATES.write() {
            *guard = entries;
        }
    }

    /// Update the checkpoint-name completion cache (see
    /// [`CHECKPOINT_NAME_CANDIDATES`]). Names arrive newest-first; later calls
    /// replace the set.
    pub(in crate::ai) fn set_checkpoint_name_candidates(names: Vec<String>) {
        if let Ok(mut guard) = CHECKPOINT_NAME_CANDIDATES.write() {
            *guard = names;
        }
    }

    pub(in crate::ai) fn set_checkpoint_branch_candidates(names: Vec<String>) {
        if let Ok(mut guard) = CHECKPOINT_BRANCH_CANDIDATES.write() {
            *guard = names;
        }
    }

    pub(in crate::ai) fn clear_checkpoint_candidates() {
        Self::set_checkpoint_name_candidates(Vec::new());
        Self::set_checkpoint_branch_candidates(Vec::new());
    }

    /// Replace the client-registered command words used for first-token
    /// completion (see [`EXTRA_COMMAND_WORDS`]). Called once by a client whose
    /// command set differs from the shared table; later calls replace the set.
    pub(in crate::ai) fn set_extra_command_words(words: Vec<String>) {
        if let Ok(mut guard) = EXTRA_COMMAND_WORDS.write() {
            let mut words = words;
            words.sort();
            words.dedup();
            *guard = words;
        }
    }

    pub(in crate::ai) fn has_extra_command_word(word: &str) -> bool {
        EXTRA_COMMAND_WORDS
            .read()
            .is_ok_and(|commands| commands.iter().any(|command| command == word))
    }

    /// Install or clear the serve-chat `/cd` completion provider (see
    /// [`REMOTE_CD_CANDIDATES`]). Called once per serve-chat connection; a
    /// `None` clears the hook when the chat exits so a later local REPL in the
    /// same process never completes against a dead server.
    pub(in crate::ai) fn set_remote_cd_candidates_provider(
        provider: Option<Box<dyn Fn(&str) -> Vec<String>>>,
    ) {
        REMOTE_CD_CANDIDATES.with(|slot| *slot.borrow_mut() = provider);
    }

    pub(in crate::ai) fn set_current_subagent_backend(backend: BackendId) {
        CURRENT_SUBAGENT_BACKEND.set(backend);
    }

    #[cfg(feature = "serve-client")]
    pub(in crate::ai) fn set_remote_subagent_completion(remote: Option<RemoteSubagentCompletion>) {
        REMOTE_SUBAGENT_COMPLETION.with(|slot| *slot.borrow_mut() = remote);
    }

    /// Client-registered command words matching `token` (empty when none).
    fn extra_command_words_with_prefix(token: &str) -> Vec<String> {
        EXTRA_COMMAND_WORDS
            .read()
            .map(|guard| {
                guard
                    .iter()
                    .filter(|word| word.starts_with(token))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    fn top_level_commands() -> &'static [&'static str] {
        &[
            "/help",
            ":help",
            "/h",
            ":h",
            "/history",
            ":history",
            "/distill-session",
            ":distill-session",
            "/usage",
            ":usage",
            "/share",
            ":share",
            "/git",
            ":git",
            "/model",
            "/memo",
            ":memo",
            "/export",
            ":export",
            "/import",
            ":import",
            "/export-md",
            ":export-md",
            ":model",
            "/effort",
            ":effort",
            "/audit",
            ":audit",
            "/use",
            ":use",
            "/subagent",
            ":subagent",
            "/reset",
            ":reset",
            "/changes",
            ":changes",
            "/diff",
            ":diff",
            "/discuss",
            ":discuss",
            "/agent",
            ":agent",
            "/personas",
            ":personas",
            "/plugin",
            ":plugin",
            "/sessions",
            ":sessions",
            "/ss",
            ":ss",
            "/task",
            ":task",
            "/close",
            ":close",
            "/fork",
            ":fork",
            "/goal",
            ":goal",
            "/proc",
            ":proc",
            "/skills",
            ":skills",
            "/mark",
            ":mark",
            "/unmark",
            ":unmark",
            "/archive",
            ":archive",
            "/theme",
            ":theme",
        ]
    }

    fn is_model_command(token: &str) -> bool {
        matches!(token, "/model" | ":model")
    }

    fn plain_candidates(values: impl IntoIterator<Item = String>) -> Vec<CompletionCandidate> {
        values
            .into_iter()
            .map(|value| CompletionCandidate {
                display: value.clone(),
                replacement: value,
            })
            .collect()
    }

    fn model_handle(model: &crate::ai::model_names::ModelDef) -> String {
        crate::ai::model_names::model_handle(model)
    }

    fn model_replacement(model: &crate::ai::model_names::ModelDef) -> String {
        // replacement uses model.key so find_by_identifier can resolve it correctly by key.
        // When key is empty, fall back to handle (compatible with older models).
        let key = model.key.trim();
        if key.is_empty() {
            Self::model_handle(model)
        } else {
            key.to_string()
        }
    }

    fn current_model_matches(
        current: Option<&str>,
        model: &crate::ai::model_names::ModelDef,
    ) -> bool {
        let Some(current) = current else {
            return false;
        };
        let handle = Self::model_handle(model);
        crate::ai::model_names::find_by_identifier(current)
            .map(|def| Self::model_handle(def).eq_ignore_ascii_case(&handle))
            .unwrap_or_else(|| {
                current.eq_ignore_ascii_case(&model.name) || current.eq_ignore_ascii_case(&handle)
            })
    }

    fn ordered_model_names() -> Vec<String> {
        let current = Self::current_model_hint();
        let mut current_first = Vec::new();
        let mut rest = Vec::new();
        for model in crate::ai::model_names::all() {
            let replacement = Self::model_replacement(model);
            if Self::current_model_matches(current.as_deref(), model) {
                current_first.push(replacement);
            } else {
                rest.push(replacement);
            }
        }
        current_first.extend(rest);
        current_first
    }

    fn model_candidate_detail(model: &crate::ai::model_names::ModelDef) -> String {
        let mut flags = Vec::new();
        if model.enable_thinking {
            flags.push("thinking");
        }
        if model.tools_default_enabled {
            flags.push("tools");
        }
        if model.is_vl {
            flags.push("vl");
        }
        let flags = if flags.is_empty() {
            "plain".to_string()
        } else {
            flags.join("/")
        };
        let handle = Self::model_handle(model);
        format!(
            "{} · {}/{} · {}",
            handle,
            crate::ai::model_names::platform_label(model),
            crate::ai::model_names::adapter_slug(model.adapter),
            flags
        )
    }

    fn model_command_candidates(prefix: &str) -> Vec<CompletionCandidate> {
        let current = Self::current_model_hint();
        let mut candidates = Vec::new();
        for model in crate::ai::model_names::all() {
            let replacement = Self::model_replacement(model);
            let display = if Self::current_model_matches(current.as_deref(), model) {
                format!("{} · current", Self::model_candidate_detail(model))
            } else {
                Self::model_candidate_detail(model)
            };
            candidates.push(CompletionCandidate {
                display,
                replacement: format!("{prefix} {}", replacement),
            });
        }
        candidates
    }

    fn model_name_candidates() -> Vec<CompletionCandidate> {
        let current = Self::current_model_hint();
        let mut candidates = Vec::new();
        for replacement in Self::ordered_model_names() {
            let model = crate::ai::model_names::find_by_identifier(&replacement)
                .expect("ordered model handle must exist");
            let display = if Self::current_model_matches(current.as_deref(), model) {
                format!("{} · current", Self::model_candidate_detail(model))
            } else {
                Self::model_candidate_detail(model)
            };
            candidates.push(CompletionCandidate {
                display,
                replacement,
            });
        }
        candidates
    }

    /// Model-name completion match ranks:
    /// - 0: prefix match on replacement (original behavior, case-insensitive)
    /// - 1: two-segment "name + platform" match, e.g. `deep-v` → `deepseek-v4-flash-volcano`
    /// - 2..=255: fuzzy subsequence match over key/name/platform/aliases, graded by score
    /// Returns None when nothing matches.
    fn model_token_match_rank(token: &str, model: &crate::ai::model_names::ModelDef) -> Option<u8> {
        let token = token.trim().to_ascii_lowercase();
        // With an empty token (e.g. Tab right after `/model `), an empty prefix matches all models (original behavior).
        let replacement = Self::model_replacement(model).to_ascii_lowercase();
        if replacement.starts_with(&token) {
            return Some(0);
        }
        // Two-segment: treat the last segment as the platform prefix, e.g. `deep-v` → `deep` + platform `v`.
        if let Some((head, tail)) = token.rsplit_once(['-', '.', '_', '/', ':', ' ']) {
            if !head.is_empty() && !tail.is_empty() {
                let key = model.key.to_ascii_lowercase();
                let name = model.name.to_ascii_lowercase();
                let platform = crate::ai::model_names::platform_slug(model).to_ascii_lowercase();
                // Encrypted `enc:...` names are opaque blobs: never match their
                // literal prefix (mirrors the fuzzy-tier field filter below).
                let head_matches = key.starts_with(&head)
                    || (!Self::is_encrypted_model_name(&model.name) && name.starts_with(&head));
                if head_matches && platform.starts_with(tail) {
                    return Some(1);
                }
            }
        }
        // Fuzzy subsequence fallback over key/name/platform/aliases, graded by score
        // but always ranked below the structured tiers above (min rank 2). Each
        // field scores independently (best wins) so a match can never span field
        // boundaries, e.g. `f` from the key plus `re` from the platform.
        Self::model_search_fields(model)
            .iter()
            .filter_map(|field| Self::fuzzy_match_score(&token, field))
            .max()
            .map(|score| Self::fuzzy_score_to_rank(score, 2))
    }

    /// Encrypted model names (`enc:...`) are opaque ciphertext, not human text:
    /// matching them produces random hits (e.g. `fre` hitting bytes inside the
    /// blob). Mirrors the display-side rule in `model_names::model_handle`,
    /// which already substitutes the key for such names.
    fn is_encrypted_model_name(name: &str) -> bool {
        name.starts_with("enc:")
    }

    /// Search fields used for fuzzy matching: key, name, platform, aliases.
    /// Encrypted names and empty fields are excluded.
    fn model_search_fields(model: &crate::ai::model_names::ModelDef) -> Vec<String> {
        let mut fields = Vec::new();
        if !model.key.trim().is_empty() {
            fields.push(model.key.clone());
        }
        if !model.name.trim().is_empty() && !Self::is_encrypted_model_name(&model.name) {
            fields.push(model.name.clone());
        }
        let platform = crate::ai::model_names::platform_slug(model);
        if !platform.trim().is_empty() {
            fields.push(platform);
        }
        for alias in &model.aliases {
            if !alias.trim().is_empty() {
                fields.push(alias.clone());
            }
        }
        fields
    }

    /// Fuzzy subsequence match used as the generic name-matching fallback (agents,
    /// skills, models): every query character must appear in the candidate in order
    /// (ASCII case-insensitive), with no segment splitting required. The returned
    /// score grades match quality (higher is better): `+1` per matched character,
    /// `+8` when it sits on a word boundary (start of candidate, right after a
    /// `- . _ / : space` separator, or an ASCII camelCase hump), `+5` when it
    /// continues a consecutive run, minus a capped penalty for the characters
    /// skipped between two matches so long gaps sink loose matches. Returns `None`
    /// when `query` is not an in-order subsequence of `candidate`; an empty query
    /// matches nothing here (callers rank empty tokens via their exact-prefix tier).
    /// Quality gate: a subsequence only counts when the query is a contiguous
    /// substring of the candidate or its first matched character sits on a word
    /// boundary. This rejects the worst class (mid-word start plus scattered
    /// rest, e.g. `fre` inside random bytes) while keeping anchored shorthand
    /// (`asc` → `async-agent-auditor`) and plain substrings (`ync` → `async`).
    fn fuzzy_match_score(query: &str, candidate: &str) -> Option<i64> {
        let lowered_query = query.trim().to_ascii_lowercase();
        let query: Vec<char> = lowered_query.chars().collect();
        if query.is_empty() {
            return None;
        }
        let chars: Vec<char> = candidate.chars().collect();
        let lowered: Vec<char> = candidate.to_ascii_lowercase().chars().collect();
        let mut qi = 0;
        let mut prev: Option<usize> = None;
        let mut first: Option<usize> = None;
        let mut score: i64 = 0;
        for (i, ch) in lowered.iter().enumerate() {
            if qi == query.len() {
                break;
            }
            if *ch != query[qi] {
                continue;
            }
            score += 1;
            if Self::is_fuzzy_boundary(&chars, i) {
                score += 8;
            }
            if let Some(p) = prev {
                if p + 1 == i {
                    score += 5;
                } else {
                    // Cap the gap penalty so one long gap cannot dominate the score.
                    score -= (((i - p - 1).min(8) as i64) + 1) / 2;
                }
            }
            prev = Some(i);
            if first.is_none() {
                first = Some(i);
            }
            qi += 1;
        }
        if qi != query.len() {
            return None;
        }
        let anchored = first.is_some_and(|i| Self::is_fuzzy_boundary(&chars, i));
        let contiguous = candidate.to_ascii_lowercase().contains(&lowered_query);
        (anchored || contiguous).then_some(score)
    }

    /// Word-boundary test shared by fuzzy scoring and its quality gate: start
    /// of candidate, right after a `- . _ / : space` separator, or an ASCII
    /// camelCase hump. ASCII case folding is 1:1 per char, so `chars` keeps the
    /// original case and camelCase boundaries stay detectable.
    fn is_fuzzy_boundary(chars: &[char], i: usize) -> bool {
        i == 0
            || matches!(chars[i - 1], '-' | '.' | '_' | '/' | ':' | ' ')
            || (chars[i - 1].is_ascii_lowercase() && chars[i].is_ascii_uppercase())
    }

    /// Map a fuzzy score (higher = better) onto the rank scale (lower = better)
    /// used by the completion sorts, clamped to `min_rank..=255` so callers can
    /// reserve smaller ranks for stronger tiers (exact prefix = 0, structured
    /// name+platform match = 1).
    fn fuzzy_score_to_rank(score: i64, min_rank: u8) -> u8 {
        (255 - score).clamp(i64::from(min_rank), i64::from(u8::MAX)) as u8
    }

    /// Generic name completion match ranks (agent / skill etc.):
    /// - 0: prefix match on replacement (original behavior, case-insensitive)
    /// - 1..=255: fuzzy subsequence match on the replacement, graded by match quality
    ///   (word-boundary hits and consecutive runs rank above loose gap matches), e.g.
    ///   `fast` → `audit-fast`, `own` → `audit_own_changes`, `asc` → `async-agent-auditor`
    ///   The fuzzy tier applies the shared quality gate (contiguous substring or
    ///   boundary-anchored first character); see `fuzzy_match_score`.
    /// Only the name itself participates: descriptions are display-only and never matched (preventing `audit_o`
    /// from falsely hitting unrelated skills whose descriptions contain words like "audits of").
    /// Returns None when nothing matches.
    fn name_token_match_rank(token: &str, replacement: &str) -> Option<u8> {
        if replacement
            .to_ascii_lowercase()
            .starts_with(&token.trim().to_ascii_lowercase())
        {
            return Some(0);
        }
        Self::fuzzy_match_score(token, replacement).map(|score| Self::fuzzy_score_to_rank(score, 1))
    }

    fn agent_subcommands() -> &'static [&'static str] {
        &["help", "list", "current", "use", "auto", "reload"]
    }

    fn agent_candidates_from_manifests(
        manifests: &[crate::ai::agents::AgentManifest],
    ) -> Vec<CompletionCandidate> {
        crate::ai::agents::get_primary_agents(manifests)
            .into_iter()
            .map(|agent| CompletionCandidate {
                display: format!("{} · {}", agent.name, agent.description),
                replacement: agent.name.clone(),
            })
            .collect()
    }

    /// Name candidates for primary agents, with descriptions for display.
    fn agent_name_candidates(token: &str) -> Vec<CompletionCandidate> {
        let candidates = if let Ok(guard) = AGENT_NAME_CANDIDATES.read()
            && let Some(candidates) = guard.as_ref()
        {
            candidates.clone()
        } else {
            // When the cache is not yet populated (before the first input is submitted / non-interactive calls / unit tests),
            // fall back synchronously to a disk scan, mirroring the skill completion fallback when SKILL_NAME_CANDIDATES=None.
            Self::agent_candidates_from_manifests(&crate::ai::agents::load_all_agents())
        };
        // Smart matching: exact prefix (rank 0) > graded fuzzy subsequence (e.g. `fast` → `audit-fast`),
        // consistent with model completion. Only names match; descriptions are display-only.
        let mut matched: Vec<(u8, CompletionCandidate)> = candidates
            .into_iter()
            .filter_map(|candidate| {
                Self::name_token_match_rank(token, &candidate.replacement)
                    .map(|rank| (rank, candidate))
            })
            .collect();
        matched.sort_by_key(|(rank, _)| *rank);
        matched
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect()
    }

    /// Row-number and id-prefix candidates for serve-chat `/resume`, backed by
    /// the last `/sessions` listing. Numbers match on row prefix; ids need a
    /// non-empty prefix (an empty token already lists every row by number,
    /// so id duplicates would only add noise).
    fn serve_session_candidates(token: &str) -> Vec<CompletionCandidate> {
        let entries = SERVE_SESSION_CANDIDATES
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        let mut out = Vec::new();
        for (index, (id, title)) in entries.iter().enumerate() {
            let number = (index + 1).to_string();
            if number.starts_with(token) {
                out.push(CompletionCandidate {
                    display: format!("{number} · {title}"),
                    replacement: number,
                });
            } else if !token.is_empty() && id.starts_with(token) {
                out.push(CompletionCandidate {
                    display: format!("{id} · {title}"),
                    replacement: id.clone(),
                });
            }
        }
        out
    }

    /// Second-level subcommand literals of `/model`. Note: these subcommands and "model names" occupy
    /// the second token mutually exclusively; so Tab can complete both subcommands and model names,
    /// `complete_for_line` merges them into one candidate list (prefix-filtered).
    fn model_subcommands() -> &'static [&'static str] {
        &["current", "list", "help", "effort"]
    }

    /// Third-token candidates for `/model effort`: reasoning-effort levels + auto/off.
    fn model_effort_levels() -> &'static [&'static str] {
        &[
            "minimal", "low", "medium", "high", "xhigh", "max", "auto", "off",
        ]
    }

    fn subagent_backend_available(backend: BackendId) -> bool {
        REMOTE_SUBAGENT_COMPLETION.with(|slot| {
            slot.borrow()
                .as_ref()
                .is_none_or(|remote| remote.backends.contains(&backend))
        })
    }

    fn backend_model_candidates(backend: BackendId, token: &str) -> Vec<CompletionCandidate> {
        let models = REMOTE_SUBAGENT_COMPLETION.with(|slot| {
            slot.borrow().as_ref().map(|remote| {
                if remote.backends.contains(&backend) {
                    (remote.model_names)(backend)
                } else {
                    Vec::new()
                }
            })
        });
        let mut matched: Vec<(u8, String)> = models
            .unwrap_or_else(|| backend_model_names(backend))
            .into_iter()
            .filter_map(|name| Self::name_token_match_rank(token, &name).map(|rank| (rank, name)))
            .collect();
        matched.sort_by_key(|(rank, _)| *rank);
        Self::plain_candidates(matched.into_iter().map(|(_, name)| name))
    }

    fn subagent_model_flag_candidates(token: &str) -> Vec<CompletionCandidate> {
        Self::plain_candidates(
            ["--model"]
                .into_iter()
                .filter(|flag| flag.starts_with(token))
                .map(str::to_owned),
        )
    }

    fn complete_backend_with_model(token: &str, backend: BackendId) -> Vec<CompletionCandidate> {
        let models = Self::backend_model_candidates(backend, "");
        if models.is_empty() {
            return vec![CompletionCandidate {
                display: token.to_string(),
                replacement: format!("{token} "),
            }];
        }
        models
            .into_iter()
            .map(|candidate| CompletionCandidate {
                display: candidate.display,
                replacement: format!("{token} {}", candidate.replacement),
            })
            .collect()
    }

    fn session_subcommands() -> &'static [&'static str] {
        crate::ai::driver::commands::session::CANONICAL_SESSION_SUBCOMMANDS
    }

    /// Second-token candidates of `/sessions` (`/ss`): canonical subcommands.
    fn session_subcommand_candidates(token: &str) -> Vec<CompletionCandidate> {
        Self::plain_candidates(
            Self::session_subcommands()
                .iter()
                .filter(|sub| sub.starts_with(token))
                .map(|sub| (*sub).to_string()),
        )
    }

    /// Argument candidates of `/sessions <sub> <TAB>`, where `arg_index` counts
    /// the argument being completed (0 is the token right after `<sub>`).
    ///
    /// Only the export/import family is position-aware: `export` and `markdown`
    /// take a session selector and then an output path, the
    /// `export-<selector>` shorthands already imply the selector, and `import`
    /// takes a `.zip` path. `archive` is a list view like `workers`/`all` (an
    /// optional `verbose` combines with it). Every other position keeps the
    /// plain subcommand list.
    fn session_argument_candidates(
        sub: &str,
        arg_index: usize,
        token: &str,
    ) -> Vec<CompletionCandidate> {
        match (sub, arg_index) {
            ("export", 0) | ("markdown" | "md", 0) => Self::session_selector_candidates(token),
            ("export", 1) | ("markdown" | "md", 1) => Self::output_path_candidates(token),
            ("export-current" | "export-cur" | "export-last" | "export-latest", 0) => {
                Self::output_path_candidates(token)
            }
            ("import", 0) => distill_zip_candidates(token),
            // Extra arguments of the export/import family have nothing
            // to offer; every other subcommand keeps the pre-existing
            // subcommand list.
            (
                "export" | "markdown" | "md" | "export-current" | "export-cur" | "export-last"
                | "export-latest" | "import",
                _,
            ) => Vec::new(),
            _ => Self::session_subcommand_candidates(token),
        }
    }

    /// `<id|current|last>` session selectors: the literals first, then stored
    /// session ids from the sessions root.
    fn session_selector_candidates(token: &str) -> Vec<CompletionCandidate> {
        let mut candidates = Self::plain_candidates(
            ["current", "last"]
                .into_iter()
                .filter(|selector| selector.starts_with(token))
                .map(str::to_string),
        );
        candidates.extend(Self::history_session_id_candidates(token));
        candidates
    }

    /// Output-path candidates for session export and Markdown commands:
    /// file-reference candidates with the `@` prefix removed.
    fn output_path_candidates(token: &str) -> Vec<CompletionCandidate> {
        Self::plain_candidates(
            complete_path_fragment(token, None)
                .into_iter()
                .map(|path| path.strip_prefix('@').unwrap_or(&path).to_string()),
        )
    }

    fn persona_subcommands() -> &'static [&'static str] {
        &["list", "current", "create", "new", "use", "delete", "help"]
    }

    /// Subcommand literals of `/plugin` / `:plugin` (canonical names; the
    /// parser also accepts `uninstall` for `remove`).
    fn plugin_subcommands() -> &'static [&'static str] {
        &[
            "list", "install", "remove", "enable", "disable", "info", "update", "commands", "help",
        ]
    }

    /// Name candidates of installed plugins for `/plugin remove|enable|disable|info`.
    /// Skills and agents arrive through driver-published caches; plugins have
    /// none, so this scans the plugins directory on each Tab (the same fallback
    /// the agent completion uses before its cache is filled). An unreadable or
    /// empty directory yields no candidates instead of failing completion.
    fn plugin_name_candidates(token: &str) -> Vec<CompletionCandidate> {
        let mut matched: Vec<(u8, CompletionCandidate)> = crate::ai::plugins::installed_plugins()
            .into_iter()
            .map(|plugin| CompletionCandidate {
                display: format!(
                    "{} · {} · {}",
                    plugin.name,
                    plugin.version,
                    if plugin.enabled {
                        "enabled"
                    } else {
                        "disabled"
                    }
                ),
                replacement: plugin.name,
            })
            .filter_map(|candidate| {
                Self::name_token_match_rank(token, &candidate.replacement)
                    .map(|rank| (rank, candidate))
            })
            .collect();
        matched.sort_by_key(|(rank, _)| *rank);
        matched
            .into_iter()
            .map(|(_, candidate)| candidate)
            .collect()
    }

    /// Subcommands of `/usage`.
    fn usage_subcommands() -> &'static [&'static str] {
        &[
            "today", "7d", "30d", "all", "models", "sources", "daily", "trend", "days", "help",
        ]
    }

    /// Subcommands of `/discuss` and `/task` (both take `status [room]` or `help`).
    fn discuss_task_subcommands() -> &'static [&'static str] {
        &["status", "help"]
    }

    /// Subcommands of `/git`.
    fn checkpoint_subcommands() -> &'static [&'static str] {
        &[
            "save", "commit", "tree", "list", "checkout", "branch", "switch", "delete", "clear",
            "help",
        ]
    }

    /// Checkpoint-name candidates for checkpoint-switch and delete commands
    /// (best-effort): names from the
    /// driver-published cache, newest-first, capped so a large checkpoint
    /// directory never floods the candidate list. `include_aliases` adds the
    /// `checkout` pointer aliases (`HEAD`, `@`, `-`, `latest`); `delete`
    /// rejects pointer aliases, so it gets names only. An unpopulated cache
    /// yields no candidates instead of failing completion.
    fn checkpoint_name_candidates(token: &str, include_aliases: bool) -> Vec<CompletionCandidate> {
        let mut candidates = Vec::new();
        if include_aliases {
            for alias in ["HEAD", "@", "-", "latest"] {
                if alias.to_lowercase().starts_with(&token.to_lowercase()) {
                    let kind = if alias == "-" {
                        "previous checkout"
                    } else {
                        "checkpoint alias"
                    };
                    candidates.push(CompletionCandidate {
                        display: format!("{alias} · {kind}"),
                        replacement: alias.to_string(),
                    });
                }
            }
        }
        if let Ok(guard) = CHECKPOINT_NAME_CANDIDATES.read() {
            let mut names: Vec<&str> = guard
                .iter()
                .map(String::as_str)
                .filter(|name| name.starts_with(token))
                .collect();
            names.truncate(50);
            candidates.extend(names.into_iter().map(|name| CompletionCandidate {
                display: format!("{name} · checkpoint"),
                replacement: name.to_string(),
            }));
        }
        candidates
    }

    fn checkpoint_branch_candidates(token: &str) -> Vec<CompletionCandidate> {
        CHECKPOINT_BRANCH_CANDIDATES
            .read()
            .map(|guard| {
                guard
                    .iter()
                    .filter(|name| name.starts_with(token))
                    .take(50)
                    .map(|name| CompletionCandidate {
                        display: format!("{name} · branch"),
                        replacement: name.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn checkpoint_revision_candidates(token: &str) -> Vec<CompletionCandidate> {
        let mut candidates = Self::checkpoint_branch_candidates(token);
        candidates.extend(Self::checkpoint_name_candidates(token, true));
        candidates
    }

    /// Candidates for `/git checkout` / `/git switch` arguments
    /// (`<target> [--save <name> | --discard]`, plus the `-b`/`-c`
    /// create form). Walks the quote-aware typed words (same splitting
    /// the parser uses, so `--save "my work"` counts as one value) so
    /// the preservation flags stay available after a target, value
    /// slots stay silent, and the mutually exclusive `--save`/`--discard`
    /// pair never offers its other half. An unterminated quote means
    /// the cursor is still inside a value being typed, so nothing is
    /// offered rather than corrupting it. `base` holds the token-filtered
    /// target candidates (revisions for checkout, branches for switch);
    /// after a create flag both offer revisions as the start point.
    /// `dash_alias` adds the `-` previous-checkout target for switch.
    fn navigation_candidates(
        args_span: &str,
        token: &str,
        create_flag: &str,
        create_hint: &str,
        base: Vec<CompletionCandidate>,
        dash_alias: bool,
    ) -> Vec<CompletionCandidate> {
        if Self::has_open_quote(args_span) {
            return Vec::new();
        }
        let rest = Self::split_quoted_words(args_span);
        let mut create_seen = false;
        let mut target_seen = false;
        let mut save_seen = false;
        let mut discard_seen = false;
        let mut index = 0;
        while index < rest.len() {
            let arg = rest[index].as_str();
            if arg == create_flag || arg == "--create" {
                if index + 1 >= rest.len() {
                    return Vec::new();
                }
                create_seen = true;
                index += 2;
            } else if arg == "--save" || arg == "--as" {
                if index + 1 >= rest.len() {
                    return Vec::new();
                }
                save_seen = true;
                index += 2;
            } else if arg.starts_with("--save=") || arg.starts_with("--as=") {
                save_seen = true;
                index += 1;
            } else if arg == "--discard" {
                discard_seen = true;
                index += 1;
            } else if arg.len() > 1 && arg.starts_with('-') {
                // Unknown option: the parser rejects the line, so no
                // continuation is valid. A bare `-` is the
                // previous-checkout target, not an option.
                return Vec::new();
            } else if !target_seen {
                target_seen = true;
                index += 1;
            } else {
                // A second positional is the save-as name.
                save_seen = true;
                index += 1;
            }
        }
        let mut candidates = Vec::new();
        if !target_seen {
            if create_seen {
                candidates.extend(Self::checkpoint_revision_candidates(token));
            } else {
                candidates.extend(base);
                if create_flag.starts_with(token) {
                    candidates.push(CompletionCandidate {
                        display: format!("{create_flag} · {create_hint}"),
                        replacement: create_flag.to_string(),
                    });
                }
                if dash_alias && "-".starts_with(token) {
                    candidates.push(CompletionCandidate {
                        display: "- · previous checkout".to_string(),
                        replacement: "-".to_string(),
                    });
                }
            }
        }
        if !save_seen && !discard_seen {
            for (flag, hint) in [
                ("--save", "preserve dirty history under a name"),
                ("--discard", "drop un-checkpointed turns"),
            ] {
                if flag.starts_with(token) {
                    candidates.push(CompletionCandidate {
                        display: format!("{flag} · {hint}"),
                        replacement: flag.to_string(),
                    });
                }
            }
        }
        candidates
    }

    /// Whether `text` ends inside an unterminated single/double quote
    /// (same escape rules as the `/git commit` argument splitter: `\`
    /// escapes the next char, except inside single quotes where it is
    /// literal). Keeps flag candidates out of an open message.
    fn has_open_quote(text: &str) -> bool {
        let mut quote = None;
        let mut chars = text.chars();
        while let Some(ch) = chars.next() {
            if let Some(delimiter) = quote {
                if ch == delimiter {
                    quote = None;
                } else if ch == '\\' && delimiter == '"' {
                    chars.next();
                }
            } else if ch == '\\' {
                chars.next();
            } else if ch == '\'' || ch == '"' {
                quote = Some(ch);
            }
        }
        quote.is_some()
    }

    /// Quote-aware word split mirroring the `/git` argument splitter
    /// (`split_quoted_args` in the checkpoint driver): quotes group
    /// words, `\` escapes the next character (literal inside single
    /// quotes). Callers only pass balanced text (`has_open_quote` is
    /// false), so this is infallible; a trailing `\` is kept literally
    /// as an unreachable-in-practice fallback (the span always ends at
    /// a whitespace boundary).
    fn split_quoted_words(text: &str) -> Vec<String> {
        let mut words = Vec::new();
        let mut word = String::new();
        let mut quote = None;
        let mut in_word = false;
        let mut chars = text.chars();
        while let Some(ch) = chars.next() {
            if let Some(delimiter) = quote {
                if ch == delimiter {
                    quote = None;
                } else if ch == '\\' && delimiter == '"' {
                    if let Some(escaped) = chars.next() {
                        word.push(escaped);
                    }
                } else {
                    word.push(ch);
                }
                continue;
            }
            match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    in_word = true;
                }
                '\\' => {
                    if let Some(escaped) = chars.next() {
                        word.push(escaped);
                    } else {
                        word.push('\\');
                    }
                    in_word = true;
                }
                ch if ch.is_whitespace() => {
                    if in_word {
                        words.push(std::mem::take(&mut word));
                        in_word = false;
                    }
                }
                _ => {
                    word.push(ch);
                    in_word = true;
                }
            }
        }
        if in_word {
            words.push(word);
        }
        words
    }

    /// The argument text after the `/git` subcommand word. `span` starts
    /// with `/git <sub>` (or the `:` alias) and the `/git ` prefix holds
    /// no subcommand word, so the first occurrence of `sub` is the
    /// subcommand itself (same remainder trick the parser uses).
    fn args_after_subcommand<'a>(span: &'a str, sub: &str) -> &'a str {
        span.split_once(sub)
            .map(|(_, rest)| rest.trim_start())
            .unwrap_or_default()
    }

    /// Topics of `/help` (same set `try_handle_help_command` accepts).
    fn help_topics() -> &'static [&'static str] {
        &["cmd", "commands", "shortcuts"]
    }

    /// Leading flags accepted by `/audit` and its `:` alias.
    fn audit_subcommands() -> &'static [&'static str] {
        &["--deep", "--fast", "-f"]
    }

    /// Subcommands of `/changes` / `/diff` (-- long options are primary, matching the command docs;
    /// the bare-word forms `stat`/`json`/`patch`/`open`/`help` are accepted by the parser too).
    fn changes_subcommands() -> &'static [&'static str] {
        &["--help", "--stat", "--json", "--patch", "--open"]
    }

    /// Editor candidates for `/changes --open [editor]` (same aliases `changes::EditorKind::from_str`
    /// accepts, using the canonical names).
    fn changes_open_editors() -> &'static [&'static str] {
        &["auto", "code", "vscode", "cursor", "idea", "git", "open"]
    }

    fn history_subcommands() -> &'static [&'static str] {
        &[
            "full",
            "user",
            "assistant",
            "tool",
            "system",
            "grep",
            "rewind",
            "export",
            "copy",
            "last",
            "replay",
            "help",
            "3",
            "6",
            "10",
            "20",
        ]
    }

    fn history_rewind_targets() -> &'static [&'static str] {
        &["last", "latest", "grep"]
    }

    /// Session-id candidates for `/history <session> ...` (best-effort).
    /// Lists persisted session databases under the sessions root derived
    /// from the configured history file; an unreadable root yields no
    /// candidates instead of failing completion. Results are capped so a
    /// large session directory never floods the candidate list.
    fn history_session_id_candidates(token: &str) -> Vec<CompletionCandidate> {
        let configured = crate::commonw::configw::get_all_config()
            .get_opt("history_file")
            .unwrap_or_else(|| "~/.history_file.sqlite".to_string());
        let history_file =
            std::path::PathBuf::from(crate::commonw::utils::expanduser(&configured).as_ref());
        let parent = history_file.parent();
        let stem = history_file.file_stem().and_then(|stem| stem.to_str());
        let (Some(parent), Some(stem)) = (parent, stem) else {
            return Vec::new();
        };
        let root = parent.join(format!("{stem}.sessions"));
        let Ok(entries) = std::fs::read_dir(&root) else {
            return Vec::new();
        };
        let mut ids = entries
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let name = entry.file_name().to_str()?.to_string();
                name.strip_suffix(".sqlite").map(str::to_string)
            })
            .filter(|id| id.starts_with(token))
            .collect::<Vec<_>>();
        ids.sort();
        ids.truncate(50);
        ids.into_iter()
            .map(|id| CompletionCandidate {
                display: format!("{id} · session"),
                replacement: id,
            })
            .collect()
    }

    /// Subcommand literals of `/skills` / `/skill`.
    fn skills_subcommands() -> &'static [&'static str] {
        &["list", "current", "use", "pin", "unpin", "help"]
    }

    /// Subcommand literals of `/theme` / `:theme` (theme names complete
    /// alongside these; the literals live with the command implementation).
    fn theme_subcommands() -> &'static [&'static str] {
        crate::ai::driver::commands::theme::THEME_SUBCOMMANDS
    }

    fn skill_candidates_from_manifests(
        manifests: &[crate::ai::skills::SkillManifest],
    ) -> Vec<CompletionCandidate> {
        manifests
            .iter()
            .map(|skill| {
                let display = if skill.description.trim().is_empty() {
                    skill.name.clone()
                } else {
                    format!("{} · {}", skill.name, skill.description.trim())
                };
                CompletionCandidate {
                    display,
                    replacement: skill.name.clone(),
                }
            })
            .collect()
    }

    /// Name candidates of all loaded skills (with display).
    fn skill_name_candidates() -> Vec<CompletionCandidate> {
        if let Ok(guard) = SKILL_NAME_CANDIDATES.read()
            && let Some(candidates) = guard.as_ref()
        {
            return candidates.clone();
        }

        // Non-interactive calls and unit tests without a runtime snapshot keep the original behavior.
        Self::skill_candidates_from_manifests(&crate::ai::skills::load_all_skills())
    }

    pub(in crate::ai) fn complete_for_line(
        line: &str,
        pos: usize,
    ) -> (usize, Vec<CompletionCandidate>) {
        // `pos` is a byte-offset cursor position that may land inside a multi-byte UTF-8 character (e.g. Chinese),
        // where a direct `&line[..pos]` slice panics. Align down to the nearest character boundary.
        let mut pos = pos.min(line.len());
        while pos > 0 && !line.is_char_boundary(pos) {
            pos -= 1;
        }
        let before = &line[..pos];
        if let Some(completion) = Self::complete_distill_session(line, pos) {
            return completion;
        }
        if let Some((start, prefix)) =
            crate::ai::history::reply_reference::completion_prefix(before)
        {
            let candidates = REPLY_CANDIDATES
                .read()
                .map(|guard| {
                    guard
                        .iter()
                        .filter(|(id, _)| format!("m{id}").starts_with(prefix))
                        .map(|(id, preview)| CompletionCandidate {
                            display: format!("m{id} · {preview}"),
                            replacement: format!("@reply:m{id}"),
                        })
                        .collect()
                })
                .unwrap_or_default();
            return (start, candidates);
        }
        // `@skills` / `@skill[:prefix]` trigger skill completion and must be handled before plain `@file` completion,
        // otherwise `complete_file_reference` would treat `@skills` as a file-path fragment.
        if let Some((token_start, candidates)) = complete_skill_reference(before) {
            return (token_start, candidates);
        }
        if let Some((token_start, candidates)) = Self::complete_file_reference(before) {
            return (token_start, candidates);
        }
        let token_start = before
            .rfind(char::is_whitespace)
            .map(|idx| idx + 1)
            .unwrap_or(0);
        let token = &before[token_start..];
        // Multi-line sends (`/task <goal>` plus a `/skills ...` line) complete
        // per line: the command context is the current line's first token, not
        // the buffer's, so every line after the first behaves like a fresh one.
        let line_start = before.rfind('\n').map(|idx| idx + 1).unwrap_or(0);
        if token.is_empty() && token_start == line_start && !before[line_start..].is_empty() {
            return (pos, Vec::new());
        }

        if token_start == line_start && Self::is_model_command(token) {
            return (token_start, Self::model_command_candidates(token));
        }

        let candidates = if token_start == line_start {
            // Prefix-match with Tries: "/" / ":" go through the command Trie, "--" / "-" through the option Trie;
            // sort the results for determinism (HashMap iteration order is unordered). Client-registered
            // words (see EXTRA_COMMAND_WORDS) join the command branch and are deduped against the trie.
            if token.starts_with('/') || token.starts_with(':') {
                let mut words = COMMANDS_TRIE.words_with_prefix(token);
                words.extend(Self::extra_command_words_with_prefix(token));
                words.sort();
                words.dedup();
                Self::plain_candidates(words)
            } else if token.starts_with('-') {
                let mut words = FLAGS_TRIE.words_with_prefix(token);
                words.sort();
                Self::plain_candidates(words)
            } else {
                Vec::new()
            }
        } else {
            let mut words = before[line_start..token_start].split_whitespace();
            let Some(first) = words.next() else {
                return (token_start, Vec::new());
            };
            if Self::is_model_command(first) {
                // Deeper completions exist beyond the second token (currently only `/model effort <level>`).
                // Here we check "how many non-empty tokens already follow `/model`".
                let second = words.next();
                match second {
                    None => {
                        // Second token: model names (with current pinned on top) + `/model` subcommand literals.
                        // Model names use smart matching (prefix > name+platform two-segment > fuzzy subsequence score),
                        // so `deep-v` also completes to `deepseek-v4-flash-volcano`.
                        let mut matched: Vec<(u8, CompletionCandidate)> =
                            Self::model_name_candidates()
                                .into_iter()
                                .filter_map(|candidate| {
                                    let model = crate::ai::model_names::find_by_identifier(
                                        &candidate.replacement,
                                    )?;
                                    Self::model_token_match_rank(token, model)
                                        .map(|rank| (rank, candidate))
                                })
                                .collect();
                        matched.sort_by_key(|(rank, _)| *rank);
                        let mut merged: Vec<CompletionCandidate> = matched
                            .into_iter()
                            .map(|(_, candidate)| candidate)
                            .collect();
                        merged.extend(
                            Self::model_subcommands()
                                .iter()
                                .filter(|candidate| candidate.starts_with(token))
                                .map(|candidate| CompletionCandidate {
                                    display: format!("{} · subcommand", candidate),
                                    replacement: (*candidate).to_string(),
                                }),
                        );
                        merged
                    }
                    Some("effort") => {
                        // `/model effort <TAB>` -> list the level literals.
                        Self::plain_candidates(
                            Self::model_effort_levels()
                                .iter()
                                .filter(|candidate| candidate.starts_with(token))
                                .map(|candidate| (*candidate).to_string()),
                        )
                    }
                    _ => Vec::new(),
                }
            } else if matches!(first, "/proxy" | ":proxy") {
                let registry = crate::ai::tools::task_tools::backends::backend_registry();
                let proxy_backend = |name| {
                    registry
                        .canonical_id(name)
                        .filter(|backend| Self::subagent_backend_available(*backend))
                        .filter(|backend| backend.resolve().descriptor().supports_proxy)
                };
                match (
                    Self::has_extra_command_word(first),
                    words.next(),
                    words.next(),
                ) {
                    (true, None, None) => {
                        if let Some(backend) = proxy_backend(token) {
                            Self::complete_backend_with_model(token, backend)
                        } else {
                            let names = registry
                                .descriptors()
                                .filter(|descriptor| {
                                    descriptor.supports_proxy
                                        && Self::subagent_backend_available(descriptor.id)
                                })
                                .map(|descriptor| descriptor.id.as_str());
                            Self::plain_candidates(
                                std::iter::once("off")
                                    .chain(names)
                                    .filter(|candidate| candidate.starts_with(token))
                                    .map(str::to_string),
                            )
                        }
                    }
                    (true, Some(name), None) => proxy_backend(name)
                        .map(|backend| Self::backend_model_candidates(backend, token))
                        .unwrap_or_default(),
                    _ => Vec::new(),
                }
            } else if matches!(first, "/use" | ":use" | "/subagent" | ":subagent") {
                let registry = crate::ai::tools::task_tools::backends::backend_registry();
                let use_backend = |name| {
                    registry
                        .use_id(name)
                        .filter(|backend| Self::subagent_backend_available(*backend))
                };
                let model_only = matches!(first, "/subagent" | ":subagent");
                match words.next() {
                    None if model_only && token.starts_with('-') => {
                        Self::subagent_model_flag_candidates(token)
                    }
                    Some("--model") if model_only && words.next().is_none() => {
                        Self::backend_model_candidates(CURRENT_SUBAGENT_BACKEND.get(), token)
                    }
                    None if use_backend(token).is_some_and(|backend| {
                        backend.resolve().descriptor().supports_model_pick
                    }) =>
                    {
                        Self::complete_backend_with_model(token, use_backend(token).unwrap())
                    }
                    // A backend without a model pick is a complete command word,
                    // so offer the trailing space. Re-offering the same token
                    // would make Tab look unresponsive.
                    None if use_backend(token).is_some() => {
                        vec![CompletionCandidate {
                            display: token.to_string(),
                            replacement: format!("{token} "),
                        }]
                    }
                    None => Self::plain_candidates(
                        registry
                            .use_names()
                            .into_iter()
                            .filter(|name| name.starts_with(token) && use_backend(name).is_some())
                            .map(str::to_owned),
                    ),
                    Some(name) => {
                        let backend = use_backend(name)
                            .filter(|backend| backend.resolve().descriptor().supports_model_pick);
                        match (backend, words.next(), words.next()) {
                            (Some(_), None, None) if token.starts_with('-') => {
                                Self::subagent_model_flag_candidates(token)
                            }
                            (Some(backend), None | Some("--model"), None) => {
                                Self::backend_model_candidates(backend, token)
                            }
                            _ => Vec::new(),
                        }
                    }
                }
            } else if matches!(first, "/agent" | ":agent" | "/agents" | ":agents") {
                match words.next() {
                    None => {
                        let mut candidates = Self::agent_name_candidates(token);
                        candidates.extend(Self::plain_candidates(
                            Self::agent_subcommands()
                                .iter()
                                .filter(|c| c.starts_with(token))
                                .map(|c| c.to_string()),
                        ));
                        candidates
                    }
                    Some("use") if words.next().is_none() => Self::agent_name_candidates(token),
                    _ => Vec::new(),
                }
            } else if matches!(first, "/plugin" | ":plugin") {
                match words.next() {
                    // `/plugin <TAB>`: subcommand literals.
                    None => Self::plain_candidates(
                        Self::plugin_subcommands()
                            .iter()
                            .filter(|sub| sub.starts_with(token))
                            .map(|sub| (*sub).to_string()),
                    ),
                    // `/plugin remove|enable|disable|info <TAB>`: installed plugin names.
                    Some(sub)
                        if matches!(
                            sub,
                            "remove" | "uninstall" | "enable" | "disable" | "info"
                        ) && words.next().is_none() =>
                    {
                        Self::plugin_name_candidates(token)
                    }
                    // `/plugin update <TAB>`: `all` or an installed plugin name.
                    Some("update") if words.next().is_none() => {
                        let mut candidates = Self::plain_candidates(
                            std::iter::once("all")
                                .filter(|value| value.starts_with(token))
                                .map(str::to_string),
                        );
                        candidates.extend(Self::plugin_name_candidates(token));
                        candidates
                    }
                    _ => Vec::new(),
                }
            } else if matches!(first, "/cd" | ":cd") {
                match words.next() {
                    // `-` (go back to the previous directory) is a literal, not a path.
                    None if token == "-" => Vec::new(),
                    None => complete_cd_fragment(token),
                    Some(_) => Vec::new(),
                }
            } else if matches!(first, "/dirs" | ":dirs") {
                match words.next() {
                    None => Self::plain_candidates(
                        ["add", "del", "ls"]
                            .into_iter()
                            .filter(|sub| sub.starts_with(token))
                            .map(str::to_string),
                    ),
                    Some("add") if words.next().is_none() => complete_cd_fragment(token),
                    _ => Vec::new(),
                }
            } else if matches!(first, "/resume") {
                // Serve-chat only: the local REPL has no `/resume` command, and
                // its cache stays empty, so this branch is a no-op there.
                if words.next().is_none() {
                    Self::serve_session_candidates(token)
                } else {
                    Vec::new()
                }
            } else if matches!(first, "/changes" | ":changes" | "/diff" | ":diff") {
                match words.next() {
                    None => {
                        // `/changes --open=<prefix>` glued form: complete the editor name and backfill the whole prefix;
                        // otherwise prefix-filter on the subcommand literals.
                        if let Some(prefix) = token.strip_prefix("--open=") {
                            let mut candidates = Self::plain_candidates(
                                Self::changes_open_editors()
                                    .iter()
                                    .filter(|c| c.starts_with(prefix))
                                    .map(|c| c.to_string()),
                            );
                            for c in &mut candidates {
                                c.replacement = format!("--open={}", c.replacement);
                                c.display = format!("--open={}", c.display);
                            }
                            candidates
                        } else {
                            Self::plain_candidates(
                                Self::changes_subcommands()
                                    .iter()
                                    .filter(|c| c.starts_with(token))
                                    .map(|c| c.to_string()),
                            )
                        }
                    }
                    Some("--open") | Some("open") if words.next().is_none() => {
                        Self::plain_candidates(
                            Self::changes_open_editors()
                                .iter()
                                .filter(|c| c.starts_with(token))
                                .map(|c| c.to_string()),
                        )
                    }
                    _ => Vec::new(),
                }
            } else if matches!(first, "/theme" | ":theme") {
                match words.next() {
                    None => {
                        // Theme names (built-ins; user `~/.config/.../themes/*.json`
                        // names appear via `/theme list`) complete alongside the
                        // subcommand literals.
                        let mut candidates = Self::plain_candidates(
                            crate::ai::theme::BUILTIN_THEME_NAMES
                                .iter()
                                .filter(|name| name.starts_with(token))
                                .map(|name| (*name).to_string()),
                        );
                        candidates.extend(Self::plain_candidates(
                            Self::theme_subcommands()
                                .iter()
                                .filter(|sub| sub.starts_with(token))
                                .map(|sub| (*sub).to_string()),
                        ));
                        candidates
                    }
                    _ => Vec::new(),
                }
            } else if matches!(first, "/history" | ":history") {
                let second = words.next();
                let third = words.next();
                match (second, third) {
                    // `/history <TAB>`: subcommands plus session ids, so a stored
                    // session can be picked without leaving the line.
                    (None, _) => {
                        let mut candidates = Self::plain_candidates(
                            Self::history_subcommands()
                                .iter()
                                .filter(|c| c.starts_with(token))
                                .map(|c| c.to_string()),
                        );
                        candidates.extend(Self::history_session_id_candidates(token));
                        candidates
                    }
                    // `/history rewind <TAB>`: complete only the local rewind
                    // target grammar. Cross-session forms remain read-only and
                    // fall through to no candidates below.
                    (Some("rewind"), None) => Self::plain_candidates(
                        Self::history_rewind_targets()
                            .iter()
                            .filter(|c| c.starts_with(token))
                            .map(|c| c.to_string()),
                    ),
                    // `/history <session> <TAB>`: complete the second-position
                    // display verbs (`last`, `replay`, filters, `grep`, ...).
                    // `rewind` is intentionally omitted: cross-session history
                    // is read-only and the parser rejects it.
                    (Some(_), None) => Self::plain_candidates(
                        Self::history_subcommands()
                            .iter()
                            .filter(|c| **c != "rewind")
                            .filter(|c| c.starts_with(token))
                            .map(|c| c.to_string()),
                    ),
                    (Some(_), Some(_)) => Vec::new(),
                }
            } else if matches!(first, "/git" | ":git") {
                match words.next() {
                    // `/git <TAB>`: subcommand literals.
                    None => Self::plain_candidates(
                        Self::checkpoint_subcommands()
                            .iter()
                            .filter(|c| c.starts_with(token))
                            .map(|c| c.to_string()),
                    ),
                    Some(sub) if matches!(sub, "save" | "commit" | "s") => {
                        // `/git commit [name] [-m <message>]...`: `-m`
                        // repeats for paragraphs, so flags stay available
                        // after a finished message. Only the message-value
                        // slot itself and an unterminated quoted message
                        // suppress candidates.
                        let rest: Vec<&str> = words.collect();
                        let mut expect_value = false;
                        let mut message_seen = false;
                        for arg in &rest {
                            if matches!(*arg, "-m" | "--message") {
                                expect_value = true;
                                message_seen = true;
                            } else if arg.starts_with("--message=") {
                                expect_value = false;
                                message_seen = true;
                            } else {
                                expect_value = false;
                            }
                        }
                        if expect_value
                            || (message_seen && Self::has_open_quote(&before[line_start..]))
                        {
                            Vec::new()
                        } else {
                            Self::plain_candidates(
                                ["-m", "--message"]
                                    .into_iter()
                                    .filter(|candidate| candidate.starts_with(token))
                                    .map(str::to_string),
                            )
                        }
                    }
                    Some(sub) if matches!(sub, "checkout" | "co") => Self::navigation_candidates(
                        Self::args_after_subcommand(&before[line_start..token_start], sub),
                        token,
                        "-b",
                        "create and checkout a new branch",
                        Self::checkpoint_revision_candidates(token),
                        false,
                    ),
                    Some("switch") => Self::navigation_candidates(
                        Self::args_after_subcommand(&before[line_start..token_start], "switch"),
                        token,
                        "-c",
                        "create and switch to a new branch",
                        Self::checkpoint_branch_candidates(token),
                        true,
                    ),
                    Some("branch") => match words.next() {
                        None => Self::plain_candidates(
                            ["--delete", "-b"]
                                .into_iter()
                                .filter(|candidate| candidate.starts_with(token))
                                .map(str::to_string),
                        ),
                        Some("-b" | "-c" | "--create") if words.next().is_none() => Vec::new(),
                        Some("-b" | "-c" | "--create") => {
                            Self::checkpoint_revision_candidates(token)
                        }
                        Some("-d" | "--delete" | "delete") if words.next().is_none() => {
                            Self::checkpoint_branch_candidates(token)
                        }
                        _ => Vec::new(),
                    },
                    // `/git delete <TAB>`: names only (`delete` rejects
                    // pointer aliases).
                    Some(sub)
                        if matches!(sub, "delete" | "del" | "rm") && words.next().is_none() =>
                    {
                        Self::checkpoint_name_candidates(token, false)
                    }
                    _ => Vec::new(),
                }
            } else if matches!(first, "/sessions" | ":sessions" | "/ss" | ":ss") {
                match words.next() {
                    // `/sessions <TAB>`: canonical subcommands.
                    None => Self::session_subcommand_candidates(token),
                    // `/sessions <sub> <TAB>`: the export/import family resolves a
                    // session or reads a zip, so complete their arguments; tokens
                    // past the first argument of other subcommands keep the plain
                    // subcommand list.
                    Some(sub) => {
                        let arg_index = words.count();
                        Self::session_argument_candidates(sub, arg_index, token)
                    }
                }
            } else if matches!(first, "/export" | ":export") {
                match (words.next(), words.next()) {
                    (None, _) => {
                        let mut candidates = Self::session_argument_candidates("export", 0, token);
                        candidates.extend(distill_zip_candidates(token).into_iter().filter(
                            |candidate| {
                                candidate.display.ends_with('/')
                                    || is_top_level_export_output_path(&candidate.display)
                            },
                        ));
                        candidates
                    }
                    (Some(selector), None) if !is_top_level_export_output_path(selector) => {
                        Self::session_argument_candidates("export", 1, token)
                    }
                    _ => Vec::new(),
                }
            } else if matches!(first, "/import" | ":import") {
                Self::session_argument_candidates("import", words.count(), token)
            } else if matches!(first, "/export-md" | ":export-md") {
                if words.next().is_none() {
                    Self::output_path_candidates(token)
                } else {
                    Vec::new()
                }
            } else if matches!(first, "/archive" | ":archive") {
                // Top-level toggle: the first argument is a session selector
                // (`current`/`last`/id); anything past it has nothing to offer.
                if words.next().is_none() {
                    Self::session_selector_candidates(token)
                } else {
                    Vec::new()
                }
            } else {
                let sources: &[&str] = match first {
                    "/skills" | ":skills" | "/skill" | ":skill" => {
                        // Argument tokens already typed (before the cursor, excluding the command itself) — for multi-skill
                        // completion exclude already-picked names so `/skills a <TAB>` can pick the next one.
                        let consumed: Vec<&str> = before[line_start..token_start]
                            .split_whitespace()
                            .skip(1)
                            .collect();
                        let mut matched: Vec<(u8, CompletionCandidate)> = Vec::new();
                        if consumed.is_empty() {
                            // First argument position: subcommand literals join the hints too (`/skills us<TAB>` → use)
                            for sub in Self::skills_subcommands() {
                                if sub.starts_with(token) {
                                    matched.push((
                                        0,
                                        CompletionCandidate {
                                            display: format!("{sub} · subcommand"),
                                            replacement: sub.to_string(),
                                        },
                                    ));
                                }
                            }
                        }
                        for c in Self::skill_name_candidates() {
                            if consumed
                                .iter()
                                .any(|t| t.eq_ignore_ascii_case(&c.replacement))
                            {
                                continue;
                            }
                            if let Some(rank) = Self::name_token_match_rank(token, &c.replacement) {
                                matched.push((rank, c));
                            }
                        }
                        // Stable sort: at equal rank keep subcommands first and skills in manifest order.
                        matched.sort_by_key(|(rank, _)| *rank);
                        let candidates: Vec<CompletionCandidate> = matched
                            .into_iter()
                            .map(|(_, candidate)| candidate)
                            .collect();
                        return (token_start, candidates);
                    }
                    "/personas" | ":personas" => Self::persona_subcommands(),
                    "/usage" | ":usage" => Self::usage_subcommands(),
                    "/help" | ":help" => Self::help_topics(),
                    "/audit" | ":audit" => match words.next() {
                        None => Self::audit_subcommands(),
                        Some("--deep") if words.next().is_none() => &["--fast", "-f"],
                        _ => &[],
                    },
                    "/model" | ":model" => Self::model_subcommands(),
                    // `/effort <TAB>` -> reasoning-effort levels (same set as `/model effort <level>`).
                    "/effort" | ":effort" => Self::model_effort_levels(),
                    "/discuss" | ":discuss" | "/task" | ":task" => Self::discuss_task_subcommands(),
                    _ => &[],
                };
                Self::plain_candidates(
                    sources
                        .iter()
                        .filter(|c| c.starts_with(token))
                        .map(|c| c.to_string()),
                )
            }
        };

        (token_start, candidates)
    }

    fn complete_distill_session(
        line: &str,
        pos: usize,
    ) -> Option<(usize, Vec<CompletionCandidate>)> {
        let before = &line[..pos];
        let command = before.split_whitespace().next()?;
        if !matches!(command, "/distill-session" | ":distill-session")
            || before.trim_start() == command
        {
            return None;
        }
        let Some((words, token_start, token, open_quote)) = distill_completion_words(before) else {
            return Some((pos, Vec::new()));
        };
        // Both editors replace only the prefix up to the cursor, not a token's suffix.
        if pos < line.len()
            && (open_quote
                || line[pos..]
                    .chars()
                    .next()
                    .is_some_and(|ch| !ch.is_whitespace()))
        {
            return Some((token_start, Vec::new()));
        }

        let mut source_seen = false;
        let mut options_ended = false;
        let mut limit_value = false;
        let mut limit_seen = false;
        let mut dry_run_seen = false;
        for word in words.iter().skip(1) {
            if limit_value {
                limit_value = false;
            } else if !options_ended && word == "--" {
                options_ended = true;
            } else if !options_ended && word == "--limit" {
                limit_seen = true;
                limit_value = true;
            } else if !options_ended && word.starts_with("--limit=") {
                limit_seen = true;
            } else if !options_ended && word == "--dry-run" {
                dry_run_seen = true;
            } else if !options_ended && word.starts_with('-') {
                return Some((token_start, Vec::new()));
            } else if source_seen {
                return Some((token_start, Vec::new()));
            } else {
                source_seen = true;
            }
        }
        if limit_value || (!options_ended && token.starts_with("--limit=")) {
            return Some((token_start, Vec::new()));
        }
        let mut candidates = Vec::new();
        if !options_ended && (token.is_empty() || token.starts_with('-')) {
            candidates.extend(Self::plain_candidates(
                crate::ai::driver::commands::distill_session::FLAGS
                    .iter()
                    .copied()
                    .chain(std::iter::once("--"))
                    .filter(|flag| {
                        flag.starts_with(&token)
                            && !(limit_seen && *flag == "--limit")
                            && !(dry_run_seen && *flag == "--dry-run")
                    })
                    .map(str::to_string),
            ));
        }
        if !source_seen && (options_ended || !token.starts_with('-')) {
            candidates.extend(Self::history_session_id_candidates(&token));
            candidates.extend(distill_zip_candidates(&token));
        }
        Some((token_start, candidates))
    }

    fn complete_file_reference(before: &str) -> Option<(usize, Vec<CompletionCandidate>)> {
        let (token_start, raw_token, quote) = find_file_reference_token(before)?;
        let fragment = raw_token.strip_prefix('@')?;
        let fragment = if let Some(quote) = quote {
            fragment.strip_prefix(quote)?
        } else {
            fragment
        };
        let candidates = Self::plain_candidates(complete_path_fragment(fragment, quote));
        Some((token_start, candidates))
    }
}

/// Decode complete arguments and the current partial token without executing shell syntax.
/// The quote/escape rules match the interactive command, but an open quote is allowed.
fn distill_completion_words(before: &str) -> Option<(Vec<String>, usize, String, bool)> {
    let mut words = Vec::new();
    let mut token = String::new();
    let mut token_start = before.len();
    let mut started = false;
    let mut quote = None;
    let mut chars = before.char_indices();
    while let Some((index, ch)) = chars.next() {
        if quote.is_none() && ch.is_whitespace() {
            if started {
                words.push(std::mem::take(&mut token));
                started = false;
            }
            token_start = index + ch.len_utf8();
            continue;
        }
        if !started {
            token_start = index;
            started = true;
        }
        match (quote, ch) {
            (Some(q), c) if q == c => quote = None,
            (None, '\'' | '"') => quote = Some(ch),
            (Some('\''), _) => token.push(ch),
            (_, '\\') => {
                let (_, next) = chars.next()?;
                if quote.is_some() && !matches!(next, '"' | '\\') {
                    token.push('\\');
                }
                token.push(next);
            }
            _ => token.push(ch),
        }
    }
    Some((words, token_start, token, quote.is_some()))
}

fn distill_zip_candidates(fragment: &str) -> Vec<CompletionCandidate> {
    let (dir_part, prefix) = split_fragment(fragment);
    let path = PathBuf::from(expanduser(dir_part).to_string());
    let base = if path.is_absolute() {
        path
    } else {
        let Ok(cwd) = crate::ai::driver::runtime_ctx::effective_cwd() else {
            return Vec::new();
        };
        cwd.join(path)
    };
    let Ok(entries) = fs::read_dir(base) else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !name.starts_with(prefix)
            || (name.starts_with('.') && !prefix.starts_with('.'))
            || name.chars().any(char::is_control)
        {
            continue;
        }
        let is_dir = entry.path().is_dir();
        if !is_dir && !(name.to_ascii_lowercase().ends_with(".zip") && entry.path().is_file()) {
            continue;
        }
        let mut display = format!("{dir_part}{name}");
        if is_dir {
            display.push('/');
        }
        // A leading dash must remain a source argument even before the option terminator.
        if display.starts_with('-') {
            display.insert_str(0, "./");
        }
        paths.push((!is_dir, display));
    }
    paths.sort();
    paths.truncate(50);
    paths
        .into_iter()
        .map(|(_, display)| {
            let replacement = if display
                .chars()
                .any(|ch| ch.is_whitespace() || matches!(ch, '\'' | '"' | '\\'))
            {
                format!("\"{}\"", display.replace('\\', "\\\\").replace('"', "\\\""))
            } else {
                display.clone()
            };
            CompletionCandidate {
                display,
                replacement,
            }
        })
        .collect()
}

/// Skill completion. Trigger and filtering rules (`<filter>` case-insensitive):
/// - `@ski` / `@skil` / `@skill` / `@skills` (a prefix of "skills", ≥3 chars): list all skills;
/// - `@skill<filter>` / `@skills<filter>`: after the keyword, keep typing letters to filter by name,
///   e.g. `@skillhum` → matches skills starting with `hum`;
/// - `@skill:<filter>` / `@skills:<filter>`: the colon-equivalent form (the canonical form inserted when a completion is picked).
///
/// Matching uses [`CommandCompleter::name_token_match_rank`] smart matching (exact prefix > graded fuzzy subsequence),
/// e.g. `@skills:own` → `audit_own_changes`. Once picked the line becomes `@skills:<name>`,
/// and the skill is force-injected for this turn. Returns `(token_start, candidates)` where token_start is the byte offset of `@`.
fn complete_skill_reference(before: &str) -> Option<(usize, Vec<CompletionCandidate>)> {
    let (token_start, token) = find_skill_reference_token(before)?;
    let rest = token.strip_prefix('@')?;
    let filters = skill_token_filters(rest)?;

    let skills = CommandCompleter::skill_name_candidates();

    // Smart-match each filter independently and union the multiple splits (any hit is kept).
    // An empty filter (still typing `@skill`/`@skills`) matches everything with an empty prefix, equivalent to "list all".
    let mut candidates = Vec::new();
    for skill in &skills {
        if !filters.iter().any(|filter| {
            CommandCompleter::name_token_match_rank(filter, &skill.replacement).is_some()
        }) {
            continue;
        }
        candidates.push(CompletionCandidate {
            display: skill.display.clone(),
            replacement: format!("@skills:{}", skill.replacement),
        });
    }
    Some((token_start, candidates))
}

/// Parse what follows `@`, decide whether it is a skill reference, and return all possible filter prefixes (lowercased).
/// `None` means it is not a skill reference token; an empty string inside the returned Vec means "list all".
///
/// Colon-less forms like `@skillsec` are ambiguous to split against the `skill`/`skills` keyword, so both
/// interpretations (e.g. `["ec", "sec"]`) are returned for a union, avoiding missing candidates the user wants.
pub(in crate::ai::prompt) fn skill_token_filters(rest: &str) -> Option<Vec<String>> {
    const MIN_TRIGGER_LEN: usize = 3;
    // Colon form: `<keyword>:<filter>`, where keyword must be a non-empty prefix of "skills" (≥3 chars).
    if let Some((keyword, filter)) = rest.split_once(':') {
        let keyword_lower = keyword.to_ascii_lowercase();
        if keyword_lower.len() >= MIN_TRIGGER_LEN && "skills".starts_with(&keyword_lower) {
            return Some(vec![filter.to_ascii_lowercase()]);
        }
        return None;
    }

    let rest_lower = rest.to_ascii_lowercase();
    // Still typing the keyword (`ski`/`skil`/`skill`/`skills`) ⇒ list all.
    if rest_lower.len() >= MIN_TRIGGER_LEN && "skills".starts_with(&rest_lower) {
        return Some(vec![String::new()]);
    }

    // Keyword fully typed; the letters after it are the filter prefix. Collect both splits and take their union.
    let mut filters = Vec::new();
    if let Some(filter) = rest_lower.strip_prefix("skills") {
        filters.push(filter.to_string());
    }
    if let Some(filter) = rest_lower.strip_prefix("skill") {
        filters.push(filter.to_string());
    }
    if filters.is_empty() {
        None
    } else {
        Some(filters)
    }
}

/// Locate the skill-reference token at end of line using the same boundary
/// rules as `@file`: line start, whitespace, an opening bracket, or a quote.
/// No whitespace is allowed inside the token, and its suffix must be
/// recognized by [`skill_token_filters`].
fn find_skill_reference_token(before: &str) -> Option<(usize, &str)> {
    let mut last_at = None;
    for (idx, ch) in before.char_indices() {
        if ch == '@' {
            last_at = Some(idx);
        }
    }
    let at_index = last_at?;
    let prev = before[..at_index].chars().next_back();
    if prev.is_some_and(|ch| !(ch.is_whitespace() || matches!(ch, '(' | '[' | '{' | '"' | '\''))) {
        return None;
    }
    let token = &before[at_index..];
    if token.chars().skip(1).any(char::is_whitespace) {
        return None;
    }
    skill_token_filters(&token[1..])?;
    Some((at_index, token))
}

fn find_file_reference_token(before: &str) -> Option<(usize, &str, Option<char>)> {
    let mut last_at = None;
    for (idx, ch) in before.char_indices() {
        if ch == '@' {
            last_at = Some(idx);
        }
    }
    let at_index = last_at?;
    let prev = before[..at_index].chars().next_back();
    if prev.is_some_and(|ch| !(ch.is_whitespace() || matches!(ch, '(' | '[' | '{' | '"' | '\''))) {
        return None;
    }

    let token = &before[at_index..];
    if token.len() <= 1 {
        return Some((at_index, token, None));
    }

    let mut chars = token.chars();
    let _ = chars.next();
    let next = chars.next()?;
    if next == '"' || next == '\'' {
        let closing_count = token[2..].chars().filter(|ch| *ch == next).count();
        if closing_count > 0 {
            return None;
        }
        return Some((at_index, token, Some(next)));
    }

    if token.chars().skip(1).any(char::is_whitespace) {
        return None;
    }
    Some((at_index, token, None))
}

fn complete_path_fragment(fragment: &str, quote: Option<char>) -> Vec<String> {
    let (dir_part, file_prefix) = split_fragment(fragment);
    let base_dir = resolve_completion_base_dir(dir_part);
    let Ok(entries) = fs::read_dir(&base_dir) else {
        return relative_navigation_candidates(fragment, quote);
    };

    let show_hidden = file_prefix.starts_with('.');
    let mut matches: Vec<FileCompletionCandidate> = relative_navigation_candidates(fragment, quote)
        .into_iter()
        .map(|replacement| FileCompletionCandidate::synthetic(replacement))
        .collect();

    for entry in entries.flatten() {
        let path = entry.path();
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !name.starts_with(file_prefix) {
            continue;
        }
        let is_hidden = name.starts_with('.');
        if !show_hidden && is_hidden {
            continue;
        }

        let is_dir = path.is_dir();
        let mut replacement_path = String::new();
        replacement_path.push_str(dir_part);
        replacement_path.push_str(name);
        if is_dir {
            replacement_path.push('/');
        }
        matches.push(FileCompletionCandidate::path(
            format_file_completion(&replacement_path, quote, is_dir),
            is_dir,
            is_hidden,
        ));
    }

    if let Some(toggle) = hidden_toggle_candidate(dir_part, file_prefix, quote, show_hidden) {
        matches.push(FileCompletionCandidate::synthetic(toggle));
    }

    matches.sort_by(compare_file_completion_candidates);
    matches.dedup_by(|left, right| left.replacement == right.replacement);
    matches
        .into_iter()
        .map(|candidate| candidate.replacement)
        .collect()
}

/// Directory-only completion for `/cd`/`:cd`, mirroring shell `cd`: lists the
/// directories under the fragment's base dir (files are excluded — `/cd` into a
/// file is a no-op), appends `/` to every directory, and expands `~`. No `@`
/// prefix and no quotes are added, because `/cd` takes its argument verbatim
/// (`driver/commands/cwd.rs`), so a quoted name would become part of the path.
fn complete_cd_fragment(fragment: &str) -> Vec<CompletionCandidate> {
    // Serve-chat: the session working directory lives on the remote server
    // (turn children run there), so Tab must list remote directories, never
    // this client's disk. The provider performs a blocking loopback fetch;
    // without a provider this is the local REPL and the disk path below runs.
    let remote = REMOTE_CD_CANDIDATES.with(|slot| {
        let borrow = slot.borrow();
        borrow.as_ref().map(|provider| provider(fragment))
    });
    if let Some(candidates) = remote {
        return candidates
            .into_iter()
            .map(|replacement| CompletionCandidate {
                display: replacement.clone(),
                replacement,
            })
            .collect();
    }
    cd_fragment_candidates(fragment)
        .into_iter()
        .map(|replacement| CompletionCandidate {
            display: replacement.clone(),
            replacement,
        })
        .collect()
}

/// Directory-only `/cd`/`:cd` candidates as ready-to-insert strings (see
/// [`complete_cd_fragment`] for the semantics). Uses the calling process's cwd;
/// callers with a session-specific cwd should use [`cd_fragment_candidates_from`].
pub(crate) fn cd_fragment_candidates(fragment: &str) -> Vec<String> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    cd_fragment_candidates_from(fragment, &cwd)
}

/// Same completion against an explicit working directory instead of this
/// process's cwd. Serve-chat uses it to complete `/cd` against the *session's*
/// cwd (stored server-side), which may differ from the daemon's own cwd.
pub(crate) fn cd_fragment_candidates_from(fragment: &str, cwd: &std::path::Path) -> Vec<String> {
    let (dir_part, file_prefix) = split_fragment(fragment);
    let base_dir = if dir_part.is_empty() {
        cwd.to_path_buf()
    } else {
        let expanded = expanduser(dir_part).to_string();
        let path = PathBuf::from(&expanded);
        if path.is_absolute() {
            path
        } else {
            cwd.join(path)
        }
    };
    let mut candidates = Vec::new();

    // `.`/`..` navigation entries, offered only while the fragment is empty or
    // a dot-prefix — the same trigger as `relative_navigation_candidates`.
    for nav in ["./", "../"] {
        if fragment.is_empty() || fragment == "." || fragment == ".." || nav.starts_with(fragment) {
            candidates.push(nav.to_string());
        }
    }

    let Ok(entries) = fs::read_dir(&base_dir) else {
        return candidates;
    };

    let show_hidden = file_prefix.starts_with('.');
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !name.starts_with(file_prefix) {
            continue;
        }
        let is_hidden = name.starts_with('.');
        if !show_hidden && is_hidden {
            continue;
        }
        // Directories only: `cd` into a file is invalid.
        if !entry.path().is_dir() {
            continue;
        }
        let mut replacement = String::new();
        replacement.push_str(dir_part);
        replacement.push_str(name);
        replacement.push('/');
        candidates.push(replacement);
    }

    // Hidden-toggle entry (typing `.` reveals hidden dirs), same trigger as
    // `hidden_toggle_candidate` but without the `@` prefix.
    if !show_hidden && (file_prefix.is_empty() || ".".starts_with(file_prefix)) {
        let toggle = if dir_part.is_empty() {
            "./.".to_string()
        } else {
            format!("{dir_part}.")
        };
        candidates.push(toggle);
    }

    // Navigation entries first, then case-insensitive name order (shell feel).
    let rank = |replacement: &str| {
        if replacement == "./" {
            0
        } else if replacement == "../" {
            1
        } else {
            2
        }
    };
    candidates.sort_by(|left, right| {
        rank(left)
            .cmp(&rank(right))
            .then_with(|| left.to_ascii_lowercase().cmp(&right.to_ascii_lowercase()))
            .then_with(|| left.cmp(right))
    });
    candidates.dedup();
    candidates
}

fn split_fragment(fragment: &str) -> (&str, &str) {
    if fragment.is_empty() {
        return ("", "");
    }
    if fragment.ends_with('/') {
        return (fragment, "");
    }
    if let Some(idx) = fragment.rfind('/') {
        return (&fragment[..idx + 1], &fragment[idx + 1..]);
    }
    ("", fragment)
}

fn resolve_completion_base_dir(dir_part: &str) -> PathBuf {
    if dir_part.is_empty() {
        return std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    }

    let expanded = expanduser(dir_part).to_string();
    let path = PathBuf::from(&expanded);
    if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

fn format_file_completion(path: &str, quote: Option<char>, is_dir: bool) -> String {
    let needs_quotes = quote.is_some() || path.contains(' ');
    if needs_quotes {
        let quote = quote.unwrap_or('"');
        if is_dir {
            format!("@{quote}{path}")
        } else {
            format!("@{quote}{path}{quote}")
        }
    } else {
        format!("@{path}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileCompletionCandidate {
    replacement: String,
    is_dir: bool,
    is_hidden: bool,
    is_synthetic: bool,
}

impl FileCompletionCandidate {
    fn path(replacement: String, is_dir: bool, is_hidden: bool) -> Self {
        Self {
            replacement,
            is_dir,
            is_hidden,
            is_synthetic: false,
        }
    }

    fn synthetic(replacement: String) -> Self {
        Self {
            replacement,
            is_dir: true,
            is_hidden: false,
            is_synthetic: true,
        }
    }
}

fn compare_file_completion_candidates(
    left: &FileCompletionCandidate,
    right: &FileCompletionCandidate,
) -> Ordering {
    file_completion_rank(left)
        .cmp(&file_completion_rank(right))
        .then_with(|| {
            left.replacement
                .to_ascii_lowercase()
                .cmp(&right.replacement.to_ascii_lowercase())
        })
        .then_with(|| left.replacement.cmp(&right.replacement))
}

fn file_completion_rank(candidate: &FileCompletionCandidate) -> (u8, u8, u8) {
    let nav_rank = match candidate.replacement.as_str() {
        "@./" | "@\"./" | "@'./" => 0,
        "@../" | "@\"../" | "@'../" => 1,
        s if s.ends_with("/.") || s.ends_with("/.\"") || s.ends_with("/.'") => 3,
        _ => 2,
    };
    let kind_rank = if candidate.is_dir { 0 } else { 1 };
    let hidden_rank = if candidate.is_hidden { 1 } else { 0 };
    (nav_rank, kind_rank, hidden_rank)
}

fn relative_navigation_candidates(fragment: &str, quote: Option<char>) -> Vec<String> {
    let mut candidates = Vec::new();
    for candidate in ["./", "../"] {
        if candidate.starts_with(fragment)
            || fragment.is_empty()
            || fragment == "."
            || fragment == ".."
        {
            candidates.push(format_file_completion(candidate, quote, true));
        }
    }
    candidates
}

fn hidden_toggle_candidate(
    dir_part: &str,
    file_prefix: &str,
    quote: Option<char>,
    show_hidden: bool,
) -> Option<String> {
    if show_hidden {
        return None;
    }
    let toggle_path = if dir_part.is_empty() {
        if file_prefix.is_empty() || ".".starts_with(file_prefix) {
            "./.".to_string()
        } else {
            return None;
        }
    } else if file_prefix.is_empty() || ".".starts_with(file_prefix) {
        format!("{dir_part}.")
    } else {
        return None;
    };

    Some(format_file_completion(&toggle_path, quote, true))
}

impl Helper for CommandCompleter {}
impl Hinter for CommandCompleter {
    type Hint = String;
}
impl Highlighter for CommandCompleter {}
impl Validator for CommandCompleter {}

impl Completer for CommandCompleter {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let (token_start, candidates) = Self::complete_for_line(line, pos);
        let candidates = candidates
            .into_iter()
            .map(|candidate| Pair {
                display: candidate.display,
                replacement: candidate.replacement,
            })
            .collect();
        Ok((token_start, candidates))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distill_completion_command_prefixes() {
        let history = DefaultHistory::new();
        for prefix in ["/dist", ":dist"] {
            let (start, candidates) = CommandCompleter
                .complete(prefix, prefix.len(), &Context::new(&history))
                .unwrap();
            assert_eq!(start, 0);
            let expected = format!("{}distill-session", &prefix[..1]);
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == expected)
            );
            assert!(CommandCompleter::top_level_commands().contains(&expected.as_str()));
        }
    }

    #[test]
    fn distill_completion_options_and_limit_positions() {
        for line in [
            "/distill-session --li",
            ":distill-session session --li",
            "/distill-session 'session name.zip' --li",
            "/distill-session\u{3000}--li",
        ] {
            let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert_eq!(&line[start..], "--li");
            assert_eq!(candidates.len(), 1, "{line}");
            assert_eq!(candidates[0].replacement, "--limit");
        }
        for line in [
            "/distill-session --limit ",
            "/distill-session --limit 1",
            ":distill-session session --limit ",
            "/distill-session --limit=",
            "/distill-session --limit=10",
            "/distill-session --dry-run --limit ",
            "/distill-session session another",
            "/distill-session session -- another",
        ] {
            assert!(
                CommandCompleter::complete_for_line(line, line.len())
                    .1
                    .is_empty(),
                "{line}"
            );
        }
        let line = "/distill-session --limit 10 session --dry-run --";
        let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
        let values: Vec<_> = candidates
            .iter()
            .map(|candidate| candidate.replacement.as_str())
            .collect();
        assert!(values.contains(&"--help"));
        assert!(values.contains(&"--"));
        assert!(!values.contains(&"--limit"));
        assert!(!values.contains(&"--dry-run"));
    }

    #[test]
    fn cd_completion_lists_only_directories_with_trailing_slash() {
        let tmp = std::env::temp_dir().join(format!("a-cd-complete-{}", std::process::id()));
        let _ = fs::create_dir_all(tmp.join("alpha"));
        let _ = fs::create_dir_all(tmp.join("beta"));
        fs::write(tmp.join("file.txt"), "").unwrap();

        // Prefix match on an absolute fragment: only the matching directory, with `/`.
        let frag = format!("{}/al", tmp.to_str().unwrap());
        let line = format!("/cd {frag}");
        let (start, candidates) = CommandCompleter::complete_for_line(&line, line.len());
        assert_eq!(&line[start..], frag);
        assert_eq!(candidates.len(), 1, "only the matching directory");
        assert_eq!(
            candidates[0].replacement,
            format!("{}/alpha/", tmp.to_str().unwrap())
        );

        // A file name must never be offered as a `/cd` target.
        let frag = format!("{}/f", tmp.to_str().unwrap());
        let line = format!("/cd {frag}");
        let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
        assert!(candidates.is_empty(), "files are not valid /cd targets");

        // Empty prefix inside an absolute dir: both directories listed, files never.
        let line = format!("/cd {}/", tmp.to_str().unwrap());
        let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
        let values: Vec<_> = candidates.iter().map(|c| c.replacement.as_str()).collect();
        assert!(
            values.iter().any(|v| v.ends_with("alpha/")),
            "alpha dir listed"
        );
        assert!(
            values.iter().any(|v| v.ends_with("beta/")),
            "beta dir listed"
        );
        assert!(
            values.iter().all(|v| !v.contains("file.txt")),
            "no files offered"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cd_completion_empty_fragment_offers_navigation_and_hidden_toggle() {
        for line in ["/cd ", ":cd "] {
            let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
            let values: Vec<_> = candidates.iter().map(|c| c.replacement.as_str()).collect();
            assert!(values.contains(&"./"), "{line}");
            assert!(values.contains(&"../"), "{line}");
            assert!(values.contains(&"./."), "{line} hidden toggle");
        }
    }

    #[test]
    fn cd_completion_rejects_dash_and_extra_args() {
        for line in ["/cd -", ":cd -"] {
            let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert!(
                candidates.is_empty(),
                "{line} (dash is a literal, not a path)"
            );
        }
        let line = "/cd a b";
        let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
        assert!(candidates.is_empty(), "extra args produce no candidates");
    }

    #[test]
    fn distill_completion_decodes_quotes_and_preserves_cursor_suffixes() {
        for (raw, expected) in [
            ("'archive name", "archive name"),
            ("\"archive name", "archive name"),
            ("archive\\ name", "archive name"),
            ("\"a\\\"b\\\\c.zip\"", "a\"b\\c.zip"),
            ("'a\\b.zip'", "a\\b.zip"),
            ("\"a\\b.zip\"", "a\\b.zip"),
            ("''", ""),
        ] {
            let line = format!("/distill-session {raw}");
            let (words, start, token, _) = distill_completion_words(&line).unwrap();
            assert_eq!(words, ["/distill-session"]);
            assert_eq!(start, "/distill-session ".len());
            assert_eq!(token, expected);
        }
        assert!(distill_completion_words("/distill-session archive\\").is_none());
        for (line, cursor) in [
            ("/distill-session --limit", "/distill-session --li".len()),
            (
                "/distill-session \"archive name.zip\"",
                "/distill-session \"archive".len(),
            ),
            (
                "/distill-session 'archive.zip'",
                "/distill-session 'archive.zip".len(),
            ),
            ("/distill-session 档案.zip", "/distill-session ".len() + 1),
        ] {
            assert!(
                CommandCompleter::complete_for_line(line, cursor)
                    .1
                    .is_empty(),
                "{line}"
            );
        }
        let line = "/distill-session --dr session";
        let cursor = "/distill-session --dr".len();
        let (start, candidates) = CommandCompleter::complete_for_line(line, cursor);
        assert_eq!(candidates.len(), 1);
        let completed = format!(
            "{}{}{}",
            &line[..start],
            candidates[0].replacement,
            &line[cursor..]
        );
        assert_eq!(completed, "/distill-session --dry-run session");
    }

    #[test]
    fn distill_completion_uses_configured_sessions_and_effective_cwd() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        struct Fixture {
            root: PathBuf,
            old_config: Option<std::ffi::OsString>,
        }
        impl Drop for Fixture {
            fn drop(&mut self) {
                unsafe {
                    match self.old_config.take() {
                        Some(path) => std::env::set_var("CONFIGW_PATH", path),
                        None => std::env::remove_var("CONFIGW_PATH"),
                    }
                }
                crate::commonw::configw::refresh();
                let _ = fs::remove_dir_all(&self.root);
            }
        }
        let fixture = Fixture {
            root: std::env::temp_dir().join(format!(
                "distill-completion-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            )),
            old_config: std::env::var_os("CONFIGW_PATH"),
        };
        let sessions = fixture.root.join("custom.sessions");
        fs::create_dir_all(&sessions).unwrap();
        fs::write(sessions.join("session-target.sqlite"), "").unwrap();
        fs::write(sessions.join("session-ignored.sqlite-wal"), "").unwrap();
        let config = fixture.root.join("config");
        fs::write(
            &config,
            format!(
                "history_file={}\n",
                fixture.root.join("custom.sqlite").display()
            ),
        )
        .unwrap();
        unsafe {
            std::env::set_var("CONFIGW_PATH", &config);
        }
        crate::commonw::configw::refresh();
        for name in [
            "archive name.zip",
            "a\"b'c\\d.zip",
            "档案.zip",
            "-archive.zip",
            "not-an-archive.txt",
        ] {
            fs::write(fixture.root.join(name), "").unwrap();
        }
        fs::create_dir(fixture.root.join("archive dir")).unwrap();

        crate::ai::driver::runtime_ctx::SUBAGENT_CWD.sync_scope(fixture.root.clone(), || {
            for line in [
                "/distill-session session-",
                ":distill-session session-",
                "/distill-session --dry-run --limit 10 session-",
                "/distill-session -- session-",
            ] {
                let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
                assert_eq!(&line[start..], "session-");
                assert_eq!(candidates.len(), 1, "{line}");
                assert_eq!(candidates[0].replacement, "session-target");
            }
            for raw in [
                "archive",
                "\"archive n",
                "'archive n",
                "archive\\ n",
                "\"archive name.zip\"",
            ] {
                let line = format!("/distill-session {raw}");
                let (start, candidates) = CommandCompleter::complete_for_line(&line, line.len());
                assert_eq!(start, "/distill-session ".len());
                assert!(
                    candidates
                        .iter()
                        .any(|candidate| candidate.replacement == "\"archive name.zip\""),
                    "{line}"
                );
            }
            let paths = distill_zip_candidates("");
            assert!(
                !paths
                    .iter()
                    .any(|candidate| candidate.display.ends_with(".txt"))
            );
            assert!(
                paths
                    .iter()
                    .any(|candidate| candidate.replacement == "\"archive dir/\"")
            );
            assert!(
                paths
                    .iter()
                    .any(|candidate| candidate.replacement == "档案.zip")
            );
            for candidate in paths {
                let (_, start, token, open_quote) =
                    distill_completion_words(&candidate.replacement).unwrap();
                assert_eq!(start, 0);
                assert_eq!(token, candidate.display);
                assert!(!open_quote);
                assert!(!candidate.replacement.starts_with('@'));
            }
            let line = "/distill-session -- -arch";
            let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == "./-archive.zip")
            );
            assert!(
                !candidates
                    .iter()
                    .any(|candidate| candidate.replacement.starts_with("--"))
            );
        });
    }

    #[test]
    fn command_completion_expands_top_level_agent_command() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/agen", 5, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/agent"));
        assert!(!pairs.iter().any(|pair| pair.replacement == "/agents"));
    }

    #[test]
    fn command_completion_suggests_agent_names_for_direct_switch() {
        let manifests = crate::ai::agents::load_all_agents();
        CommandCompleter::set_agent_manifests(&manifests);

        let (_, direct) = CommandCompleter::complete_for_line("/agent au", 9);
        assert!(
            direct
                .iter()
                .any(|candidate| candidate.replacement == "audit")
        );

        let (_, legacy) = CommandCompleter::complete_for_line("/agent use au", 13);
        assert!(
            legacy
                .iter()
                .any(|candidate| candidate.replacement == "audit")
        );
    }

    #[test]
    fn command_completion_suggests_checkpoint_and_branch_names() {
        // The checkpoint cache is global; serialize with any sibling writer so
        // a parallel reset cannot empty the cache mid-assertion.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_checkpoint_name_candidates(vec![
            "before_more_change".to_string(),
            "after_edit".to_string(),
        ]);
        CommandCompleter::set_checkpoint_branch_candidates(vec![
            "feature_branch".to_string(),
            "main".to_string(),
        ]);
        // Third token after checkout completes names plus pointer aliases.
        let (_, checkout) = CommandCompleter::complete_for_line("/git checkout ", 14);
        let replacements: Vec<&str> = checkout
            .iter()
            .map(|candidate| candidate.replacement.as_str())
            .collect();
        assert!(replacements.contains(&"before_more_change"));
        assert!(replacements.contains(&"feature_branch"));
        assert!(replacements.contains(&"HEAD"));
        assert!(replacements.contains(&"latest"));
        assert!(replacements.contains(&"-b"));
        let (_, branch_start) =
            CommandCompleter::complete_for_line("/git checkout -b experiment bef", 31);
        assert!(
            branch_start
                .iter()
                .any(|candidate| candidate.replacement == "before_more_change")
        );
        let (_, switch) = CommandCompleter::complete_for_line("/git switch fe", 14);
        assert!(
            switch
                .iter()
                .any(|candidate| candidate.replacement == "feature_branch")
        );
        let (_, switch_root) = CommandCompleter::complete_for_line("/git switch ", 12);
        assert!(
            switch_root
                .iter()
                .any(|candidate| candidate.replacement == "-c")
        );
        let (_, branch_delete) = CommandCompleter::complete_for_line("/git branch --delete fe", 23);
        assert!(
            branch_delete
                .iter()
                .any(|candidate| candidate.replacement == "feature_branch")
        );
        // A name prefix narrows to the matching checkpoint.
        let (_, narrowed) = CommandCompleter::complete_for_line("/git checkout la", 16);
        assert!(
            narrowed
                .iter()
                .any(|candidate| candidate.replacement == "latest")
        );
        // `delete` offers names but never pointer aliases.
        let (_, delete) = CommandCompleter::complete_for_line("/git delete ", 12);
        assert!(
            delete
                .iter()
                .any(|candidate| candidate.replacement == "before_more_change")
        );
        assert!(
            delete
                .iter()
                .all(|candidate| candidate.replacement != "HEAD")
        );
        // Second token still completes subcommands.
        let (_, sub) = CommandCompleter::complete_for_line("/git check", 10);
        assert!(
            sub.iter()
                .any(|candidate| candidate.replacement == "checkout")
        );
        let (_, removed_fork) = CommandCompleter::complete_for_line("/git fo", 7);
        assert!(removed_fork.is_empty());
        let (_, removed_rollback) = CommandCompleter::complete_for_line("/git roll", 9);
        assert!(removed_rollback.is_empty());
        let (_, commit_options) = CommandCompleter::complete_for_line("/git commit ", 12);
        assert!(
            commit_options
                .iter()
                .any(|candidate| candidate.replacement == "-m")
        );
        let (_, message_value) = CommandCompleter::complete_for_line("/git commit -m ", 15);
        assert!(message_value.is_empty());
        let quoted_message = r#"/git commit -m "fix --mes"#;
        let (_, quoted_value) =
            CommandCompleter::complete_for_line(quoted_message, quoted_message.len());
        assert!(quoted_value.is_empty());
        CommandCompleter::clear_checkpoint_candidates();
        let (_, cleared_switch) = CommandCompleter::complete_for_line("/git switch fe", 14);
        assert!(cleared_switch.is_empty());
        let (_, cleared_checkout) = CommandCompleter::complete_for_line("/git checkout bef", 17);
        assert!(cleared_checkout.is_empty());
        // Removed `/cp` / `/checkpoint` prefixes no longer complete.
        CommandCompleter::set_checkpoint_name_candidates(vec!["after_edit".to_string()]);
        let (_, removed) = CommandCompleter::complete_for_line("/cp checkout af", 15);
        assert!(removed.is_empty());
    }

    #[test]
    fn command_completion_git_commit_repeats_message_flags() {
        // Flag-only candidates: no checkpoint cache involved.
        let replacements = |line: &str| {
            CommandCompleter::complete_for_line(line, line.len())
                .1
                .iter()
                .map(|candidate| candidate.replacement.clone())
                .collect::<Vec<_>>()
        };
        // A finished message still offers `-m` again (repeat for paragraphs).
        let repeated = replacements(r#"/git commit -m "first" "#);
        assert!(repeated.contains(&"-m".to_string()));
        assert!(repeated.contains(&"--message".to_string()));
        let long_form = replacements(r#"/git commit --message "first" "#);
        assert!(long_form.contains(&"-m".to_string()));
        // Partial flags keep working after a name plus a message.
        let partial = replacements(r#"/git commit checkpoint-name -m "first" --"#);
        assert_eq!(partial, vec!["--message".to_string()]);
        // The message-value slot itself stays silent.
        assert!(replacements(r#"/git commit -m "first" -m "#).is_empty());
        assert!(replacements(r#"/git commit --message "#).is_empty());
        // An unterminated quoted message stays silent too.
        assert!(replacements(r#"/git commit -m "open quote "#).is_empty());
        // An escaped quote does not end the message early.
        let escaped = replacements(r#"/git commit -m "a\"b" "#);
        assert!(escaped.contains(&"-m".to_string()));
        // The `save` alias shares the same argument shape.
        let save = replacements(r#"/git save -m "first" "#);
        assert!(save.contains(&"-m".to_string()));
    }

    #[test]
    fn command_completion_git_navigation_offers_save_and_discard() {
        // Target candidates come from the global checkpoint caches;
        // serialize with sibling writers like the checkout test above.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_checkpoint_name_candidates(vec!["after_edit".to_string()]);
        CommandCompleter::set_checkpoint_branch_candidates(vec!["main".to_string()]);
        let replacements = |line: &str| {
            CommandCompleter::complete_for_line(line, line.len())
                .1
                .iter()
                .map(|candidate| candidate.replacement.clone())
                .collect::<Vec<_>>()
        };
        // A target still offers the preservation flags.
        let after_target = replacements("/git checkout main ");
        assert!(after_target.contains(&"--save".to_string()));
        assert!(after_target.contains(&"--discard".to_string()));
        let after_switch_target = replacements("/git switch main ");
        assert!(after_switch_target.contains(&"--save".to_string()));
        assert!(after_switch_target.contains(&"--discard".to_string()));
        // A partial flag narrows to the matching half.
        assert_eq!(
            replacements("/git checkout main --s"),
            vec!["--save".to_string()]
        );
        // The pair is mutually exclusive: each half hides once the
        // other is present.
        let after_save = replacements("/git checkout main --save work ");
        assert!(!after_save.contains(&"--discard".to_string()));
        assert!(!after_save.contains(&"--save".to_string()));
        let after_discard = replacements("/git switch main --discard ");
        assert!(!after_discard.contains(&"--save".to_string()));
        assert!(!after_discard.contains(&"--discard".to_string()));
        // Value slots stay silent.
        assert!(replacements("/git checkout main --save ").is_empty());
        assert!(replacements("/git checkout --discard -b ").is_empty());
        // Flags in any position still leave the target slot open.
        let after_flag = replacements("/git checkout --discard ");
        assert!(after_flag.contains(&"main".to_string()));
        // A bare `-` is the previous-checkout target, not an option.
        let after_dash = replacements("/git switch - ");
        assert!(after_dash.contains(&"--save".to_string()));
        assert!(after_dash.contains(&"--discard".to_string()));
        // A create flag keeps offering revisions as the start point.
        let start = replacements("/git switch -c feature ");
        assert!(start.contains(&"after_edit".to_string()));
        CommandCompleter::clear_checkpoint_candidates();
    }

    #[test]
    fn command_completion_git_navigation_handles_quoted_names() {
        // Same global checkpoint caches as the navigation test above.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_checkpoint_name_candidates(vec!["after_edit".to_string()]);
        CommandCompleter::set_checkpoint_branch_candidates(vec!["main".to_string()]);
        let replacements = |line: &str| {
            CommandCompleter::complete_for_line(line, line.len())
                .1
                .iter()
                .map(|candidate| candidate.replacement.clone())
                .collect::<Vec<_>>()
        };
        // A quoted save value counts as one word: the target slot stays open.
        let after_quoted_save = replacements("/git checkout --save \"my work\" ");
        assert!(after_quoted_save.contains(&"main".to_string()));
        assert!(!after_quoted_save.contains(&"--save".to_string()));
        assert!(!after_quoted_save.contains(&"--discard".to_string()));
        let after_quoted_switch_save = replacements("/git switch --save \"my work\" ");
        assert!(after_quoted_switch_save.contains(&"main".to_string()));
        // Single quotes group the same way.
        let after_single_quoted = replacements("/git checkout --save 'my work' ");
        assert!(after_single_quoted.contains(&"main".to_string()));
        // A quoted target still offers the preservation flags.
        let after_quoted_target = replacements("/git checkout \"my branch\" ");
        assert!(after_quoted_target.contains(&"--save".to_string()));
        assert!(after_quoted_target.contains(&"--discard".to_string()));
        // An escaped space joins the same way the parser reads it.
        let after_escaped_space = replacements("/git checkout my\\ work ");
        assert!(after_escaped_space.contains(&"--save".to_string()));
        assert!(after_escaped_space.contains(&"--discard".to_string()));
        // A quoted create name keeps offering revisions as the start point.
        let quoted_start = replacements("/git switch -c \"my branch\" ");
        assert!(quoted_start.contains(&"after_edit".to_string()));
        // Target plus quoted save fills every slot: nothing left to offer.
        assert!(replacements("/git checkout main --save \"my work\" ").is_empty());
        // An unterminated quote means the cursor is still inside a value.
        assert!(replacements("/git checkout --save \"my wo").is_empty());
        assert!(replacements("/git checkout \"ma").is_empty());
        CommandCompleter::clear_checkpoint_candidates();
    }

    #[test]
    fn split_quoted_words_matches_plain_whitespace_splitting() {
        // Quoteless input must behave exactly like the old whitespace split.
        for plain in ["", "  ", "main", "  main   --discard  ", "-b feature main"] {
            let words = CommandCompleter::split_quoted_words(plain);
            let expected: Vec<String> = plain.split_whitespace().map(str::to_string).collect();
            assert_eq!(
                words, expected,
                "plain input must split like before: {plain:?}"
            );
        }
    }

    #[test]
    fn command_completion_resume_completes_row_numbers() {
        // Both resume tests share the global serve-session cache; serialize
        // them so a parallel reset cannot empty the cache mid-assertion.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_serve_session_candidates(vec![
            ("b2b23f0c-1".to_string(), "fix login bug".to_string()),
            ("aa11bb22-2".to_string(), "write docs".to_string()),
        ]);
        let (_, candidates) = CommandCompleter::complete_for_line("/resume ", 8);
        let replacements: Vec<&str> = candidates.iter().map(|c| c.replacement.as_str()).collect();
        assert_eq!(replacements, vec!["1", "2"]);
        assert!(candidates[0].display.contains("fix login bug"));
        // A digit prefix narrows to the matching row.
        let (_, narrowed) = CommandCompleter::complete_for_line("/resume 2", 9);
        assert_eq!(narrowed.len(), 1);
        assert_eq!(narrowed[0].replacement, "2");
        CommandCompleter::set_serve_session_candidates(Vec::new());
    }

    #[test]
    fn command_completion_resume_completes_id_prefix_to_full_id() {
        // See above: serialize with the sibling resume test on the shared cache.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_serve_session_candidates(vec![
            ("b2b23f0c-1".to_string(), "fix login bug".to_string()),
            ("aa11bb22-2".to_string(), "write docs".to_string()),
        ]);
        let (_, candidates) = CommandCompleter::complete_for_line("/resume b2", 10);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].replacement, "b2b23f0c-1");
        assert!(candidates[0].display.contains("fix login bug"));
        // No listing yet (local REPL): no candidates, no crash.
        CommandCompleter::set_serve_session_candidates(Vec::new());
        let (_, empty) = CommandCompleter::complete_for_line("/resume ", 8);
        assert!(empty.is_empty());
        let (_, after_arg) = CommandCompleter::complete_for_line("/resume 1 ", 10);
        assert!(after_arg.is_empty());
    }

    #[test]
    fn command_completion_includes_client_registered_words() {
        // Shares the process-global completion caches with the resume tests;
        // serialize on the same lock.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_extra_command_words(
            ["/bg", "/help", "/new", "/quit", "/resume"]
                .iter()
                .map(|word| (*word).to_string())
                .collect(),
        );
        // A serve-chat-only command word: absent from the shared trie, still completes.
        let (token_start, candidates) = CommandCompleter::complete_for_line("/resu", 5);
        assert_eq!(token_start, 0);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].replacement, "/resume");
        // A word the trie already carries is not duplicated by the extra list.
        let (_, help) = CommandCompleter::complete_for_line("/hel", 4);
        assert_eq!(help.iter().filter(|c| c.replacement == "/help").count(), 1);
        // Without client registration, serve-chat commands stay hidden.
        CommandCompleter::set_extra_command_words(Vec::new());
        let (_, local) = CommandCompleter::complete_for_line("/resu", 5);
        assert!(local.is_empty());
    }

    #[test]
    fn proxy_completion_offers_supported_backends_and_traecli_models() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_extra_command_words(vec!["/proxy".to_owned(), ":proxy".to_owned()]);
        let replacements = |line: &str| {
            CommandCompleter::complete_for_line(line, line.len())
                .1
                .into_iter()
                .map(|candidate| candidate.replacement)
                .collect::<Vec<_>>()
        };
        for prefix in ["/", ":"] {
            assert_eq!(
                replacements(&format!("{prefix}prox")),
                [format!("{prefix}proxy")]
            );
            assert_eq!(
                replacements(&format!("{prefix}proxy ")),
                ["off", "traecli", "codex"]
            );
            assert_eq!(replacements(&format!("{prefix}proxy o")), ["off"]);
            assert_eq!(replacements(&format!("{prefix}proxy tr")), ["traecli"]);
            assert_eq!(replacements(&format!("{prefix}proxy co")), ["codex"]);
            crate::ai::tools::task_tools::with_traecli_model_names_for_test(
                vec!["model-one".to_string(), "model-two".to_string()],
                || {
                    assert_eq!(
                        replacements(&format!("{prefix}proxy traecli")),
                        ["traecli model-one", "traecli model-two"]
                    );
                    assert_eq!(
                        replacements(&format!("{prefix}proxy traecli model-t")),
                        ["model-two"]
                    );
                    assert!(replacements(&format!("{prefix}proxy traecli model-one ")).is_empty());
                },
            );
            crate::ai::tools::task_tools::with_traecli_model_names_for_test(Vec::new(), || {
                assert_eq!(
                    replacements(&format!("{prefix}proxy traecli")),
                    ["traecli "]
                );
            });
        }
        CommandCompleter::set_extra_command_words(Vec::new());
    }

    #[test]
    fn cd_completion_uses_remote_provider_when_installed() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // Serve-chat mode: the provider answers with remote candidates.
        CommandCompleter::set_remote_cd_candidates_provider(Some(Box::new(
            |fragment| match fragment {
                "" => vec!["./".to_string(), "../".to_string(), "src/".to_string()],
                "src/" => vec!["src/bin/".to_string()],
                _ => Vec::new(),
            },
        )));
        let (_, candidates) = CommandCompleter::complete_for_line("/cd ", 4);
        let replacements: Vec<&str> = candidates.iter().map(|c| c.replacement.as_str()).collect();
        assert_eq!(replacements, vec!["./", "../", "src/"]);
        let (_, narrowed) = CommandCompleter::complete_for_line("/cd src/", 8);
        assert_eq!(narrowed.len(), 1);
        assert_eq!(narrowed[0].replacement, "src/bin/");

        // Local REPL (no provider): the disk path runs again and finds nothing
        // for a nonexistent directory.
        CommandCompleter::set_remote_cd_candidates_provider(None);
        let (_, disk) = CommandCompleter::complete_for_line("/cd ./definitely-not-a-dir-xyz/", 31);
        assert!(disk.is_empty());
    }

    #[test]
    fn pwd_completes_as_a_first_word_without_path_completion() {
        // `/pwd` lives in the shared trie, so both REPLs offer it; it takes
        // no arguments, so nothing completes after the word.
        let (token_start, candidates) = CommandCompleter::complete_for_line("/pw", 3);
        assert_eq!(token_start, 0);
        assert!(candidates.iter().any(|c| c.replacement == "/pwd"));
        let (_, after) = CommandCompleter::complete_for_line("/pwd ", 5);
        assert!(after.is_empty());
    }

    #[test]
    fn dirs_completion_offers_subcommands_and_adds_only_directory_paths() {
        let tmp = std::env::temp_dir().join(format!("a-dirs-complete-{}", std::process::id()));
        let _ = fs::create_dir_all(tmp.join("alpha"));
        let line = "/dirs ";
        let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
        assert_eq!(start, line.len());
        let values: Vec<_> = candidates.iter().map(|c| c.replacement.as_str()).collect();
        assert_eq!(values, ["add", "del", "ls"]);
        let frag = format!("{}/al", tmp.to_str().unwrap());
        let line = format!("/dirs add {frag}");
        let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
        assert_eq!(candidates.len(), 1);
        assert_eq!(
            candidates[0].replacement,
            format!("{}/alpha/", tmp.to_str().unwrap())
        );
        let line = "/dirs ls ";
        let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
        assert!(candidates.is_empty());
    }

    #[test]
    fn command_completion_suggests_agent_names_for_plural_alias() {
        let manifests = crate::ai::agents::load_all_agents();
        CommandCompleter::set_agent_manifests(&manifests);

        // `/agents <name>` aligns with the runtime alias: the second token should also complete by agent name.
        let (_, direct) = CommandCompleter::complete_for_line("/agents au", 10);
        assert!(
            direct
                .iter()
                .any(|candidate| candidate.replacement == "audit")
        );

        let (_, legacy) = CommandCompleter::complete_for_line("/agents use au", 14);
        assert!(
            legacy
                .iter()
                .any(|candidate| candidate.replacement == "audit")
        );
    }

    #[test]
    fn command_completion_agent_name_matches_segments() {
        let manifests = crate::ai::agents::load_all_agents();
        CommandCompleter::set_agent_manifests(&manifests);
        if !crate::ai::agents::get_primary_agents(&manifests)
            .iter()
            .any(|a| a.name == "audit-fast")
        {
            return; // skip when the agent is absent
        }
        // Fuzzy matching: `fast` is not a prefix of `audit-fast` but hits its second segment boundary.
        let (_, direct) = CommandCompleter::complete_for_line("/agent fast", 11);
        assert!(
            direct
                .iter()
                .any(|candidate| candidate.replacement == "audit-fast"),
            "expected audit-fast for `/agent fast`: {:?}",
            direct.iter().map(|c| &c.replacement).collect::<Vec<_>>()
        );
        let (_, use_cmd) = CommandCompleter::complete_for_line("/agent use fast", 15);
        assert!(
            use_cmd
                .iter()
                .any(|candidate| candidate.replacement == "audit-fast"),
            "expected audit-fast for `/agent use fast`: {:?}",
            use_cmd.iter().map(|c| &c.replacement).collect::<Vec<_>>()
        );
    }

    #[test]
    fn command_completion_skill_name_matches_segments() {
        let skills = crate::ai::skills::load_all_skills();
        if !skills.iter().any(|s| s.name == "audit_own_changes") {
            return; // skip when the skill is absent
        }
        // Fuzzy matching: `own` is not a prefix of `audit_own_changes` but hits its second segment boundary.
        let (_, candidates) = CommandCompleter::complete_for_line("/skills own", 11);
        assert!(
            candidates
                .iter()
                .any(|c| c.replacement == "audit_own_changes"),
            "expected audit_own_changes for `/skills own`: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn agent_candidates_fall_back_to_disk_scan_before_cache_is_filled() {
        // Exercise candidate construction without reading or mutating the global
        // cache; this is the helper used by the disk-scan fallback.
        let manifests = crate::ai::agents::load_all_agents();
        let candidates = CommandCompleter::agent_candidates_from_manifests(&manifests);
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.replacement == "audit")
        );
    }

    #[test]
    fn command_completion_expands_top_level_close_command() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/clo", 4, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/close"));
        // the ":" prefix works the same way
        let (_, pairs) = completer
            .complete(":clo", 4, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == ":close"));
    }

    #[test]
    fn command_completion_lists_agent_subcommands() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (start, pairs) = completer
            .complete("/agent a", 8, &Context::new(&history))
            .unwrap();
        assert_eq!(start, 7);
        assert!(pairs.iter().any(|pair| pair.replacement == "auto"));
    }

    #[test]
    fn command_completion_expands_top_level_persona_command() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/pers", 5, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/personas"));
    }

    #[test]
    fn command_completion_suggests_mark_and_unmark() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/ma", 3, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/mark"));
        let (_, pairs) = completer
            .complete("/un", 3, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/unmark"));
        let (_, pairs) = completer
            .complete(":ma", 3, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == ":mark"));
    }

    #[test]
    fn command_completion_suggests_top_level_archive_and_selectors() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/arch", 5, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/archive"));
        let (_, pairs) = completer
            .complete(":arch", 5, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == ":archive"));
        // First argument is a session selector for the toggle.
        let (_, pairs) = completer
            .complete("/archive ", "/archive ".len(), &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "current"));
        assert!(pairs.iter().any(|pair| pair.replacement == "last"));
        // Nothing past the selector.
        let (_, pairs) = completer
            .complete(
                "/archive last ",
                "/archive last ".len(),
                &Context::new(&history),
            )
            .unwrap();
        assert!(pairs.is_empty());
    }

    #[test]
    fn command_completion_expands_top_level_theme_command() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/the", 4, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/theme"));
        let (_, pairs) = completer
            .complete(":the", 4, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == ":theme"));
    }

    #[test]
    fn theme_completion_lists_names_and_subcommands() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (start, pairs) = completer
            .complete("/theme mo", 9, &Context::new(&history))
            .unwrap();
        assert_eq!(start, 7);
        assert!(pairs.iter().any(|pair| pair.replacement == "monokai"));
        let (_, pairs) = completer
            .complete("/theme c", 8, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "current"));
        assert!(pairs.iter().any(|pair| pair.replacement == "clear"));
        assert!(pairs.iter().any(|pair| pair.replacement == "catppuccin"));
    }

    #[test]
    fn command_completion_lists_persona_subcommands() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (start, pairs) = completer
            .complete("/personas c", 11, &Context::new(&history))
            .unwrap();
        assert_eq!(start, 10);
        assert!(pairs.iter().any(|pair| pair.replacement == "create"));
        assert!(pairs.iter().any(|pair| pair.replacement == "current"));
    }

    #[test]
    fn command_completion_expands_top_level_plugin_command() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        for prefix in ["/plu", ":plu"] {
            let (_, pairs) = completer
                .complete(prefix, prefix.len(), &Context::new(&history))
                .unwrap();
            let expected = format!("{}plugin", &prefix[..1]);
            assert!(
                pairs.iter().any(|pair| pair.replacement == expected),
                "{prefix} must complete to {expected}"
            );
            assert!(CommandCompleter::top_level_commands().contains(&expected.as_str()));
        }
        // The shared `/p` prefix keeps its existing commands and gains `/plugin`.
        let (_, pairs) = completer
            .complete("/p", 2, &Context::new(&history))
            .unwrap();
        let replacements: Vec<&str> = pairs.iter().map(|pair| pair.replacement.as_str()).collect();
        for command in ["/personas", "/plugin", "/proc", "/pwd"] {
            assert!(
                replacements.contains(&command),
                "{command} missing from {replacements:?}"
            );
        }
    }

    #[test]
    fn command_completion_lists_plugin_subcommands() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        // `/plugin <TAB>` offers every canonical subcommand.
        let line = "/plugin ";
        let (start, pairs) = completer
            .complete(line, line.len(), &Context::new(&history))
            .unwrap();
        assert_eq!(start, 8);
        let replacements: Vec<&str> = pairs.iter().map(|pair| pair.replacement.as_str()).collect();
        for sub in [
            "list", "install", "remove", "enable", "disable", "info", "update", "commands", "help",
        ] {
            assert!(
                replacements.contains(&sub),
                "{sub} missing from {replacements:?}"
            );
        }
        // Prefix filtering on the second token, for both prefixes.
        for (line, expected) in [
            ("/plugin en", "enable"),
            (":plugin dis", "disable"),
            (":plugin rem", "remove"),
        ] {
            let (start, pairs) = completer
                .complete(line, line.len(), &Context::new(&history))
                .unwrap();
            assert_eq!(start, 8);
            assert!(
                pairs.iter().any(|pair| pair.replacement == expected),
                "{line} must offer {expected}"
            );
        }
        // No-argument subcommands and `install` (a path or git URL) offer nothing further.
        for line in [
            "/plugin list ",
            "/plugin commands ",
            "/plugin help ",
            "/plugin install ",
        ] {
            let (_, pairs) = completer
                .complete(line, line.len(), &Context::new(&history))
                .unwrap();
            assert!(
                pairs.is_empty(),
                "{line} must offer nothing, got {:?}",
                pairs
                    .iter()
                    .map(|pair| &pair.replacement)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn plugin_completion_suggests_installed_plugin_names() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let home = std::env::temp_dir().join(format!(
            "rust-tools-plugin-completion-{}",
            uuid::Uuid::new_v4()
        ));
        let old_home = std::env::var("HOME").ok();
        unsafe {
            std::env::set_var("HOME", &home);
        }
        let plugins_root = crate::ai::plugins::plugins_dir();
        for (dir, name, version) in [("alpha-dir", "alpha", "1.0.0"), ("beta-dir", "beta", "")] {
            let root = plugins_root.join(dir);
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("plugin.json"),
                format!(r#"{{"name":"{name}","version":"{version}"}}"#),
            )
            .unwrap();
        }
        std::fs::write(plugins_root.join("beta-dir/.disabled"), "disabled\n").unwrap();

        // Every name-taking subcommand offers the installed plugins.
        for line in [
            "/plugin enable ",
            "/plugin disable ",
            "/plugin remove ",
            "/plugin uninstall ",
            "/plugin info ",
            "/plugin update ",
            ":plugin enable ",
        ] {
            let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert_eq!(start, line.len());
            let replacements: Vec<&str> = candidates
                .iter()
                .map(|candidate| candidate.replacement.as_str())
                .collect();
            assert!(replacements.contains(&"alpha"), "{line}: {replacements:?}");
            assert!(replacements.contains(&"beta"), "{line}: {replacements:?}");
        }

        // `update` also accepts the literal `all`.
        let (_, candidates) = CommandCompleter::complete_for_line("/plugin update ", 15);
        let replacements: Vec<&str> = candidates
            .iter()
            .map(|candidate| candidate.replacement.as_str())
            .collect();
        assert!(replacements.contains(&"all"), "{replacements:?}");

        // Prefix filtering plus version/state display.
        let (_, candidates) = CommandCompleter::complete_for_line("/plugin info al", 15);
        let replacements: Vec<&str> = candidates
            .iter()
            .map(|candidate| candidate.replacement.as_str())
            .collect();
        assert_eq!(replacements, vec!["alpha"]);
        assert!(candidates[0].display.contains("1.0.0"));
        assert!(candidates[0].display.contains("enabled"));
        let (_, candidates) = CommandCompleter::complete_for_line("/plugin enable be", 17);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].replacement, "beta");
        assert!(candidates[0].display.contains("disabled"));

        // Subcommands that take no plugin name stay silent even with plugins installed.
        let (_, candidates) = CommandCompleter::complete_for_line("/plugin list ", 13);
        assert!(candidates.is_empty());

        match old_home {
            Some(value) => unsafe {
                std::env::set_var("HOME", value);
            },
            None => unsafe {
                std::env::remove_var("HOME");
            },
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn history_command_completion_is_suggested() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/his", 4, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "/history"));
    }

    #[test]
    fn history_command_completion_lists_subcommands() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (start, pairs) = completer
            .complete("/history a", 10, &Context::new(&history))
            .unwrap();
        assert_eq!(start, 9);
        assert!(pairs.iter().any(|pair| pair.replacement == "assistant"));
    }

    #[test]
    fn history_command_completion_lists_extended_subcommands() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/history ", 9, &Context::new(&history))
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "tool"));
        assert!(pairs.iter().any(|pair| pair.replacement == "system"));
        assert!(pairs.iter().any(|pair| pair.replacement == "grep"));
        assert!(pairs.iter().any(|pair| pair.replacement == "export"));
        assert!(pairs.iter().any(|pair| pair.replacement == "copy"));
    }

    #[test]
    fn history_command_completion_includes_rewind_and_last_shortcut() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/history ", 9, &Context::new(&history))
            .unwrap();

        assert!(pairs.iter().any(|pair| pair.replacement == "rewind"));
        assert!(!pairs.iter().any(|pair| pair.replacement == "undo"));
        assert!(pairs.iter().any(|pair| pair.replacement == "last"));
    }

    #[test]
    fn history_rewind_completion_lists_static_targets() {
        let line = "/history rewind ";
        let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
        let replacements: Vec<_> = candidates
            .into_iter()
            .map(|candidate| candidate.replacement)
            .collect();

        assert_eq!(start, line.len());
        assert_eq!(replacements, vec!["last", "latest", "grep"]);
        assert!(
            !replacements
                .iter()
                .any(|candidate| candidate.as_str() == "full")
        );
        assert!(
            !replacements
                .iter()
                .any(|candidate| candidate.as_str() == "user")
        );
    }

    #[test]
    fn history_rewind_completion_filters_static_targets() {
        let line = "/history rewind l";
        let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
        let replacements: Vec<_> = candidates
            .into_iter()
            .map(|candidate| candidate.replacement)
            .collect();

        assert_eq!(&line[start..], "l");
        assert_eq!(replacements, vec!["last", "latest"]);
    }

    #[test]
    fn history_rewind_completion_stops_after_target_or_grep() {
        for line in ["/history rewind last ", "/history rewind grep "] {
            let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert!(candidates.is_empty(), "{line}");
        }
    }

    #[test]
    fn history_rewind_completion_keeps_top_level_history_behavior() {
        let line = "/history ";
        let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
        let replacements: Vec<_> = candidates
            .into_iter()
            .map(|candidate| candidate.replacement)
            .collect();

        assert!(
            replacements
                .iter()
                .any(|candidate| candidate.as_str() == "rewind")
        );
        assert!(
            replacements
                .iter()
                .any(|candidate| candidate.as_str() == "full")
        );
        assert!(
            replacements
                .iter()
                .any(|candidate| candidate.as_str() == "user")
        );
        assert!(
            replacements
                .iter()
                .any(|candidate| candidate.as_str() == "last")
        );
    }

    #[test]
    fn session_command_completion_tracks_real_subcommands() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let (_, pairs) = completer
            .complete("/sessions ", 10, &Context::new(&history))
            .unwrap();

        assert!(pairs.iter().any(|pair| pair.replacement == "clear-history"));
        assert!(pairs.iter().any(|pair| pair.replacement == "fork"));
        assert!(pairs.iter().any(|pair| pair.replacement == "branch"));
        assert!(!pairs.iter().any(|pair| pair.replacement == "rewind"));
    }

    /// The `/sessions` surface exposes the export/import pair: `markdown` is a
    /// subcommand, `archive` is a list view, and the arguments of the export
    /// family complete session selectors and paths instead of subcommand
    /// names.
    #[test]
    fn session_command_completion_covers_export_markdown_and_import() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();

        let (_, pairs) = completer
            .complete(
                "/sessions mar",
                "/sessions mar".len(),
                &Context::new(&history),
            )
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "markdown"));

        let (_, pairs) = completer
            .complete(
                "/sessions ar",
                "/sessions ar".len(),
                &Context::new(&history),
            )
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "archive"));

        // Selector position of `export`: `current`/`last`, not subcommand names.
        let (_, pairs) = completer
            .complete(
                "/sessions export ",
                "/sessions export ".len(),
                &Context::new(&history),
            )
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "current"));
        assert!(pairs.iter().any(|pair| pair.replacement == "last"));
        assert!(!pairs.iter().any(|pair| pair.replacement == "clear-all"));

        // `archive` is a list view: it completes list modifiers (`verbose`),
        // not session selectors (toggling moved to top-level `/archive`).
        let (_, pairs) = completer
            .complete(
                "/sessions archive ",
                "/sessions archive ".len(),
                &Context::new(&history),
            )
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "verbose"));
        // `last` is selector-only (never a subcommand), so its absence proves
        // the selector list is gone; `current` can't discriminate because it
        // is also a `/sessions` subcommand.
        assert!(!pairs.iter().any(|pair| pair.replacement == "last"));

        // The new `markdown` subcommand completes the same selector argument.
        let (_, pairs) = completer
            .complete(
                "/sessions markdown l",
                "/sessions markdown l".len(),
                &Context::new(&history),
            )
            .unwrap();
        assert!(pairs.iter().any(|pair| pair.replacement == "last"));
        assert!(!pairs.iter().any(|pair| pair.replacement == "list"));

        // Second argument of `export <selector>` is an output path, so the
        // subcommand list must not reappear there.
        let (_, pairs) = completer
            .complete(
                "/sessions export last ",
                "/sessions export last ".len(),
                &Context::new(&history),
            )
            .unwrap();
        assert!(!pairs.iter().any(|pair| pair.replacement == "clear-all"));
        assert!(!pairs.iter().any(|pair| pair.replacement == "verbose"));
    }

    #[test]
    fn top_level_archive_command_completion_covers_zip_and_markdown() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for prefix in ["/", ":"] {
            let (_, candidates) = CommandCompleter::complete_for_line(prefix, prefix.len());
            for command in ["export", "import", "export-md"] {
                let command = format!("{prefix}{command}");
                assert!(CommandCompleter::top_level_commands().contains(&command.as_str()));
                assert!(
                    candidates
                        .iter()
                        .any(|candidate| candidate.replacement == command)
                );
            }
        }
        for command in ["/export", ":export"] {
            let line = format!("{command} ");
            let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == "current")
            );
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == "last")
            );
        }

        let root = std::env::temp_dir().join(format!(
            "top-level-archive-completion-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("archive.zip"), "").unwrap();
        fs::write(root.join("archive.ZIP"), "").unwrap();
        fs::write(root.join("summary.md"), "").unwrap();
        fs::create_dir(root.join("exports")).unwrap();
        let path_prefix = format!("{}/", root.display());
        for (command, include_markdown, include_uppercase_zip) in [
            ("/export", false, false),
            (":export", false, false),
            ("/import", false, true),
            (":import", false, true),
            ("/export current", true, true),
            (":export last", true, true),
            ("/export-md", true, true),
            (":export-md", true, true),
            ("/ss export current", true, true),
            ("/sessions markdown last", true, true),
        ] {
            let line = format!("{command} {path_prefix}");
            let (start, candidates) = CommandCompleter::complete_for_line(&line, line.len());
            assert_eq!(&line[start..], path_prefix);
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == format!("{path_prefix}archive.zip")),
                "{line}"
            );
            assert_eq!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == format!("{path_prefix}summary.md")),
                include_markdown,
                "{line}"
            );
            assert_eq!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == format!("{path_prefix}archive.ZIP")),
                include_uppercase_zip,
                "{line}"
            );
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == format!("{path_prefix}exports/")),
                "{line}"
            );
        }
        for line in [
            "/export archive.zip ",
            ":export archive.zip ",
            "/export current archive.zip ",
            "/import archive.zip ",
            ":import archive.zip as=restored ",
            "/export-md summary.md ",
            ":export-md summary.md ",
        ] {
            let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert!(candidates.is_empty(), "{line}");
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn discuss_task_and_goal_commands_complete() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        for (prefix, expected) in [
            ("/disc", "/discuss"),
            (":disc", ":discuss"),
            ("/task", "/task"),
            (":task", ":task"),
            ("/go", "/goal"),
            (":go", ":goal"),
        ] {
            let (_, pairs) = completer
                .complete(prefix, prefix.len(), &Context::new(&history))
                .unwrap();
            assert!(
                pairs.iter().any(|pair| pair.replacement == expected),
                "typing {prefix:?} should offer {expected:?}"
            );
        }
        for cmd in ["/discuss ", ":discuss ", "/task ", ":task "] {
            let (_, pairs) = completer
                .complete(cmd, cmd.len(), &Context::new(&history))
                .unwrap();
            assert!(
                pairs.iter().any(|pair| pair.replacement == "status"),
                "second token of {cmd:?} should offer `status`"
            );
        }
        assert!(CommandCompleter::top_level_commands().contains(&"/discuss"));
        assert!(CommandCompleter::top_level_commands().contains(&"/task"));
    }

    #[test]
    fn multiline_send_completes_per_line() {
        // `/skills ` scans the HOME-dependent skill set on each call; serialize
        // with sibling tests that swap HOME so the two reads below cannot
        // straddle a swap and compare different skill sets.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // A `/skills` line after `/task` offers the same skill names as a
        // standalone `/skills` line (previously it offered `status`).
        let (_, single) = CommandCompleter::complete_for_line("/skills ", 8);
        let line = "/task fix login\n/skills ";
        let (_, multi) = CommandCompleter::complete_for_line(line, line.len());
        let names = |pairs: Vec<CompletionCandidate>| {
            pairs
                .into_iter()
                .map(|candidate| candidate.replacement)
                .collect::<Vec<_>>()
        };
        assert!(!single.is_empty());
        assert_eq!(names(multi), names(single));
        // A second-line `/sk` prefix completes to `/skills` via the trie.
        let line = "/task fix login\n/sk";
        let (_, pairs) = CommandCompleter::complete_for_line(line, line.len());
        assert!(
            pairs.iter().any(|c| c.replacement == "/skills"),
            "second line must complete commands, got: {:?}",
            pairs.iter().map(|c| &c.replacement).collect::<Vec<_>>()
        );
        // A second-line `/task ` still offers the `status` subcommand.
        let line = "/discuss tabs\n/task ";
        let (_, pairs) = CommandCompleter::complete_for_line(line, line.len());
        assert!(
            pairs.iter().any(|c| c.replacement == "status"),
            "second-line /task must offer `status`"
        );
    }

    #[test]
    fn model_command_completion_lists_full_command_candidates() {
        let completer = CommandCompleter;
        let history = DefaultHistory::new();
        let model = crate::ai::model_names::all()
            .first()
            .map(|m| crate::ai::model_names::model_handle(m))
            .expect("model registry is empty");

        let (_, pairs) = completer
            .complete("/model", 6, &Context::new(&history))
            .unwrap();

        assert!(
            pairs
                .iter()
                .any(|pair| pair.replacement == format!("/model {model}"))
        );
    }

    #[test]
    fn model_command_completion_prefers_current_model_first() {
        let current = crate::ai::model_names::all()
            .first()
            .map(|m| crate::ai::model_names::model_handle(m))
            .expect("model registry is empty");
        CommandCompleter::set_current_model_hint(&current);

        let (_, candidates) = CommandCompleter::complete_for_line("/model ", 7);

        let first = candidates
            .first()
            .expect("model candidates should not be empty");
        assert_eq!(first.replacement, current);
        assert!(first.display.contains("current"));
    }

    #[test]
    fn model_completion_on_second_line_starts_at_line_start() {
        let line = "/task fix login\n/model";
        let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
        assert_eq!(start, "/task fix login\n".len());
        assert!(!candidates.is_empty());
        assert_eq!(&line[start..], "/model");
    }

    #[test]
    fn trie_command_completion_expands_usage_prefix() {
        // /usa → /usage (Trie prefix match)
        let (_, candidates) = CommandCompleter::complete_for_line("/usa", 4);
        assert!(
            candidates.iter().any(|c| c.replacement == "/usage"),
            "expected /usage for /usa, got: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn trie_command_completion_expands_changes_prefix() {
        // /cha → /changes (Trie prefix match)
        let (_, candidates) = CommandCompleter::complete_for_line("/cha", 4);
        assert!(
            candidates.iter().any(|c| c.replacement == "/changes"),
            "expected /changes for /cha, got: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
        // /diff alias exact match
        let (_, candidates) = CommandCompleter::complete_for_line("/diff", 5);
        assert!(
            candidates.iter().any(|c| c.replacement == "/diff"),
            "expected /diff for /diff, got: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
        // :changes completes in the colon form too
        let (_, candidates) = CommandCompleter::complete_for_line(":ch", 3);
        assert!(candidates.iter().any(|c| c.replacement == ":changes"));
    }

    #[test]
    fn audit_subcommand_completion_lists_leading_flags() {
        for command in ["/audit", ":audit"] {
            for (prefix, expected) in [
                ("", vec!["--deep", "--fast", "-f"]),
                ("-", vec!["--deep", "--fast", "-f"]),
                ("--", vec!["--deep", "--fast"]),
                ("--d", vec!["--deep"]),
                ("-f", vec!["-f"]),
            ] {
                let line = format!("{command} {prefix}");
                let (start, candidates) = CommandCompleter::complete_for_line(&line, line.len());
                assert_eq!(start, command.len() + 1, "{line}");
                let replacements: Vec<_> = candidates
                    .iter()
                    .map(|candidate| candidate.replacement.as_str())
                    .collect();
                assert_eq!(replacements, expected, "{line}");
            }
        }
    }

    #[test]
    fn audit_subcommand_completion_after_deep_lists_fast_flags() {
        for command in ["/audit", ":audit"] {
            for (prefix, expected) in [
                ("", vec!["--fast", "-f"]),
                ("-", vec!["--fast", "-f"]),
                ("--", vec!["--fast"]),
                ("-f", vec!["-f"]),
                ("--d", vec![]),
            ] {
                let line = format!("{command} --deep {prefix}");
                let (start, candidates) = CommandCompleter::complete_for_line(&line, line.len());
                assert_eq!(start, format!("{command} --deep ").len(), "{line}");
                let replacements: Vec<_> = candidates
                    .iter()
                    .map(|candidate| candidate.replacement.as_str())
                    .collect();
                assert_eq!(replacements, expected, "{line}");
            }
        }
    }

    #[test]
    fn audit_subcommand_completion_stops_after_fast_or_instruction() {
        for command in ["/audit", ":audit"] {
            for arguments in [
                "--fast ",
                "-f ",
                "--deep --fast ",
                "--deep -f ",
                "review ",
                "review --deep ",
                "--deep review ",
                "--fast --deep ",
            ] {
                let line = format!("{command} {arguments}");
                let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
                assert!(candidates.is_empty(), "{line}");
            }
        }
    }

    #[test]
    fn audit_subcommand_completion_requires_exact_deep_token() {
        for command in ["/audit", ":audit"] {
            for arguments in [
                "--deeply ",
                "--deeply --",
                "--deeply review ",
                "--dee ",
                "--deep=all ",
                "--deep --deep ",
            ] {
                let line = format!("{command} {arguments}");
                let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
                assert!(candidates.is_empty(), "{line}");
            }
        }
    }

    #[test]
    fn changes_subcommand_completion_lists_flags_and_editors() {
        // `/changes --st` → --stat
        let (_, candidates) =
            CommandCompleter::complete_for_line("/changes --st", "/changes --st".len());
        assert!(
            candidates.iter().any(|c| c.replacement == "--stat"),
            "expected --stat for `/changes --st`, got: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
        // `/changes --open c` → code / cursor
        let (_, candidates) =
            CommandCompleter::complete_for_line("/changes --open c", "/changes --open c".len());
        assert!(candidates.iter().any(|c| c.replacement == "code"));
        assert!(candidates.iter().any(|c| c.replacement == "cursor"));
        assert!(!candidates.iter().any(|c| c.replacement == "idea"));
        // `/changes --open=co` glued form backfills the whole prefix
        let (_, candidates) =
            CommandCompleter::complete_for_line("/changes --open=co", "/changes --open=co".len());
        assert!(
            candidates.iter().any(|c| c.replacement == "--open=code"),
            "expected --open=code for `/changes --open=co`, got: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
        // `/diff --j` alias goes through subcommand completion too
        let (_, candidates) = CommandCompleter::complete_for_line("/diff --j", "/diff --j".len());
        assert!(
            candidates.iter().any(|c| c.replacement == "--json"),
            "expected --json for `/diff --j`, got: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn trie_flag_completion_expands_model_prefix() {
        // --mod → --model (option Trie prefix match)
        let (_, candidates) = CommandCompleter::complete_for_line("--mod", 5);
        assert!(
            candidates.iter().any(|c| c.replacement == "--model"),
            "expected --model for --mod, got: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn trie_flag_completion_expands_h_flag() {
        // -h → -h (short option exact match)
        let (_, candidates) = CommandCompleter::complete_for_line("-h", 2);
        assert!(candidates.iter().any(|c| c.replacement == "-h"));
        // --h → --help matches too
        let (_, candidates) = CommandCompleter::complete_for_line("--h", 3);
        assert!(candidates.iter().any(|c| c.replacement == "--help"));
    }

    #[test]
    fn completion_pos_inside_multibyte_char_does_not_panic() {
        // When the cursor byte offset lands inside a multi-byte UTF-8 character (e.g. a CJK char),
        // a direct slice panics. After aligning down to a character boundary it should return safely.
        let line = "帮我给a.rs 这个 agent 增加一个dump 功能";
        for pos in 0..=line.len() {
            let _ = CommandCompleter::complete_for_line(line, pos);
        }
    }

    #[test]
    fn skill_reference_completion_lists_skills() {
        // Serialize with tests that change HOME so the expected manifest snapshot
        // and disk-scan completion fallback see the same skill directory.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let (start, candidates) = CommandCompleter::complete_for_line("@skills", 7);
        assert_eq!(start, 0);
        let expected: Vec<String> = crate::ai::skills::load_all_skills()
            .into_iter()
            .map(|s| format!("@skills:{}", s.name))
            .collect();
        assert!(!expected.is_empty(), "no skills available to complete");
        for replacement in expected {
            assert!(
                candidates.iter().any(|c| c.replacement == replacement),
                "missing candidate {replacement}"
            );
        }
    }

    #[test]
    fn skill_reference_completion_triggers_on_short_prefix() {
        // Serialize manifest reads with tests that change HOME.
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // Typing `@ski` (a prefix of "skills") should already trigger and list all skills.
        let (start, candidates) = CommandCompleter::complete_for_line("@ski", 4);
        assert_eq!(start, 0);
        let total = crate::ai::skills::load_all_skills().len();
        assert_eq!(candidates.len(), total);
        // `@sk` (<3 chars) does not trigger, avoiding hijacking plain file-path completion.
        assert!(complete_skill_reference("@sk").is_none());
        // `@skq` is not a prefix of "skills" and does not trigger.
        assert!(complete_skill_reference("@skq").is_none());
    }

    #[test]
    fn skill_reference_completion_filters_by_prefix() {
        let skills = crate::ai::skills::load_all_skills();
        let Some(first) = skills.first() else {
            return;
        };
        // Use the first letter as the filter; every candidate name should pass smart matching (prefix or fuzzy).
        let ch = first.name.chars().next().unwrap();
        let line = format!("@skills:{ch}");
        let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
        assert!(!candidates.is_empty());
        for c in &candidates {
            let name = c.replacement.strip_prefix("@skills:").unwrap();
            assert!(
                CommandCompleter::name_token_match_rank(
                    &ch.to_ascii_lowercase().to_string(),
                    name,
                )
                .is_some(),
                "candidate {name} should match filter {ch}"
            );
        }
    }

    #[test]
    fn skill_reference_completion_ignores_midword_at() {
        // In `foo@skills` the `@` is not preceded by a boundary character, so skill completion must not trigger.
        let result = complete_skill_reference("foo@skills");
        assert!(result.is_none());
    }

    #[test]
    fn skill_reference_completion_filters_without_colon() {
        let skills = crate::ai::skills::load_all_skills();
        let Some(target) = skills.first() else {
            return;
        };
        // Take the first 3 characters of a real skill name as the filter prefix, using the colon-less form `@skill<prefix>`.
        let name_lower = target.name.to_ascii_lowercase();
        let take = name_lower.chars().take(3).collect::<String>();
        if take.chars().count() < 3 {
            return;
        }
        let line = format!("@skill{take}");
        let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
        // The target must remain present, and every result must match the chosen filter.
        assert!(
            candidates
                .iter()
                .any(|c| c.replacement == format!("@skills:{}", target.name)),
            "expected {} in candidates for line {line}",
            target.name
        );
        for c in &candidates {
            let name = c.replacement.strip_prefix("@skills:").unwrap();
            assert!(
                CommandCompleter::name_token_match_rank(&take, name).is_some(),
                "candidate {name} should match filter {take}"
            );
        }
    }

    #[test]
    fn skill_reference_completion_matches_segments() {
        let skills = crate::ai::skills::load_all_skills();
        if !skills.iter().any(|s| s.name == "audit_own_changes") {
            return; // skip when the skill is absent
        }
        // Fuzzy matching: `own` is not a prefix of `audit_own_changes` but hits its second segment boundary.
        let (_, candidates) = CommandCompleter::complete_for_line("@skills:own", 11);
        assert!(
            candidates
                .iter()
                .any(|c| c.replacement == "@skills:audit_own_changes"),
            "expected audit_own_changes for `@skills:own`: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn skill_completion_matches_name_not_description() {
        // Regression: `/skills audit_o` must only hit the name-matched skill (audit_own_changes),
        // never a false match because some skill's description contains words like "audits of" (e.g. TRAE-security-review).
        let line = "/skills audit_o";
        let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
        assert!(
            candidates
                .iter()
                .any(|c| c.replacement == "audit_own_changes"),
            "expected audit_own_changes for `{line}`: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
        for c in &candidates {
            // Every candidate must match `audit_o` by name alone (descriptions must not participate in matching).
            assert!(
                CommandCompleter::name_token_match_rank("audit_o", &c.replacement).is_some(),
                "candidate {} matched via description only",
                c.replacement
            );
        }
    }

    #[test]
    fn remote_skill_candidates_render_name_and_description() {
        // Pure shape behind serve-chat remote completion: empty names drop,
        // empty descriptions render as the bare name, otherwise `name · desc`.
        let candidates = CommandCompleter::skill_candidates_from_name_descriptions(vec![
            ("remote-b".to_string(), "  does things  ".to_string()),
            ("remote-a".to_string(), String::new()),
            ("   ".to_string(), "ignored".to_string()),
        ]);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].replacement, "remote-b");
        assert_eq!(candidates[0].display, "remote-b · does things");
        assert_eq!(candidates[1].replacement, "remote-a");
        assert_eq!(candidates[1].display, "remote-a");
    }

    #[test]
    fn name_token_match_ranks_fuzzy_quality() {
        // Exact prefix stays the strongest tier.
        assert_eq!(
            CommandCompleter::name_token_match_rank("audi", "audit_own_changes"),
            Some(0)
        );
        // Boundary subsequence still matches without segment splitting.
        let boundary = CommandCompleter::name_token_match_rank("own", "audit_own_changes")
            .expect("boundary match should hit");
        assert!(boundary >= 1);
        // Loose subsequences that the old segment matcher rejected also match.
        assert!(CommandCompleter::name_token_match_rank("asc", "async-agent-auditor").is_some());
        // On the same candidate, boundary + consecutive runs rank strictly better
        // (lower) than long-gap matches.
        let strong = CommandCompleter::name_token_match_rank("aud", "async-agent-auditor")
            .expect("strong fuzzy match should hit");
        let loose = CommandCompleter::name_token_match_rank("aci", "async-agent-auditor")
            .expect("loose fuzzy match should hit");
        assert!(strong < loose, "strong {strong} should beat loose {loose}");
        // No subsequence, no match.
        assert_eq!(
            CommandCompleter::name_token_match_rank("zzz", "audit_own_changes"),
            None
        );
    }

    #[test]
    fn fuzzy_match_rejects_unanchored_scattered_matches() {
        // Contiguous substrings match even mid-word (`ync` in `async`).
        assert!(CommandCompleter::fuzzy_match_score("ync", "async-agent-auditor").is_some());
        // Boundary-anchored shorthand still matches (`asc`: `a` at candidate start).
        assert!(CommandCompleter::fuzzy_match_score("asc", "async-agent-auditor").is_some());
        // Single characters behave as plain containment (keeps `@skills:{letter}` filters working).
        assert!(CommandCompleter::fuzzy_match_score("e", "beam-free").is_some());
        // Mid-word start plus scattered rest does not match (the random-bytes noise class).
        assert_eq!(
            CommandCompleter::fuzzy_match_score("fre", "xxfxxrxxe"),
            None
        );
        // ... but the same query hits a genuine contiguous occurrence.
        assert!(CommandCompleter::fuzzy_match_score("fre", "beam-free").is_some());
    }

    #[test]
    fn model_completion_ignores_encrypted_names() {
        // Regression: `fre` matched `gpt-5.6-terra` through bytes inside its
        // encrypted `enc:...` name. Encrypted names must not participate.
        let Some(terra) = crate::ai::model_names::find_by_identifier("gpt-5.6-terra") else {
            return; // skip when the model registry (models/) lacks this model
        };
        assert!(
            CommandCompleter::model_search_fields(terra)
                .iter()
                .all(|field| !field.starts_with("enc:"))
        );
        assert_eq!(CommandCompleter::model_token_match_rank("fre", terra), None);
        // ... while the same model is still reachable by its real key text.
        assert!(CommandCompleter::model_token_match_rank("terra", terra).is_some());
        // ... and genuine `free` models still match via contiguous substring.
        let Some(beam) = crate::ai::model_names::find_by_identifier("beam-free") else {
            return;
        };
        assert!(CommandCompleter::model_token_match_rank("fre", beam).is_some());
    }

    #[test]
    fn skills_completion_orders_prefix_before_fuzzy() {
        let skills = crate::ai::skills::load_all_skills();
        if !skills.iter().any(|s| s.name == "audit_own_changes") {
            return; // skip when the skill is absent
        }
        // `/skills aud`: the exact-prefix skill must outrank the tail-segment fuzzy
        // matches (`agent-sandbox-auditor`, `llm-call-auditor`, ...).
        let line = "/skills aud";
        let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
        assert_eq!(
            candidates.first().map(|c| c.replacement.as_str()),
            Some("audit_own_changes"),
            "expected audit_own_changes first for `{line}`: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn skill_token_filters_parses_variants() {
        // Mid-keyword: list all (empty filter).
        assert_eq!(skill_token_filters("ski"), Some(vec![String::new()]));
        assert_eq!(skill_token_filters("skill"), Some(vec![String::new()]));
        assert_eq!(skill_token_filters("skills"), Some(vec![String::new()]));
        // Colon-less filter: `skillhum` → keyword `skill` + prefix `hum`.
        assert_eq!(
            skill_token_filters("skillhum"),
            Some(vec!["hum".to_string()])
        );
        // Colon filter.
        assert_eq!(
            skill_token_filters("skills:deb"),
            Some(vec!["deb".to_string()])
        );
        // Too short or not a prefix: not recognized.
        assert_eq!(skill_token_filters("sk"), None);
        assert_eq!(skill_token_filters("skq"), None);
    }

    #[test]
    fn direct_model_completion_lists_models() {
        let current = crate::ai::model_names::all()
            .first()
            .map(|m| crate::ai::model_names::model_handle(m))
            .expect("model registry is empty");
        CommandCompleter::set_current_model_hint(&current);

        let (_, candidates) = CommandCompleter::complete_for_line("/model ", 7);

        assert_eq!(
            candidates.first().map(|c| c.replacement.as_str()),
            Some(current.as_str())
        );
    }

    #[test]
    fn model_completion_deep_keeps_prefix_behavior() {
        let (_, candidates) = CommandCompleter::complete_for_line("/model deep", 11);
        let repls: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert!(
            repls.iter().any(|r| r.starts_with("deepseek-")),
            "expected deepseek models for `/model deep`: {:?}",
            repls
        );
    }

    #[test]
    fn model_completion_deep_v_completes_volcano_deepseek() {
        if crate::ai::model_names::find_by_identifier("deepseek-v4-flash-volcano").is_none() {
            return; // skip when the model registry (models/) lacks this model
        }
        let (_, candidates) = CommandCompleter::complete_for_line("/model deep-v", 13);
        let repls: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert!(
            repls.iter().any(|r| r == "deepseek-v4-flash-volcano"),
            "expected volcano deepseek for `/model deep-v`: {:?}",
            repls
        );
        // The volcano deepseek should rank ahead of other deepseek-v4 models (two-segment matching wins).
        let volcano_idx = repls
            .iter()
            .position(|r| r == "deepseek-v4-flash-volcano")
            .expect("volcano deepseek should be a candidate");
        for (idx, r) in repls.iter().enumerate() {
            if r.starts_with("deepseek-v4-") && r.as_str() != "deepseek-v4-flash-volcano" {
                assert!(
                    idx > volcano_idx,
                    "volcano deepseek should rank before other deepseek-v4 models: {:?}",
                    repls
                );
            }
        }
    }

    #[test]
    fn model_completion_glm_v_completes_glm_volcano() {
        if crate::ai::model_names::find_by_identifier("glm-5.2-volcano").is_none() {
            return; // skip when the model registry (models/) lacks this model
        }
        let (_, candidates) = CommandCompleter::complete_for_line("/model glm-v", 12);
        let repls: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert!(
            repls.iter().any(|r| r == "glm-5.2-volcano"),
            "expected glm volcano for `/model glm-v`: {:?}",
            repls
        );
    }

    #[test]
    fn model_completion_deepseek_v4_f_keeps_prefix_behavior() {
        let (_, candidates) = CommandCompleter::complete_for_line("/model deepseek-v4-f", 20);
        let repls: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert!(
            repls.iter().any(|r| r.starts_with("deepseek-v4-flash-")),
            "expected deepseek-v4-flash models for `/model deepseek-v4-f`: {:?}",
            repls
        );
    }

    #[test]
    fn model_completion_includes_effort_subcommand() {
        let (_, candidates) = CommandCompleter::complete_for_line("/model ef", 9);
        assert!(
            candidates.iter().any(|c| c.replacement == "effort"),
            "expected `effort` in candidates: {:?}",
            candidates
                .iter()
                .map(|c| &c.replacement)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn help_completion_lists_topics() {
        let (_, candidates) = CommandCompleter::complete_for_line("/help ", 6);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        for topic in ["cmd", "commands", "shortcuts"] {
            assert!(
                labels.iter().any(|x| x == topic),
                "expected help topic `{}` in candidates: {:?}",
                topic,
                labels
            );
        }
        // Prefix filtering narrows to `shortcuts`.
        let (_, candidates) = CommandCompleter::complete_for_line("/help sh", 8);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert_eq!(labels, vec!["shortcuts"]);
    }

    #[test]
    fn model_completion_includes_current_help_list_subcommands() {
        let (_, candidates) = CommandCompleter::complete_for_line("/model ", 7);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        for sub in ["current", "list", "help", "effort"] {
            assert!(
                labels.iter().any(|x| x == sub),
                "expected subcommand `{}` in candidates: {:?}",
                sub,
                labels
            );
        }
        for removed in ["use", "select", "switch"] {
            assert!(
                !labels.iter().any(|x| x == removed),
                "did not expect removed model alias `{}` in candidates: {:?}",
                removed,
                labels
            );
        }
    }

    #[test]
    fn model_effort_completion_lists_levels() {
        let (start, candidates) = CommandCompleter::complete_for_line("/model effort ", 14);
        assert_eq!(start, 14);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        for level in [
            "minimal", "low", "medium", "high", "xhigh", "max", "auto", "off",
        ] {
            assert!(
                labels.iter().any(|x| x == level),
                "expected level `{}` in candidates: {:?}",
                level,
                labels
            );
        }
    }

    #[test]
    fn model_effort_completion_filters_by_prefix() {
        let (_, candidates) = CommandCompleter::complete_for_line("/model effort m", 15);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert!(labels.iter().any(|x| x == "minimal"));
        assert!(labels.iter().any(|x| x == "medium"));
        assert!(!labels.iter().any(|x| x == "high"));
        assert!(!labels.iter().any(|x| x == "low"));
    }

    #[test]
    fn command_completion_expands_effort_shortcut() {
        let (_, candidates) = CommandCompleter::complete_for_line("/effor", 6);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert!(
            labels.iter().any(|x| x == "/effort"),
            "expected `/effort` for `/effor`: {:?}",
            labels
        );
    }

    #[test]
    fn effort_shortcut_completion_lists_levels() {
        let (start, candidates) = CommandCompleter::complete_for_line("/effort ", 8);
        assert_eq!(start, 8);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        for level in [
            "minimal", "low", "medium", "high", "xhigh", "max", "auto", "off",
        ] {
            assert!(
                labels.iter().any(|x| x == level),
                "expected level `{}` for `/effort `: {:?}",
                level,
                labels
            );
        }
    }

    #[test]
    fn effort_shortcut_completion_filters_by_prefix() {
        let (_, candidates) = CommandCompleter::complete_for_line("/effort h", 9);
        let labels: Vec<_> = candidates.iter().map(|c| c.replacement.clone()).collect();
        assert!(labels.iter().any(|x| x == "high"));
        assert!(!labels.iter().any(|x| x == "low"));
        assert!(!labels.iter().any(|x| x == "auto"));
    }

    #[test]
    fn use_command_completion_expands_command_and_removes_backend() {
        for prefix in ["/us", ":us"] {
            let (_, candidates) = CommandCompleter::complete_for_line(prefix, prefix.len());
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == format!("{}use", &prefix[..1]))
            );
        }
        for prefix in ["/back", ":back", "/backend ", ":backend "] {
            let (_, candidates) = CommandCompleter::complete_for_line(prefix, prefix.len());
            assert!(candidates.is_empty());
        }
    }

    #[test]
    fn use_command_completion_lists_backends_and_filters_prefix() {
        for line in ["/use ", ":use ", "/subagent ", ":subagent "] {
            let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert_eq!(start, line.len());
            let labels: Vec<_> = candidates
                .iter()
                .map(|candidate| candidate.replacement.as_str())
                .collect();
            assert_eq!(labels, ["traecli", "kernel", "codex"]);
        }
        for command in ["/use", ":use", "/subagent", ":subagent"] {
            for (prefix, backend) in [("t", "traecli"), ("co", "codex")] {
                let line = format!("{command} {prefix}");
                let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
                assert_eq!(candidates.len(), 1);
                assert_eq!(candidates[0].replacement, backend);
            }
            let line = format!("{command} codex --mo");
            let (start, candidates) = CommandCompleter::complete_for_line(&line, line.len());
            assert_eq!(start, line.find("--mo").unwrap());
            assert_eq!(candidates.len(), 1);
            assert_eq!(candidates[0].replacement, "--model");
        }
    }

    #[test]
    fn exact_traecli_model_backend_still_completes_when_discovery_fails() {
        crate::ai::tools::task_tools::with_traecli_model_names_for_test(Vec::new(), || {
            for line in [
                "/use traecli",
                ":use traecli",
                "/subagent traecli",
                ":subagent traecli",
            ] {
                let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
                assert_eq!(start, line.find("traecli").unwrap());
                assert_eq!(candidates.len(), 1);
                assert_eq!(candidates[0].display, "traecli");
                assert_eq!(candidates[0].replacement, "traecli ");
            }
        });
    }

    #[test]
    fn use_command_completion_lists_live_traecli_models() {
        crate::ai::tools::task_tools::with_traecli_model_names_for_test(
            vec![
                "GPT-5.5".to_string(),
                "GPT-6.1-Sol".to_string(),
                "Seed-Evolving".to_string(),
            ],
            || {
                for line in ["/use traecli ", ":use traecli "] {
                    let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
                    assert_eq!(start, line.len());
                    let labels: Vec<_> = candidates
                        .iter()
                        .map(|candidate| candidate.replacement.as_str())
                        .collect();
                    assert_eq!(labels, ["GPT-5.5", "GPT-6.1-Sol", "Seed-Evolving"]);
                }
                for line in ["/use traecli", ":use traecli"] {
                    let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
                    assert_eq!(start, line.find("traecli").unwrap());
                    let replacements: Vec<_> = candidates
                        .iter()
                        .map(|candidate| candidate.replacement.as_str())
                        .collect();
                    assert_eq!(
                        replacements,
                        [
                            "traecli GPT-5.5",
                            "traecli GPT-6.1-Sol",
                            "traecli Seed-Evolving"
                        ]
                    );
                }
                for line in ["/subagent traecli ", ":subagent traecli "] {
                    let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
                    assert_eq!(start, line.len());
                    let labels: Vec<_> = candidates
                        .iter()
                        .map(|candidate| candidate.replacement.as_str())
                        .collect();
                    assert_eq!(labels, ["GPT-5.5", "GPT-6.1-Sol", "Seed-Evolving"]);
                }
                for line in ["/subagent traecli", ":subagent traecli"] {
                    let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
                    assert_eq!(start, line.find("traecli").unwrap());
                    let replacements: Vec<_> = candidates
                        .iter()
                        .map(|candidate| candidate.replacement.as_str())
                        .collect();
                    assert_eq!(
                        replacements,
                        [
                            "traecli GPT-5.5",
                            "traecli GPT-6.1-Sol",
                            "traecli Seed-Evolving"
                        ]
                    );
                }
                let line = "/use traecli gpt-6";
                let (_, candidates) = CommandCompleter::complete_for_line(line, line.len());
                assert_eq!(candidates.len(), 1);
                assert_eq!(candidates[0].replacement, "GPT-6.1-Sol");
                // The model fills the final argument, so a fourth token has no candidates.
                let line = "/use traecli GPT-5.5 ";
                assert!(
                    CommandCompleter::complete_for_line(line, line.len())
                        .1
                        .is_empty()
                );
            },
        );
    }

    #[test]
    fn use_command_completion_failed_model_listing_has_no_candidates() {
        crate::ai::tools::task_tools::with_traecli_model_names_for_test(Vec::new(), || {
            for line in [
                "/use traecli ",
                ":use traecli ",
                "/subagent traecli ",
                ":subagent traecli ",
            ] {
                assert!(
                    CommandCompleter::complete_for_line(line, line.len())
                        .1
                        .is_empty()
                );
            }
        });
    }

    #[test]
    fn use_command_completion_uses_active_backend_for_model_only_pick() {
        CommandCompleter::set_current_subagent_backend(BackendId::TRAECLI);
        crate::ai::tools::task_tools::with_traecli_model_names_for_test(
            vec!["worker-model".to_owned()],
            || {
                for line in ["/subagent --model worker", ":subagent --model worker"] {
                    let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
                    assert_eq!(start, line.find("worker").unwrap());
                    assert_eq!(candidates.len(), 1);
                    assert_eq!(candidates[0].replacement, "worker-model");
                }
                let line = "/use --model worker";
                assert!(
                    CommandCompleter::complete_for_line(line, line.len())
                        .1
                        .is_empty()
                );
            },
        );
        CommandCompleter::set_current_subagent_backend(BackendId::KERNEL);
    }

    #[test]
    fn kernel_backend_completion_lists_registry_models() {
        let first_handle = crate::ai::model_names::all()
            .first()
            .map(|model| crate::ai::model_names::model_handle(model))
            .expect("model registry must contain at least one model");
        for line in [
            "/use kernel",
            ":use kernel",
            "/subagent kernel",
            ":subagent kernel",
        ] {
            let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert_eq!(start, line.find("kernel").unwrap());
            assert!(!candidates.is_empty(), "{line}");
            assert!(
                candidates
                    .iter()
                    .all(|candidate| candidate.replacement.starts_with("kernel ")),
                "{line}"
            );
        }
        // After the separating space the candidates are bare, typeable model
        // selectors: encrypted registry names never surface, and no selector
        // repeats.
        for line in [
            "/use kernel ",
            ":use kernel ",
            "/subagent kernel ",
            ":subagent kernel ",
            "/use kernel --model ",
            "/subagent kernel --model ",
        ] {
            let (start, candidates) = CommandCompleter::complete_for_line(line, line.len());
            assert_eq!(start, line.len());
            assert!(!candidates.is_empty(), "{line}");
            assert!(
                candidates
                    .iter()
                    .all(|candidate| candidate.replacement == candidate.display),
                "{line}"
            );
            assert!(
                candidates
                    .iter()
                    .all(|candidate| !candidate.replacement.starts_with("enc:")),
                "{line}"
            );
            let mut unique = rust_tools::commonw::FastSet::default();
            assert!(
                candidates
                    .iter()
                    .all(|candidate| unique.insert(candidate.replacement.clone())),
                "{line}"
            );
            assert!(
                candidates
                    .iter()
                    .any(|candidate| candidate.replacement == first_handle),
                "{line}"
            );
        }
        // The third token filters the kernel registry, not TraeCLI discovery.
        let probe = first_handle;
        let line = format!("/subagent kernel {probe}");
        let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.replacement == probe),
            "{line}"
        );
    }

    #[test]
    fn kernel_completion_selectors_resolve_back_to_themselves() {
        let (_, candidates) = CommandCompleter::complete_for_line("/subagent kernel ", 17);
        assert!(!candidates.is_empty());
        for candidate in candidates {
            assert_eq!(
                crate::ai::models::determine_model(&candidate.replacement),
                candidate.replacement,
                "completion selector must be accepted verbatim by /subagent"
            );
        }
    }

    #[test]
    fn model_removed_alias_completion_lists_no_models() {
        let (_, candidates) = CommandCompleter::complete_for_line("/model use ", 11);
        assert!(
            candidates.is_empty(),
            "did not expect model candidates after removed `/model use` alias"
        );
    }

    #[test]
    fn file_completion_suggests_absolute_image_path() {
        let dir = std::env::temp_dir().join(format!("ai-complete-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("shot.png");
        std::fs::write(&image, b"fake").unwrap();
        let line = format!("@{}", dir.join("sh").display());

        let (start, candidates) = CommandCompleter::complete_for_line(&line, line.len());

        assert_eq!(start, 0);
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.replacement == format!("@{}", image.display()))
        );
    }

    #[test]
    fn file_completion_quotes_paths_with_spaces() {
        let dir = std::env::temp_dir().join(format!("ai complete {}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("error shot.png");
        std::fs::write(&image, b"fake").unwrap();
        let line = format!("@\"{}/err", dir.display());

        let (_, candidates) = CommandCompleter::complete_for_line(&line, line.len());

        assert!(
            candidates
                .iter()
                .any(|candidate| { candidate.replacement == format!("@\"{}\"", image.display()) })
        );
    }

    #[test]
    fn relative_navigation_candidates_are_prioritized() {
        let candidates = complete_path_fragment(".", None);

        assert!(candidates.len() >= 2);
        assert_eq!(candidates[0], "@./");
        assert_eq!(candidates[1], "@../");
    }

    #[test]
    fn hidden_toggle_candidate_is_offered_for_current_directory() {
        let candidates = complete_path_fragment("./", None);

        assert!(candidates.iter().any(|candidate| candidate == "@./."));
    }
}

#[cfg(test)]
mod reply_reference_tests {
    use super::*;
    #[test]
    fn reply_reference_completion_inserts_canonical_token_and_preview() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        CommandCompleter::set_reply_candidates(vec![
            (42, "recent conclusion preview".into()),
            (7, "earlier conclusion".into()),
        ]);
        let (start, candidates) =
            CommandCompleter::complete_for_line("Explain @reply:m4", "Explain @reply:m4".len());
        assert_eq!(start, 8);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].replacement, "@reply:m42");
        assert!(candidates[0].display.contains("recent conclusion preview"));
        CommandCompleter::set_reply_candidates(Vec::new());
    }
}
