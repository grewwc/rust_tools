use std::{
    io::Write,
    path::{Path, PathBuf},
};

use crate::ai::provider::ReasoningEffort;
use crate::ai::shell_quote::shell_single_quote;
use crate::ai::tools::task_tools::{
    Descriptor, ModelDiscoveryKind, backend_model_names, backends::backend_registry,
};
use crate::commonw::utils::expanduser;
use crate::terminalw::parser::Parser as TermParser;
use rust_tools::commonw::FastMap;

/// Parsed CLI argument struct.
#[derive(Debug, Clone)]
pub(super) struct ParsedCli {
    pub(super) model: Option<String>,
    pub(super) agent: Option<String>,
    pub(super) clear: bool,
    pub(super) new_session: bool,
    pub(super) resume: bool,
    pub(super) session: Option<String>,
    pub(super) auto_talk: bool,
    pub(super) talk_poll_secs: u64,
    pub(super) talk_max_turns: u32,
    pub(super) talk_idle_secs: u64,
    pub(super) files: String,
    /// Existing, absolute directories added to this run's writable roots.
    /// These travel with `App` snapshots; serve treats them as daemon defaults.
    pub(super) add_dirs: Vec<PathBuf>,
    /// Persisted session grants loaded at session restore; not a startup flag.
    pub(super) session_add_dirs: Vec<PathBuf>,
    pub(super) args: Vec<String>,
    pub(super) list_tools: bool,
    pub(super) list_mcp_tools: bool,
    pub(super) list_skills: bool,
    pub(super) list_agents: bool,
    pub(super) no_skills: bool,
    /// Startup opt-out of the pure agent. `--no-pure` ignores a persisted
    /// `ai.prompt.pure_mode = true` startup default for one run; `--pure` is a
    /// shortcut that selects the pure agent (`cli.agent`) directly.
    pub(super) no_pure: bool,
    pub(super) mcp_config: String,
    pub(super) help: bool,
    /// --version: print the version and exit (purely local, no LLM).
    pub(super) version: bool,
    /// Whether to stay in the interactive REPL after consuming the CLI prompt.
    /// Enabled via `--interactive` / `-i`; when combined with `-ns`, every later
    /// turn continues with notebook retrieval Q&A.
    pub(super) interactive: bool,
    /// Whether this invocation runs one positional prompt and exits. Cached at
    /// parse time for the one-shot reasoning-effort default; forked child apps
    /// clear it because delegated work resolves its own defaults.
    pub(super) one_shot_prompt: bool,
    /// Session-level override of the reasoning effort tier. Semantics:
    /// - `None`: resolve the default from the active agent and model registry;
    /// - `Some(Some(level))`: request that `ReasoningEffort` tier;
    /// - `Some(None)`: request thinking off. `request::thinking::resolve_thinking`
    ///   uses real wire switches; `request::reasoning::resolve_reasoning_effort`
    ///   emits "none" for thinking-enabled models whose dialect supports it.
    ///   Models without an off control keep their normal thinking policy.
    ///
    /// Both `/model effort <x>` and `--reasoning-effort` write to this field.
    pub(super) reasoning_effort_override: Option<Option<ReasoningEffort>>,
    /// Recovery override that bypasses normal thinking detection for this turn.
    /// The dialect's declared off capability controls the wire effect. Restored
    /// at turn end.
    pub(super) thinking_disabled_override: bool,
    /// Adaptive `max_tokens` override for truncation retries. An empty,
    /// length-limited response with no text or tool calls and zero reported
    /// completion tokens triggers an adjustment for the next attempt. The
    /// override is restored at turn end.
    /// - `None`: use the cap computed from the model and prompt budget;
    /// - `Some(n)`: replace that cap when the model declares an output limit.
    pub(super) max_tokens_override: Option<u32>,
    /// Whether to search only memo-category records.
    /// Enabled via `--note-search` / `-ns`, for quickly finding content the user
    /// recorded manually (screenshots, notes, etc.).
    /// Defaults to false, i.e. the normal knowledge recall flow.
    pub(super) note_search: bool,
    /// Quickly save a memo to the knowledge base.
    /// Content given via `--note` or `-n`; exits right after saving.
    pub(super) note: Option<String>,
    /// Whether `--note` / `-n` was passed (even without text, e.g. to save only a
    /// clipboard image).
    pub(super) note_flag: bool,
    /// Query used to match memos for deletion, via `--note-delete` / `-nd`.
    pub(super) note_delete: Option<String>,
    /// Memo to edit, via `--note-edit` / `-ne <description>`: AI matches it, then
    /// it is rewritten in an editor.
    pub(super) note_edit: Option<String>,
    /// AI-driven knowledge base consolidation: read all entries → model analysis
    /// → perform consolidation.
    pub(super) consolidate_knowledge: bool,
    /// Distill a session archive zip into knowledge entries and exit.
    /// Enabled via `--distill-session <zip|session-id>`; requires model-backed verification.
    pub(super) distill_session: Option<String>,
    /// With `--distill-session`: extract and verify without writing.
    pub(super) distill_dry_run: bool,
    /// With `--distill-session`: max entries to distill (default: 20).
    pub(super) distill_limit: usize,
    pub(super) generate_completions: bool,
    /// Whether to run in background mode (`--background` / `-bg`).
    /// In background mode the terminal is detached, full output is written to
    /// `<sessionid>.log` in the current directory, and the agent is instructed
    /// not to stop until the task completes.
    /// Can be combined with a positional argument (task description); if none is
    /// given, multi-line input is read interactively before daemonize as the
    /// task description.
    pub(super) background: bool,
    /// --stop <session-id>: send SIGTERM to the background task's process to stop
    /// it. Background mode writes a <sessionid>.pid file in the current directory;
    /// --stop reads it and kills the process.
    pub(super) stop_session: Option<String>,
    /// Whether to run in HTTP serve mode (`--serve`).
    pub(super) serve: bool,
    /// Whether to run the interactive serve client (`--serve-chat`).
    pub(super) serve_chat: bool,
    /// Whether to only list remote sessions and exit (`--serve-sessions`).
    pub(super) serve_sessions: bool,
    /// Bind address override for `--serve-bind` (empty = config/default).
    pub(super) serve_bind: String,
    /// PEM certificate chain for optional HTTPS serve mode.
    pub(super) serve_tls_cert: String,
    /// PEM private key for optional HTTPS serve mode.
    pub(super) serve_tls_key: String,
    /// Private CA certificate trusted by serve clients.
    pub(super) serve_ca_cert: String,
    /// Whether to initialize or refresh the managed serve TLS certificate.
    pub(super) serve_tls_init: bool,
    /// Whether to start the serve daemon in the background (`--serve-start`).
    pub(super) serve_start: bool,
    /// Whether to stop the serve daemon (`--serve-stop`).
    pub(super) serve_stop: bool,
    /// Whether to restart the serve daemon (`--serve-restart`).
    pub(super) serve_restart: bool,
    /// Whether to report the serve daemon status (`--serve-status`).
    pub(super) serve_status: bool,
}

/// List of `a` internal "/" / ":" commands, used for shell completion.
const INTERNAL_COMMANDS: &[&str] = &[
    "/add-dir",
    ":add-dir",
    "/help",
    ":help",
    "/h",
    ":h",
    "/history",
    ":history",
    "/usage",
    ":usage",
    "/share",
    ":share",
    "/git",
    ":git",
    "/memo",
    ":memo",
    "/export",
    ":export",
    "/import",
    ":import",
    "/export-md",
    ":export-md",
    "/model",
    ":model",
    "/use",
    ":use",
    "/subagent",
    ":subagent",
    "/reset",
    ":reset",
    "/audit",
    ":audit",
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
    "/mark",
    ":mark",
    "/unmark",
    ":unmark",
    "/proc",
    ":proc",
];

const FILES_USAGE: &str = "input file names (repeat -f or use comma-separated list)";
const ADD_DIR_USAGE: &str = "append an existing directory to writable roots for this run (serve: daemon default); repeat --add-dir DIR for multiple projects (cwd unchanged)";
const NOTE_SEARCH_USAGE: &str = "search knowledge base (memo category); with a positional query answer once, without it enter interactive memo search";
const GENERATE_COMPLETIONS_USAGE: &str =
    "generate shell completions for bash, zsh, or fish (includes subagent backends and models)";
const COMPLETE_SUBAGENT_MODELS_FLAG: &str = "--complete-subagent-models";
const REASONING_EFFORT_USAGE: &str = "reasoning effort: minimal | low | medium | high | xhigh | max | off (clears default; support depends on the selected model)";

fn build_cli_parser() -> TermParser {
    let mut parser = TermParser::new();
    register_cli_flags(&mut parser);
    parser
}

fn register_cli_flags(parser: &mut TermParser) {
    parser.add_string("add-dir", "", ADD_DIR_USAGE);
    parser.add_bool(
        "clear",
        false,
        "clear specified session history (use with --session)",
    );
    parser.add_bool(
        "new-session",
        false,
        "force creating a new session and skip suspended-session auto resume",
    );
    parser.add_bool(
        "resume",
        false,
        "resume the suspended session bound to the current terminal",
    );
    parser.add_bool("list-tools", false, "list builtin tools and exit");
    parser.add_bool("list-mcp-tools", false, "list mcp tools and exit");
    parser.alias("list-mcp-servers", "list-mcp-tools");
    parser.add_bool("list-skills", false, "list skills and exit");
    parser.add_bool("list-agents", false, "list available agents and exit");
    parser.add_bool("no-skills", false, "disable loading all skills");
    parser.add_bool(
        "pure",
        false,
        "start with the pure agent: minimal system prompt, same as --agent pure (persist with ai.prompt.pure_mode = true)",
    );
    parser.add_bool(
        "no-pure",
        false,
        "ignore the ai.prompt.pure_mode startup default for this run",
    );
    parser.add_bool("help", false, "print help");
    parser.add_bool("version", false, "print version and exit");
    parser.add_bool(
        "interactive",
        false,
        "stay in REPL after the initial CLI prompt",
    );
    parser.add_bool(
        "consolidate-knowledge",
        false,
        "AI-driven consolidation of all knowledge entries",
    );
    parser.add_string(
        "distill-session",
        "",
        "distill a session ZIP archive or complete local session ID into knowledge entries and exit",
    );
    parser.add_bool(
        "distill-dry-run",
        false,
        "with --distill-session: extract and verify without writing",
    );
    parser.add_string(
        "distill-limit",
        "",
        "with --distill-session: max entries to distill (default: 20)",
    );
    parser.add_bool("note-search", false, NOTE_SEARCH_USAGE);
    parser.add_bool("generate-completions", false, GENERATE_COMPLETIONS_USAGE);
    parser.add_bool(
        "background",
        false,
        "run in background: detach from terminal, log output to <sessionid>.log, and keep running after the shell exits (alias: -bg)",
    );
    parser.alias("bg", "background");
    parser.alias("i", "interactive");
    parser.alias("new", "new-session");
    parser.alias("r", "resume");
    parser.alias("ns", "note-search");
    parser.alias("h", "help");

    parser.add_string(
        "stop",
        "",
        "stop a background session by session id (e.g. a --stop <sessionid>)",
    );
    parser.add_bool(
        "serve",
        false,
        "run in HTTP serve mode (local API for phone/remote client)",
    );
    parser.add_bool(
        "serve-chat",
        false,
        "open an interactive chat against a running --serve instance",
    );
    parser.add_bool(
        "serve-sessions",
        false,
        "list remote sessions on a running --serve instance and exit (non-interactive)",
    );
    parser.add_string(
        "serve-bind",
        "",
        "server listen address, or HTTP(S) base URL for serve clients (default from ai.serve.bind)",
    );
    parser.add_string(
        "serve-tls-cert",
        "",
        "PEM certificate chain for HTTPS serve mode (requires --serve-tls-key)",
    );
    parser.add_string(
        "serve-tls-key",
        "",
        "PEM private key for HTTPS serve mode (requires --serve-tls-cert)",
    );
    parser.add_string(
        "serve-ca-cert",
        "",
        "PEM CA certificate trusted by --serve-chat/--serve-sessions",
    );
    parser.add_bool(
        "serve-tls-init",
        false,
        "generate or refresh managed HTTPS certificates without replacing the existing CA",
    );
    parser.add_bool(
        "serve-start",
        false,
        "start the --serve HTTP daemon in the background (pid file + log under the config dir)",
    );
    parser.add_bool(
        "serve-stop",
        false,
        "stop the background --serve daemon (SIGTERM, SIGKILL fallback)",
    );
    parser.add_bool(
        "serve-restart",
        false,
        "restart the background --serve daemon (reuses the previous bind unless --serve-bind is given)",
    );
    parser.add_bool(
        "serve-status",
        false,
        "report whether the background --serve daemon is running (pid + /healthz check)",
    );
    parser.add_string("model", "", "model name");
    parser.alias("m", "model");
    parser.add_string("agent", "", "agent name");
    parser.alias("a", "agent");
    parser.add_bool(
        "sharp",
        false,
        "use sharp agent with low reasoning effort (shortcut for --agent sharp --reasoning-effort low)",
    );
    parser.alias("s", "sharp");
    parser.add_string("session", "", "session id");
    parser.alias("ss", "session");
    parser.add_bool(
        "auto-talk",
        false,
        "headless bot loop: poll the talk inbox and auto-reply (requires --session)",
    );
    parser.add_string(
        "talk-poll",
        "",
        "with --auto-talk: inbox poll interval in seconds (default: 5)",
    );
    parser.add_string(
        "talk-max-turns",
        "",
        "with --auto-talk: max model turns before exiting (default: 30)",
    );
    parser.add_string(
        "talk-idle",
        "",
        "with --auto-talk: exit after this many seconds without new mail (default: 180)",
    );
    parser.add_string("files", "", FILES_USAGE);
    parser.alias("f", "files");
    parser.add_string("mcp-config", "", "mcp config json path override");
    parser.add_string("reasoning-effort", "", REASONING_EFFORT_USAGE);
    parser.alias("re", "reasoning-effort");

    parser.add_string("note", "", "save text as memo to knowledge base and exit");
    parser.alias("n", "note");
    parser.add_string(
        "note-delete",
        "",
        "describe a memo to delete; AI matches it, confirm to delete",
    );
    parser.alias("nd", "note-delete");
    parser.add_string(
        "note-edit",
        "",
        "describe a memo to edit; AI matches it, edit in editor and save",
    );
    parser.alias("ne", "note-edit");
}

fn rewrite_legacy_session_aliases(argv: &mut [String]) {
    for arg in argv {
        // A local command's terminator ends the CLI option region too.
        if arg == "--" {
            break;
        }
        if let Some(suffix) = arg.strip_prefix("--ss").or_else(|| arg.strip_prefix("-ss"))
            && (suffix.is_empty() || suffix.starts_with('='))
        {
            *arg = format!("--session{suffix}");
        }
    }
}

/// How a registered `a` option consumes the tokens after it. Derived from the
/// parser registry (`collect_completion_info`), so argv pre-processing and
/// flag registration share one source instead of drifting apart.
#[derive(Clone, Copy)]
enum CliOptionKind {
    /// Boolean flag: claims no value.
    Flag,
    /// Value flag (`--model x`): claims the next non-`-` token, matching
    /// terminalw's key/value pairing.
    Value,
    /// `--files`/`-f`: also claims following existing file specs, matching the
    /// CLI-level grammar in `normalize_files_flags`.
    Files,
}

/// Every registered flag name and alias mapped to its kind.
fn cli_option_kinds(parser: &TermParser) -> FastMap<String, CliOptionKind> {
    let mut kinds = FastMap::default();
    for (name, ty, _, aliases) in parser.collect_completion_info() {
        let kind = if ty == "bool" {
            CliOptionKind::Flag
        } else if name == "files" {
            CliOptionKind::Files
        } else {
            CliOptionKind::Value
        };
        kinds.insert(name.clone(), kind);
        for alias in aliases {
            kinds.insert(alias, kind);
        }
    }
    kinds
}

/// The registered option a token spells, if any. `-` alone and non-dash
/// tokens are not options.
fn option_token_kind(tok: &str, kinds: &FastMap<String, CliOptionKind>) -> Option<CliOptionKind> {
    if !tok.starts_with('-') || tok.len() <= 1 {
        return None;
    }
    let bare = tok.trim_start_matches('-');
    let bare = bare.split('=').next().unwrap_or(bare);
    kinds.get(bare).copied()
}

/// True when `tok` (ignoring any `=value` suffix) is a dash-flag the slash
/// command owns itself. Such tokens are never `a` options even if a global
/// alias collides: `-s` behind `/changes` is `--stat`, not `--sharp`.
fn is_reserved_command_flag(tok: &str, reserved: &[&str]) -> bool {
    if !tok.starts_with('-') || tok.len() <= 1 {
        return false;
    }
    let bare = tok.split('=').next().unwrap_or(tok);
    reserved.contains(&bare)
}

/// Index of the first local-command token. A token claimed as a preceding
/// option's value is part of that option, never a command start: in
/// `a --model /sessions list`, `/sessions` is the model value. The claim rules
/// mirror terminalw's pairing: a pending value flag waits for the next
/// non-`-` token, a bool claims nothing, and an inline `=` value settles the
/// pending key. When no command start is found, `protect_slash_command_args`
/// leaves its input unchanged.
fn find_command_start(argv: &[String], kinds: &FastMap<String, CliOptionKind>) -> Option<usize> {
    let mut expecting_value = false;
    for (i, tok) in argv.iter().enumerate() {
        if expecting_value && !tok.starts_with('-') {
            expecting_value = false;
            continue;
        }
        if tok.starts_with('-') && tok.len() > 1 {
            let bare = tok.trim_start_matches('-');
            let bare = bare.split('=').next().unwrap_or(bare);
            match kinds.get(bare) {
                Some(CliOptionKind::Flag) => {}
                _ => expecting_value = !tok.contains('='),
            }
            continue;
        }
        if crate::ai::driver::commands::is_local_command_start(tok) {
            return Some(i);
        }
    }
    None
}

/// Once the argument stream reaches a local command (`/sessions ...`,
/// `:bg ...`), the remainder is command text owned by the command dispatcher.
/// terminalw's argv parser would otherwise fold unregistered `--flag` tokens
/// into `-flag` positionals (e.g. `/sessions delete <id> --prefix` arriving as
/// `-prefix`), silently breaking the command. The command region is therefore
/// joined into one argv element: it does not start with `-`, so terminalw
/// classifies it as a single positional and never inspects its interior.
///
/// Registered `a` options are extracted from that region first and re-appended
/// after the joined element, so `a`'s own flags keep working on either side of
/// the command (`a /sessions list --model x` still selects the model) while
/// unknown flags stay verbatim with the command. Option names match exactly;
/// a bool cluster such as `-hi` behind the command passes through as command
/// text. Tokens the command owns itself (`commands::local_command_reserved_flags`,
/// e.g. `-s` behind `/changes`) are never extracted even when a global alias
/// collides. Folding the region keeps each command value-flag argument
/// (`commands::local_command_value_flags`) as one word, since the command's
/// own parser re-tokenizes the folded text.
fn protect_slash_command_args(argv: &mut Vec<String>, kinds: &FastMap<String, CliOptionKind>) {
    let Some(idx) = find_command_start(argv, kinds) else {
        return;
    };
    let reserved = crate::ai::driver::commands::local_command_reserved_flags(&argv[idx]);
    let value_flags = crate::ai::driver::commands::local_command_value_flags(&argv[idx]);
    let mut command_text: Vec<&str> = Vec::new();
    let mut extracted: Vec<String> = Vec::new();
    let mut i = idx;
    while i < argv.len() {
        let tok = argv[i].as_str();
        // The command's own terminator makes the remaining tokens opaque data.
        if tok == "--" {
            command_text.extend(argv[i..].iter().map(String::as_str));
            break;
        }
        if is_reserved_command_flag(tok, reserved) {
            command_text.push(tok);
            i += 1;
            continue;
        }
        let Some(kind) = option_token_kind(tok, kinds) else {
            command_text.push(tok);
            i += 1;
            continue;
        };
        i += 1;
        extracted.push(tok.to_string());
        match kind {
            CliOptionKind::Flag => {}
            CliOptionKind::Value => {
                if !tok.contains('=')
                    && let Some(next) = argv.get(i)
                {
                    if !next.starts_with('-') {
                        extracted.push(next.clone());
                        i += 1;
                    }
                }
            }
            CliOptionKind::Files => {
                if !tok.contains('=')
                    && let Some(next) = argv.get(i)
                    && next != "--"
                {
                    extracted.push(next.clone());
                    i += 1;
                }
                while let Some(next) = argv.get(i) {
                    if !file_spec_exists(next) {
                        break;
                    }
                    extracted.push(next.clone());
                    i += 1;
                }
            }
        }
    }
    let joined = render_command_line(&command_text, value_flags);
    argv.truncate(idx);
    argv.push(joined);
    argv.extend(extracted);
}

/// Render command-region argv tokens as command text.
///
/// Tokens are folded with single spaces, so word boundaries inside an argv
/// element survive only where the command reads a *quoted* line: the value of
/// a `value_flags` entry is therefore emitted double-quoted (with `"` and `\`
/// escaped) when its text would otherwise split or escape. An inline
/// `--flag=value` token quotes only the part after `=`, because the command
/// recognises the option by that literal prefix. Everything else
/// stays byte-identical, preserving the free-text contract where a multi-word
/// argv element is flattened into ordinary words. A one-element region is a
/// caller-supplied command line already (`serve-chat` and a fully quoted
/// shell argument both arrive this way) and is emitted verbatim.
fn render_command_line(tokens: &[&str], value_flags: &[&str]) -> String {
    let mut line = String::new();
    let mut after_value_flag = false;
    for (i, token) in tokens.iter().enumerate() {
        if i > 0 {
            line.push(' ');
        }
        // Only the value after `=` is quoted: quoting `--message=...` as a
        // whole would hide the flag from the command's own parser.
        let inline_value = value_flags.iter().find_map(|flag| {
            (token.len() > flag.len()
                && token.starts_with(flag)
                && token.as_bytes()[flag.len()] == b'=')
                .then(|| &token[flag.len() + 1..])
        });
        let (prefix, value, is_value) = match inline_value {
            Some(value) => (&token[..token.len() - value.len()], value, true),
            None => ("", *token, tokens.len() > 1 && after_value_flag),
        };
        if is_value && needs_command_line_quotes(value) {
            line.push_str(prefix);
            line.push('"');
            for c in value.chars() {
                if matches!(c, '"' | '\\') {
                    line.push('\\');
                }
                line.push(c);
            }
            line.push('"');
        } else {
            line.push_str(token);
        }
        after_value_flag = value_flags.contains(token);
    }
    line
}

/// True when a bare token would not survive `split_quoted_args` unchanged.
fn needs_command_line_quotes(token: &str) -> bool {
    token.is_empty()
        || token
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '"' | '\'' | '\\'))
}

fn file_spec_exists(raw: &str) -> bool {
    let raw = raw.trim();
    if raw.is_empty() || raw.starts_with('-') {
        return false;
    }
    if raw.contains(',') {
        let mut saw_any = false;
        for part in raw.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            saw_any = true;
            let expanded = expanduser(part);
            if !Path::new(expanded.as_ref()).exists() {
                return false;
            }
        }
        return saw_any;
    }
    let expanded = expanduser(raw);
    Path::new(expanded.as_ref()).exists()
}

fn normalize_files_flags(argv: Vec<String>) -> Vec<String> {
    let mut normalized = Vec::with_capacity(argv.len());
    let mut collected_files: Vec<String> = Vec::new();
    let mut idx = 0usize;

    while idx < argv.len() {
        let arg = &argv[idx];
        if let Some(value) = arg.strip_prefix("--files=") {
            if !value.trim().is_empty() {
                collected_files.push(value.to_string());
            }
            idx += 1;
            while idx < argv.len() && file_spec_exists(&argv[idx]) {
                collected_files.push(argv[idx].clone());
                idx += 1;
            }
            continue;
        }
        if let Some(value) = arg.strip_prefix("-f=") {
            if !value.trim().is_empty() {
                collected_files.push(value.to_string());
            }
            idx += 1;
            while idx < argv.len() && file_spec_exists(&argv[idx]) {
                collected_files.push(argv[idx].clone());
                idx += 1;
            }
            continue;
        }
        if arg == "--files" || arg == "-f" {
            if let Some(value) = argv.get(idx + 1) {
                collected_files.push(value.clone());
                idx += 2;
                while idx < argv.len() && file_spec_exists(&argv[idx]) {
                    collected_files.push(argv[idx].clone());
                    idx += 1;
                }
            } else {
                normalized.push("--files".to_string());
                idx += 1;
            }
            continue;
        }
        normalized.push(arg.clone());
        idx += 1;
    }

    if !collected_files.is_empty() {
        normalized.push("--files".to_string());
        normalized.push(collected_files.join(","));
    }
    normalized
}

fn normalize_cli_argv(raw: &[String], kinds: &FastMap<String, CliOptionKind>) -> Vec<String> {
    let mut argv = if raw.len() > 1 {
        raw[1..].to_vec()
    } else {
        Vec::new()
    };
    rewrite_legacy_session_aliases(&mut argv);
    // Runs first: `normalize_files_flags` re-emits collected file specs as a
    // trailing `--files <value>` pair, and the command-boundary split must not
    // absorb that pair into the command text. Option-value skipping in
    // `find_command_start` keeps `/`-path flag values from being mistaken for
    // command starts.
    protect_slash_command_args(&mut argv, kinds);
    normalize_files_flags(argv)
}

/// Collect repeatable directory options before terminalw folds repeated string flags.
/// The verbatim prompt and folded local-command body never enter this option scan.
fn extract_add_dir_args(argv: &mut Vec<String>) -> Result<Vec<PathBuf>, String> {
    let mut remaining = Vec::with_capacity(argv.len());
    let mut directories = Vec::new();
    let mut idx = 0;
    while idx < argv.len() {
        let arg = &argv[idx];
        let inline = arg
            .strip_prefix("--add-dir=")
            .or_else(|| arg.strip_prefix("-add-dir="));
        let value = if let Some(value) = inline {
            idx += 1;
            value
        } else if arg == "--add-dir" || arg == "-add-dir" {
            let value = argv
                .get(idx + 1)
                .filter(|value| !value.starts_with('-'))
                .ok_or("--add-dir requires a directory path (repeat --add-dir DIR for multiple directories)")?;
            idx += 2;
            value.as_str()
        } else {
            remaining.push(arg.clone());
            idx += 1;
            continue;
        };
        if value.trim().is_empty() {
            return Err("--add-dir requires a non-empty directory path".to_string());
        }
        directories.push(PathBuf::from(value));
    }
    *argv = remaining;
    Ok(directories)
}

impl ParsedCli {
    /// Whether this invocation runs a single positional prompt and exits.
    ///
    /// `-ns` without substantive query content automatically enters interactive
    /// memo search instead of a one-shot retrieval.
    pub(super) fn one_shot_prompt_mode(&self) -> bool {
        !self.interactive
            && !self.args.is_empty()
            && !(self.note_search && !self.args.iter().any(|arg| !arg.trim().is_empty()))
    }

    /// Resolve once against the startup cwd; later `/cd` calls never rebase these roots.
    pub(super) fn validate_add_dirs(&mut self) -> Result<(), String> {
        if self.add_dirs.is_empty() {
            return Ok(());
        }
        crate::ai::write_roots::require_user_grant_origin()
            .map_err(|error| format!("--add-dir {error}"))?;
        let cwd = crate::ai::driver::runtime_ctx::effective_cwd()
            .map_err(|error| format!("--add-dir cannot resolve the working directory: {error}"))?;
        let mut roots = Vec::with_capacity(self.add_dirs.len());
        for directory in &self.add_dirs {
            let root = crate::ai::write_roots::resolve_directory(directory, &cwd)
                .map_err(|error| format!("--add-dir {error}"))?;
            if !roots.contains(&root) {
                roots.push(root);
            }
        }
        crate::ai::write_roots::validate_root_limits(&roots)
            .map_err(|error| format!("--add-dir {error}"))?;
        self.add_dirs = roots;
        Ok(())
    }
}

impl Default for ParsedCli {
    fn default() -> Self {
        Self {
            model: None,
            agent: None,
            clear: false,
            new_session: false,
            resume: false,
            session: None,
            auto_talk: false,
            talk_poll_secs: 5,
            talk_max_turns: 30,
            talk_idle_secs: 180,
            files: String::new(),
            add_dirs: Vec::new(),
            session_add_dirs: Vec::new(),
            args: Vec::new(),
            list_tools: false,
            list_mcp_tools: false,
            list_skills: false,
            list_agents: false,
            no_skills: false,
            no_pure: false,
            mcp_config: String::new(),
            help: false,
            version: false,
            interactive: false,
            one_shot_prompt: false,
            reasoning_effort_override: None,
            thinking_disabled_override: false,
            max_tokens_override: None,
            note_search: false,
            note: None,
            note_flag: false,
            note_delete: None,
            note_edit: None,
            consolidate_knowledge: false,
            distill_session: None,
            distill_dry_run: false,
            distill_limit: 20,
            generate_completions: false,
            background: false,
            stop_session: None,
            serve: false,
            serve_chat: false,
            serve_sessions: false,
            serve_bind: String::new(),
            serve_tls_cert: String::new(),
            serve_tls_key: String::new(),
            serve_ca_cert: String::new(),
            serve_tls_init: false,
            serve_start: false,
            serve_stop: false,
            serve_restart: false,
            serve_status: false,
        }
    }
}

/// Index where the verbatim tail starts: the element after the first `--` in
/// `argv[1..]`. `argv[0]` is the program name and never terminates options.
/// `None` means no terminator was given.
///
/// A local command owns its whole tail: `/ss mark -- last important` hands its
/// `--` to the command's own parser, so a terminator at or after
/// `command_start` (an index into `argv[1..]`, as `find_command_start`
/// returns) is command text rather than `a`'s terminator.
fn verbatim_tail_start(argv: &[String], command_start: Option<usize>) -> Option<usize> {
    // `command_start` counts from `argv[1]`, so the command token itself sits
    // at absolute index `command_start + 1`.
    let end = command_start.map_or(argv.len(), |start| start + 1);
    argv[1..end]
        .iter()
        .position(|arg| arg == "--")
        .map(|offset| offset + 2)
}

/// Parse CLI arguments with terminalw::Parser.
///
/// A `--` terminator ends option parsing. Everything after it is prompt text
/// and reaches `args` byte for byte, bypassing quote stripping, option
/// pairing, and `--key=value` splitting. `serve-chat` relies on this so a
/// client's line becomes the turn's input exactly as it was sent.
///
/// A local command (`/ss mark -- last`) owns everything from its first token
/// onward, so a `--` inside that region is command syntax, never a terminator.
pub(super) fn try_parse_cli_args(args: impl Iterator<Item = String>) -> Result<ParsedCli, String> {
    let raw: Vec<String> = args.collect();
    if raw.is_empty() {
        return Ok(ParsedCli::default());
    }
    let mut parser = build_cli_parser();
    let kinds = cli_option_kinds(&parser);
    // `find_command_start` indexes `argv[1..]`, the space `verbatim_tail_start`
    // reads, so a `--` inside a command region stays command text.
    let command_start = find_command_start(&raw[1..], &kinds);
    let (head, verbatim) = match verbatim_tail_start(&raw, command_start) {
        Some(tail_start) => (&raw[..tail_start - 1], raw[tail_start..].to_vec()),
        None => (&raw[..], Vec::new()),
    };

    let mut argv = normalize_cli_argv(head, &kinds);
    let add_dirs = extract_add_dir_args(&mut argv)?;

    parser.parse_argv(&argv, &[]);

    let mut cli = ParsedCli::default();
    cli.add_dirs = add_dirs;

    // Handle help (needs special handling because it is an alias).
    cli.help = parser.contains_flag_strict("help") || parser.contains_flag_strict("h");
    cli.version = parser.contains_flag_strict("version");
    cli.interactive = parser.contains_flag_strict("interactive");

    if parser.contains_flag_strict("model") {
        let val = parser.flag_value_or_default("model");
        if !val.trim().is_empty() {
            cli.model = Some(val);
        }
    }

    if parser.contains_flag_strict("agent") {
        let val = parser.flag_value_or_default("agent");
        if !val.trim().is_empty() {
            cli.agent = Some(val);
        }
    }
    // Handle sharp shortcut: `-s` / `--sharp` selects the sharp agent unless
    // an explicit `--agent` value already wins.
    if parser.contains_flag_strict("sharp") && cli.agent.is_none() {
        cli.agent = Some("sharp".to_string());
    }

    // Handle clear (combined with --session, clears the given session's history).
    cli.clear = parser.contains_flag_strict("clear");
    cli.new_session = parser.contains_flag_strict("new-session");
    cli.resume = parser.contains_flag_strict("resume");

    if parser.contains_flag_strict("session") {
        let val = parser.flag_value_or_default("session");
        cli.session = Some(val);
    }
    cli.auto_talk = parser.contains_flag_strict("auto-talk");
    if parser.contains_flag_strict("talk-poll") {
        if let Ok(n) = parser
            .flag_value_or_default("talk-poll")
            .trim()
            .parse::<u64>()
        {
            cli.talk_poll_secs = n;
        }
    }
    if parser.contains_flag_strict("talk-max-turns") {
        if let Ok(n) = parser
            .flag_value_or_default("talk-max-turns")
            .trim()
            .parse::<u32>()
        {
            cli.talk_max_turns = n;
        }
    }
    if parser.contains_flag_strict("talk-idle") {
        if let Ok(n) = parser
            .flag_value_or_default("talk-idle")
            .trim()
            .parse::<u64>()
        {
            cli.talk_idle_secs = n;
        }
    }

    if parser.contains_flag_strict("files") {
        cli.files = parser.flag_value_or_default("files");
    }

    cli.consolidate_knowledge = parser.contains_flag_strict("consolidate-knowledge");

    if parser.contains_flag_strict("distill-session") {
        let val = parser.flag_value_or_default("distill-session");
        // Record presence even when empty: the driver then fails fast with a
        // clear error instead of silently starting a normal session.
        cli.distill_session = Some(val.trim().to_string());
        cli.distill_dry_run = parser.contains_flag_strict("distill-dry-run");
        if parser.contains_flag_strict("distill-limit") {
            let raw = parser.flag_value_or_default("distill-limit");
            if let Ok(n) = raw.trim().parse::<usize>() {
                cli.distill_limit = n.clamp(1, 100);
            }
        }
    }

    cli.generate_completions = parser.contains_flag_strict("generate-completions");

    cli.background = parser.contains_flag_strict("background");

    if parser.contains_flag_strict("stop") {
        let val = parser.flag_value_or_default("stop");
        cli.stop_session = Some(val.trim().to_string());
    }

    cli.serve = parser.contains_flag_strict("serve");
    cli.serve_chat = parser.contains_flag_strict("serve-chat");
    cli.serve_sessions = parser.contains_flag_strict("serve-sessions");
    cli.serve_tls_init = parser.contains_flag_strict("serve-tls-init");
    cli.serve_start = parser.contains_flag_strict("serve-start");
    cli.serve_stop = parser.contains_flag_strict("serve-stop");
    cli.serve_restart = parser.contains_flag_strict("serve-restart");
    cli.serve_status = parser.contains_flag_strict("serve-status");
    if parser.contains_flag_strict("serve-bind") {
        cli.serve_bind = parser.flag_value_or_default("serve-bind");
    }
    if parser.contains_flag_strict("serve-tls-cert") {
        cli.serve_tls_cert = parser.flag_value_or_default("serve-tls-cert");
    }
    if parser.contains_flag_strict("serve-tls-key") {
        cli.serve_tls_key = parser.flag_value_or_default("serve-tls-key");
    }
    if parser.contains_flag_strict("serve-ca-cert") {
        cli.serve_ca_cert = parser.flag_value_or_default("serve-ca-cert");
    }
    let has_serve_transport_override = !cli.serve_bind.trim().is_empty()
        || !cli.serve_tls_cert.trim().is_empty()
        || !cli.serve_tls_key.trim().is_empty()
        || !cli.serve_ca_cert.trim().is_empty();
    if !cli.serve
        && !cli.serve_chat
        && !cli.serve_sessions
        && !cli.serve_tls_init
        && !cli.serve_start
        && !cli.serve_restart
        && has_serve_transport_override
    {
        eprintln!(
            "[serve] warning: serve transport options are set without --serve/--serve-chat/--serve-sessions/--serve-start/--serve-restart; they will be ignored"
        );
    }

    cli.list_tools = parser.contains_flag_strict("list-tools");

    cli.list_mcp_tools = parser.contains_flag_strict("list-mcp-tools");

    cli.list_skills = parser.contains_flag_strict("list-skills");

    cli.list_agents = parser.contains_flag_strict("list-agents");

    cli.no_skills = parser.contains_flag_strict("no-skills");

    // `--pure` selects the pure agent unless `--agent` already supplied a
    // value. `--no-pure` suppresses both the persisted startup default and the
    // shortcut, including when the shortcut comes from a shell alias.
    cli.no_pure = parser.contains_flag_strict("no-pure");
    if !cli.no_pure && parser.contains_flag_strict("pure") && cli.agent.is_none() {
        cli.agent = Some("pure".to_string());
    }

    cli.note_search = parser.contains_flag_strict("note-search");

    if parser.contains_flag_strict("note") {
        cli.note_flag = true;
        let val = parser.flag_value_or_default("note");
        if !val.trim().is_empty() {
            cli.note = Some(val);
        }
    }

    if parser.contains_flag_strict("note-delete") {
        let val = parser.flag_value_or_default("note-delete");
        cli.note_delete = Some(val.trim().to_string());
    }

    if parser.contains_flag_strict("note-edit") {
        let val = parser.flag_value_or_default("note-edit");
        cli.note_edit = Some(val.trim().to_string());
    }

    if parser.contains_flag_strict("mcp-config") {
        cli.mcp_config = parser.flag_value_or_default("mcp-config");
    }

    if parser.contains_flag_strict("reasoning-effort") {
        let raw = parser.flag_value_or_default("reasoning-effort");
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            cli.reasoning_effort_override = Some(None);
        } else if matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "off" | "none" | "no" | "false" | "disable" | "disabled"
        ) {
            cli.reasoning_effort_override = Some(None);
        } else if let Some(level) = ReasoningEffort::parse(trimmed) {
            cli.reasoning_effort_override = Some(Some(level));
        } else {
            eprintln!(
                "[Warn] unknown --reasoning-effort value '{}'. Expected: minimal | low | medium | high | xhigh | max | off",
                trimmed
            );
        }
    }

    // The sharp agent implies low reasoning effort, but it is derived at
    // request time from the live agent (`request::reasoning::
    // resolve_reasoning_effort`), not stored here: writing it into the
    // override at parse time would leave a stale `low` behind after `/agent
    // build` and miss `/agent sharp` switches. An explicit
    // `--reasoning-effort` above always wins over the derivation.

    // Handle positional arguments (prompt args). The verbatim tail keeps its
    // argv order after any positional parsed from the option region.
    cli.args = parser.positional_args(false);
    cli.args.extend(verbatim);
    cli.one_shot_prompt = cli.one_shot_prompt_mode();

    cli.validate_add_dirs()?;
    Ok(cli)
}

#[cfg(test)]
pub(super) fn parse_cli_args(args: impl Iterator<Item = String>) -> ParsedCli {
    try_parse_cli_args(args).expect("valid CLI arguments")
}

/// Handle the standalone shell completion query before loading a session.
pub(super) fn try_complete_subagent_models(args: &[String], mut output: impl Write) -> bool {
    if args.get(1).map(String::as_str) != Some(COMPLETE_SUBAGENT_MODELS_FLAG) {
        return false;
    }
    if let [_, _, name] = args
        && let Some(backend) = backend_registry().task_id(name)
    {
        for model in backend_model_names(backend) {
            if writeln!(output, "{model}").is_err() {
                break;
            }
        }
    }
    true
}

pub(super) fn subagent_command_help() -> [String; 3] {
    let registry = backend_registry();
    let use_usage = registry.use_usage();
    let subagent_usage = use_usage.replacen("/use", "/subagent", 1);
    let task_names = registry
        .descriptors()
        .flat_map(|descriptor| descriptor.task_names.iter().copied())
        .collect::<Vec<_>>()
        .join(", ");
    [
        format!(
            "{subagent_usage} [\\n<task>]  choose the session's subagent backend and optional model"
        ),
        format!("{use_usage} [\\n<task>]  also enable agent-team and optionally start a task"),
        format!(
            "/subagent --model <id> uses the active backend. Run either command without arguments to show session settings. Task backend names are {task_names}."
        ),
    ]
}

/// Print help information.
pub(super) fn print_help() {
    let parser = build_cli_parser();
    println!("AI CLI - Interactive AI Assistant\n");

    // ── Quick Start ──────────────────────────────────────────────
    println!("USAGE:");
    println!("  a [OPTIONS] <prompt>          Run a one-shot prompt and exit");
    println!("  a [OPTIONS]                   Start interactive REPL\n");

    println!("QUICK START:");
    println!("  a fix the bug in main.rs      One-shot prompt");
    println!("  a -i \"explain this code\"      Start REPL after prompt");
    println!("  a -s \"quick question\"         One-shot with the sharp agent (low reasoning)");
    println!("  a -bg refactor the auth       Run in background (logs to <id>.log)");
    println!("  a --stop <session-id>         Stop a background session");
    println!("  a -n \"TODO: remember this\"    Save a memo and exit");
    println!("  a -ns \"meeting notes\"         Search memos with AI (one-shot)");
    println!("  a -ns                        Enter interactive memo search");
    println!("  a --session <id> \"@reply:last Explain this answer\"  Quote a committed reply\n");

    // ── Options ──────────────────────────────────────────────────
    parser.print_defaults();

    // ── Session Behavior ─────────────────────────────────────────
    println!("\nSESSION BEHAVIOR:");
    println!("  Each process auto-creates a dedicated session (no shared history).");
    println!("  Launching `a` interactively resumes the sole suspended session, or");
    println!("  lets you choose when multiple are available.");
    println!("  Use --resume / --new-session / --session to control this.\n");
    for line in subagent_command_help() {
        println!("  {line}");
    }
    println!("  Run `/subagent codex` in a session to choose Codex workers.");

    println!("\nSHELL COMPLETION:");
    println!("  Run `make install-completions` from the project or load a script in your shell.");
    println!("  source <(a --generate-completions bash)  (Bash)");
    println!(
        "  autoload -Uz compinit && compinit && source <(a --generate-completions zsh)  (Zsh)"
    );
    println!("  a --generate-completions fish | source  (Fish)\n");

    // ── REPL ─────────────────────────────────────────────────────
    println!("REPL COMMANDS:");
    println!("  In interactive mode, type /help to see all available commands.\n");
}
/// Generate the shell completion script and print it to stdout.
/// `shell` is "bash" | "zsh" | "fish", case-insensitive.
/// Triggered via --generate-completions.
pub fn generate_completion_script(shell: &str) {
    let parser = build_cli_parser();
    let info = parser.collect_completion_info();

    let is_bool = |ty: &str| ty == "bool";
    let has_value = |ty: &str| ty == "string" || ty == "int" || ty == "float";

    match shell.to_ascii_lowercase().as_str() {
        "bash" => generate_bash(&info, is_bool, has_value),
        "zsh" => generate_zsh(&info, is_bool, has_value),
        "fish" => generate_fish(&info, is_bool, has_value),
        _ => {
            eprintln!("Unsupported shell: {shell}. Use: bash, zsh, or fish.");
            std::process::exit(1);
        }
    }
}

fn model_selector_words() -> String {
    crate::ai::model_names::all()
        .into_iter()
        .map(crate::ai::model_names::model_handle)
        .collect::<Vec<_>>()
        .join(" ")
}

/// List of `'selector|platform'` entries for model selectors + platform slugs,
/// used by bash/zsh to build "name + platform" two-stage smart completion.
fn model_meta_words() -> String {
    crate::ai::model_names::all()
        .into_iter()
        .map(|m| {
            let handle = crate::ai::model_names::model_handle(m);
            let platform = crate::ai::model_names::platform_slug(m);
            format!("'{}|{}'", handle, platform)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Skill name list for bash/zsh completion. Only names are fed, no descriptions:
/// the rank-1 two-stage branch of `_a_name_rank` treats the secondary field after
/// `|` as a match target, so putting a description in would cause "description
/// false hits" (interactive completion matches by name only; see
/// name_token_match_rank in prompt/completion.rs). Entries without `|` have an
/// empty secondary field, so rank-1 naturally never matches; rank-0 prefix and
/// rank-2 segment-wise matching still work by name.
fn skill_meta_words() -> String {
    crate::ai::skills::load_all_skills()
        .into_iter()
        .map(|s| shell_single_quote(&s.name))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Primary agent name list for bash/zsh completion. Like skill_meta_words, only
/// names are fed, no descriptions, to avoid rank-1 two-stage matching treating a
/// description as the secondary field ("description false hits").
fn agent_meta_words() -> String {
    crate::ai::agents::get_primary_agents(&crate::ai::agents::load_all_agents())
        .into_iter()
        .map(|a| shell_single_quote(&a.name))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Skill names (space-separated), used for fish prefix completion.
fn skill_names() -> String {
    crate::ai::skills::load_all_skills()
        .into_iter()
        .map(|s| s.name)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Primary agent names (space-separated), used for fish prefix completion.
fn agent_names() -> String {
    crate::ai::agents::get_primary_agents(&crate::ai::agents::load_all_agents())
        .into_iter()
        .map(|a| a.name.clone())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Run a live model listing with a watchdog; shell completion must also recover
/// when the CLI is missing or hangs. The binary is passed as an argv value.
const BACKEND_MODELS_SHELL_QUERY: &str = r#""$1" {arguments} 2>/dev/null &
a_models_pid=$!
(sleep 1; kill "$a_models_pid" 2>/dev/null) >/dev/null 2>&1 &
a_models_watchdog=$!
wait "$a_models_pid"
a_models_status=$?
kill "$a_models_watchdog" 2>/dev/null
wait "$a_models_watchdog" 2>/dev/null
exit "$a_models_status""#;

fn backend_model_completion_descriptors() -> Vec<&'static Descriptor> {
    subagent_shell_model_backends()
        .filter(|descriptor| descriptor.model_discovery.is_some())
        .collect()
}

fn subagent_shell_model_backends() -> impl Iterator<Item = &'static Descriptor> {
    backend_registry()
        .use_descriptors()
        .into_iter()
        .filter(|descriptor| descriptor.supports_model_pick)
}

fn static_model_completion_candidates(descriptor: &Descriptor) -> String {
    backend_model_names(descriptor.id).join(" ")
}

fn backend_completion_key(descriptor: &Descriptor) -> String {
    descriptor
        .id
        .as_str()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect()
}

const SUBAGENT_SHELL_COMMANDS: &str = "/use|:use|/subagent|:subagent";

fn backend_model_completion_template(descriptor: &Descriptor, template: &str) -> String {
    let discovery = descriptor.model_discovery.unwrap();
    template
        .replace("{backend}", &backend_completion_key(descriptor))
        .replace("{binary}", discovery.binary)
        .replace("{binary_env}", discovery.binary_env)
        .replace("{cache_key}", discovery.cache_key)
        .replace("{query}", &backend_models_shell_query(descriptor))
}

fn backend_models_shell_query(descriptor: &Descriptor) -> String {
    let discovery = descriptor.model_discovery.unwrap();
    let ModelDiscoveryKind::Command(arguments) = discovery.kind else {
        // Runtime discovery sets its own probe deadline.
        return format!(
            "command env {}=\"$_a_bin\" a {COMPLETE_SUBAGENT_MODELS_FLAG} {} 2>/dev/null",
            discovery.binary_env,
            shell_single_quote(descriptor.id.as_str()),
        );
    };
    let arguments = arguments
        .iter()
        .map(|argument| {
            if !argument.is_empty()
                && argument
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.:/".contains(&byte))
            {
                (*argument).to_string()
            } else {
                shell_single_quote(argument)
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    let query = BACKEND_MODELS_SHELL_QUERY.replace("{arguments}", &arguments);
    format!("sh -c {} sh \"$_a_bin\"", shell_single_quote(&query))
}

fn backend_model_completion_sh(descriptor: &Descriptor) -> String {
    backend_model_completion_template(
        descriptor,
        r#"_a_refresh_{backend}_models() {
  local _a_bin="${{binary_env}:-{binary}}" _a_now="$SECONDS" _a_output _a_name
  if [[ "${_a_{cache_key}_loaded:-0}" == 1 && "${_a_{cache_key}_binary:-}" == "$_a_bin" ]] && (( _a_now - ${_a_{cache_key}_time:-0} < 60 )); then
    return 0
  fi
  _a_{cache_key}_loaded=1
  _a_{cache_key}_binary="$_a_bin"
  _a_{cache_key}_time="$_a_now"
  _a_{backend}_models_cache=()
  if _a_output=$({query}); then
    while IFS= read -r _a_name; do
      _a_name="${_a_name%$'\r'}"
      case "$_a_name" in
        ''|[!A-Za-z0-9]*|*[!A-Za-z0-9._:/-]*) continue ;;
      esac
      _a_{backend}_models_cache+=("$_a_name")
    done <<< "$_a_output"
  fi
  return 0
}
"#,
    )
}

fn print_backend_model_completion_sh() {
    for descriptor in backend_model_completion_descriptors() {
        print!("{}", backend_model_completion_sh(descriptor));
    }
}

fn generate_bash(
    info: &[(String, String, String, Vec<String>)],
    _is_bool: fn(&str) -> bool,
    _has_value: fn(&str) -> bool,
) {
    let session_subcommands =
        crate::ai::driver::commands::session::CANONICAL_SESSION_SUBCOMMANDS.join(" ");
    print_backend_model_completion_sh();
    println!("_a_completions() {{");
    println!("  local cur prev words cword");
    println!("  _get_comp_words_by_ref -n = cur prev words cword 2>/dev/null || true");
    println!();
    println!("  cur=\"${{COMP_WORDS[COMP_CWORD]}}\"");
    println!("  prev=\"${{COMP_WORDS[COMP_CWORD-1]}}\"");
    let flag_name = |name: &str| -> String {
        if name.len() > 1 {
            format!("--{}", name)
        } else {
            format!("-{}", name)
        }
    };
    let mut opts = String::new();
    for (name, _ty, _usage, aliases) in info {
        opts.push_str(&flag_name(name));
        opts.push(' ');
        for a in aliases {
            opts.push_str(&flag_name(a));
            opts.push(' ');
        }
    }
    // Append "/" / ":" internal commands.
    let mut all = opts;
    for cmd in INTERNAL_COMMANDS {
        all.push_str(cmd);
        all.push(' ');
    }
    // Subcommand mapping (kept in sync with the zsh branch). When the first
    // argument is an internal command, the second argument completes its
    // subcommands instead of the top-level flags/command list.
    println!("  local usage_sub='today 7d 30d all daily trend days models help'");
    println!("  local checkpoint_sub='save commit list checkout fork delete help'");
    println!(
        "  local history_sub='full user assistant tool system grep rewind export copy last replay help 3 6 10 20'"
    );
    println!(
        "  local persona_sub='help list ls current cur create new use select switch delete del rm'"
    );
    println!(
        "  local session_sub={}",
        shell_single_quote(&session_subcommands)
    );
    println!("  local agent_sub='help list current use auto'");
    println!("  local model_sub='current list help effort'");
    println!("  local skill_sub='help list current use'");
    println!("  local -a _a_model_meta=({})", model_meta_words());
    println!("  local -a _a_skill_meta=({})", skill_meta_words());
    println!("  local -a _a_agent_meta=({})", agent_meta_words());
    println!("  local effort_levels='minimal low medium high xhigh max auto off'");
    println!();
    // Readline splits on colons, which also appear in command aliases and model IDs.
    println!(
        r#"  local -a _a_subagent_words=("${{COMP_WORDS[@]}}")
  local _a_subagent_pos=$COMP_CWORD _a_line="${{COMP_LINE:0:COMP_POINT}}"
  if [[ "$COMP_WORDBREAKS" == *:* && "$_a_line" == *:* ]]; then
    local -a _a_line_words
    IFS=$' \t\n' read -r -a _a_line_words <<< "$_a_line"
    if (( ${{#_a_line_words[@]}} == 2 )) && [[ "${{_a_line_words[1]}}" == :* && "$_a_line" != *[[:space:]] ]]; then
      COMPREPLY=($(compgen -W 'use subagent' -- "${{_a_line_words[1]#:}}"))
      return 0
    fi
    case "${{_a_line_words[1]:-}}" in
      {SUBAGENT_SHELL_COMMANDS})
        if [[ "$_a_line" == *[[:space:]] ]]; then _a_line_words+=(""); fi
        _a_subagent_words=("${{_a_line_words[@]}}")
        _a_subagent_pos=$(( ${{#_a_subagent_words[@]}} - 1 ))
        ;;
    esac
  fi"#
    );
    println!("  local _a_subagent_command=0");
    println!(
        "  case \"${{_a_subagent_words[1]:-}}\" in {SUBAGENT_SHELL_COMMANDS}) _a_subagent_command=1 ;; esac"
    );
    // Only /use and /subagent own the long model flag after the command word.
    println!(
        "  if [[ \"$prev\" == -m || ( \"$prev\" == --model && $_a_subagent_command == 0 ) ]]; then"
    );
    println!("    COMPREPLY=($(_a_name_matches \"$cur\" \"${{_a_model_meta[@]}}\"))");
    println!("    return 0");
    println!("  fi");
    println!(
        "  if [[ \"$cur\" == -m=* || ( \"$cur\" == --model=* && $_a_subagent_command == 0 ) ]]; then"
    );
    println!("    local _mdl_ip='--model='");
    println!("    [[ \"$cur\" == -m=* ]] && _mdl_ip='-m='");
    println!("    local -a _vals");
    println!("    _vals=($(_a_name_matches \"${{cur#$_mdl_ip}}\" \"${{_a_model_meta[@]}}\"))");
    println!("    COMPREPLY=(\"${{_vals[@]/#/$_mdl_ip}}\")");
    println!("    return 0");
    println!("  fi");
    // COMP_WORDS[0] is the command name a; internal commands live in COMP_WORDS[1].
    println!("  if [ \"$_a_subagent_pos\" -ge 2 ]; then");
    println!("    case \"${{_a_subagent_words[1]}}\" in");
    // `/subagent` shares the backend/worker-model grammar with `/use`, but it
    // never changes sticky skills, so both share one completion block.
    println!("      {SUBAGENT_SHELL_COMMANDS})");
    println!("        cur=\"${{_a_subagent_words[_a_subagent_pos]}}\"");
    println!("        prev=\"${{_a_subagent_words[_a_subagent_pos-1]}}\"");
    println!("        if [ \"$_a_subagent_pos\" -eq 2 ]; then");
    let use_backends = backend_registry().use_names().join(" ");
    println!("          COMPREPLY=($(compgen -W '{use_backends}' -- \"$cur\"))");
    println!(
        "          if [[ \"${{_a_subagent_words[1]}}\" == [/:]subagent && \"$cur\" == -* ]]; then"
    );
    println!("            COMPREPLY=($(compgen -W '--model' -- \"$cur\"))");
    println!("          fi");
    println!("        else");
    println!("          COMPREPLY=()");
    println!(
        "          if (( _a_subagent_pos == 3 )) || {{ (( _a_subagent_pos == 4 )) && [[ \"$prev\" == --model ]]; }}; then"
    );
    println!("            case \"${{_a_subagent_words[2]}}\" in");
    for descriptor in subagent_shell_model_backends() {
        println!("              {})", descriptor.use_names.join("|"));
        println!("                if (( _a_subagent_pos == 3 )) && [[ \"$cur\" == -* ]]; then");
        println!("                  COMPREPLY=($(compgen -W '--model' -- \"$cur\"))");
        println!("                elif [[ \"$cur\" != -* ]]; then");
        if descriptor.model_discovery.is_some() {
            let backend = backend_completion_key(descriptor);
            println!("                  _a_refresh_{backend}_models");
            println!(
                "                  COMPREPLY=($(compgen -W \"${{_a_{backend}_models_cache[*]}}\" -- \"$cur\"))"
            );
        } else {
            let models = static_model_completion_candidates(descriptor);
            println!("                  COMPREPLY=($(compgen -W '{models}' -- \"$cur\"))");
        }
        println!("                fi");
        println!("                ;;");
    }
    println!("            esac");
    println!("          fi");
    println!("        fi");
    println!("        if [[ \"$cur\" == *:* && \"$COMP_WORDBREAKS\" == *:* ]]; then");
    println!("          local _a_colon_prefix=\"${{cur%:*}}:\"");
    println!("          COMPREPLY=(\"${{COMPREPLY[@]#\"$_a_colon_prefix\"}}\")");
    println!("        fi");
    println!("        return 0 ;;");
    println!("      /usage|:usage)");
    println!("        COMPREPLY=($(compgen -W \"$usage_sub\" -- \"$cur\")); return 0 ;;");
    println!("      /git|:git)");
    println!("        COMPREPLY=($(compgen -W \"$checkpoint_sub\" -- \"$cur\")); return 0 ;;");
    println!("      /history|:history)");
    // First argument completes subcommands plus stored session ids
    // (`a /history <session> last <N>`); deeper positions complete the
    // display verbs again. Session ids come from the default sessions dir.
    println!("        if [ \"$COMP_CWORD\" -eq 2 ]; then");
    println!("          local _a_hist_sess=''");
    println!("          for _a_hist_f in \"$HOME\"/.history_file.sessions/*.sqlite; do");
    println!("            [ -e \"$_a_hist_f\" ] || continue");
    println!("            _a_hist_f=\"${{_a_hist_f##*/}}\"");
    println!("            _a_hist_sess=\"$_a_hist_sess ${{_a_hist_f%.sqlite}}\"");
    println!("          done");
    println!(
        "          COMPREPLY=($(compgen -W \"$history_sub $_a_hist_sess\" -- \"$cur\")); return 0"
    );
    println!("        fi");
    println!("        COMPREPLY=($(compgen -W \"$history_sub\" -- \"$cur\")); return 0 ;;");
    println!("      /sessions|:sessions|/ss|:ss)");
    println!("        COMPREPLY=($(compgen -W \"$session_sub\" -- \"$cur\")); return 0 ;;");
    println!("      /agent|:agent|/agents|:agents)");
    println!("        if [ \"$COMP_CWORD\" -ge 3 ] && [ \"${{COMP_WORDS[2]}}\" = \"use\" ]; then");
    println!("          COMPREPLY=($(_a_name_matches \"$cur\" \"${{_a_agent_meta[@]}}\"))");
    println!("        else");
    println!(
        "          COMPREPLY=($(_a_name_matches \"$cur\" \"${{_a_agent_meta[@]}}\") $(compgen -W \"$agent_sub\" -- \"$cur\"))"
    );
    println!("        fi");
    println!("        return 0 ;;");
    println!("      /skills|:skills|/skill|:skill)");
    println!(
        "        COMPREPLY=($(_a_name_matches \"$cur\" \"${{_a_skill_meta[@]}}\") $(compgen -W \"$skill_sub\" -- \"$cur\")); return 0 ;;"
    );
    println!("      /personas|:personas)");
    println!("        COMPREPLY=($(compgen -W \"$persona_sub\" -- \"$cur\")); return 0 ;;");
    println!("      /model|:model)");
    println!("        if [ \"$COMP_CWORD\" -eq 2 ]; then");
    println!(
        "          COMPREPLY=($(_a_name_matches \"$cur\" \"${{_a_model_meta[@]}}\") $(compgen -W \"$model_sub\" -- \"$cur\")); return 0"
    );
    println!("        fi");
    println!(
        "        if [ \"$COMP_CWORD\" -eq 3 ] && [ \"${{COMP_WORDS[2]}}\" = \"effort\" ]; then"
    );
    println!("          COMPREPLY=($(compgen -W \"$effort_levels\" -- \"$cur\")); return 0");
    println!("        fi");
    println!("        COMPREPLY=(); return 0 ;;");
    println!("    esac");
    println!("  fi");
    println!();
    println!("  COMPREPLY=($(compgen -W \"{}\" -- \"$cur\"))", all.trim());
    println!("  return 0");
    println!("}}");
    println!("complete -F _a_completions a");
    print!(
        "{}",
        r#"# 智能名称匹配：0=前缀, 1=名称+次字段两段式, 2=逐段前缀（与交互式补全一致）
_a_name_rank() {
  local query="$1" word="$2" platform="$3"
  case "$word" in
    "$query"*) printf '0\n'; return 0 ;;
  esac
  local qseg="${query##*[._/-]}"
  if [ -n "$qseg" ] && [ "$qseg" != "$query" ]; then
    local qhead="${query%[._/-]*}"
    if [ -n "$qhead" ]; then
      case "$word" in
        "$qhead"*)
          case "$platform" in
            "$qseg"*) printf '1\n'; return 0 ;;
          esac
          ;;
      esac
    fi
  fi
  local qs="${query//[._\/-]/ }" ws="${word//[._\/-]/ }"
  local -a qa wa
  read -r -a qa <<< "$qs"
  read -r -a wa <<< "$ws"
  local qi=0 w
  for w in "${wa[@]}"; do
    if (( qi < ${#qa[@]} )) && [[ "$w" == "${qa[$qi]}"* ]]; then
      qi=$((qi + 1))
      (( qi == ${#qa[@]} )) && { printf '2\n'; return 0; }
    fi
  done
  return 1
}
_a_name_matches() {
  local query="$1" entry w p r
  local -a r0 r1 r2
  shift
  for entry in "$@"; do
    # 无 `|` 的条目（skill/agent 只喂名字）没有次字段；若直接取 `${entry#*|}`，
    # 会返回整个名字，导致 rank-1 两段式误把名字当次字段命中。次字段只属于
    # 带 `|` 的 model 条目（rank-1 仅用于 model 的 name|platform）。
    if [[ "$entry" == *"|"* ]]; then
      w="${entry%%|*}"
      p="${entry#*|}"
    else
      w="$entry"
      p=""
    fi
    r="$(_a_name_rank "$query" "$w" "$p")"
    case "$r" in
      0) r0+=("$w") ;;
      1) r1+=("$w") ;;
      2) r2+=("$w") ;;
    esac
  done
  # 空数组在 bash<4.4 + set -u 下展开会报 unbound variable，逐组判空输出。
  (( ${#r0[@]} )) && printf '%s\n' "${r0[@]}"
  (( ${#r1[@]} )) && printf '%s\n' "${r1[@]}"
  (( ${#r2[@]} )) && printf '%s\n' "${r2[@]}"
}
"#
    );
}

fn generate_zsh(
    info: &[(String, String, String, Vec<String>)],
    is_bool: fn(&str) -> bool,
    _has_value: fn(&str) -> bool,
) {
    let session_subcommands =
        crate::ai::driver::commands::session::CANONICAL_SESSION_SUBCOMMANDS.join(" ");
    println!("#compdef a");
    println!();
    print_backend_model_completion_sh();
    println!("_a() {{");
    println!("  local -a _a_args");
    println!();
    let emit_flag = |flag: &str, ty: &str, usage: &str| {
        let escaped = usage.replace('\'', "'\\''");
        if is_bool(ty) {
            format!("'{}[{}]'", flag, escaped)
        } else {
            format!("'{}:{}: '", flag, escaped)
        }
    };
    for (name, ty, usage, aliases) in info {
        let prefix = if name.len() > 1 { "--" } else { "-" };
        println!(
            "  _a_args+=({})",
            emit_flag(&format!("{}{}", prefix, name), ty, usage)
        );
        for a in aliases {
            let a_prefix = if a.len() > 1 { "--" } else { "-" };
            println!(
                "  _a_args+=({})",
                emit_flag(&format!("{}{}", a_prefix, a), ty, usage)
            );
        }
    }
    // Internal commands as first-level position args.
    println!(
        "  local -a _a_internal_cmds=({})",
        INTERNAL_COMMANDS.join(" ")
    );
    println!();
    // Subcommand mapping.
    println!("  local -a _a_usage_subcmds=(today 7d 30d all daily trend days models help)");
    println!("  local -a _a_checkpoint_subcmds=(save commit list checkout fork delete help)");
    println!(
        "  local -a _a_history_subcmds=(full user assistant tool system grep rewind export copy last replay help 3 6 10 20)"
    );
    println!("  local -a _a_session_subcmds=({session_subcommands})");
    println!("  local -a _a_agent_subcmds=(help list current use auto)");
    println!(
        "  local -a _a_persona_subcmds=(help list ls current cur create new use select switch delete del rm)"
    );
    println!("  local -a _a_model_subcmds=(current list help effort)");
    let use_backends = backend_registry().use_names().join(" ");
    println!("  local -a _a_use_backends=({use_backends})");
    println!("  local -a _a_skill_subcmds=(help list current use)");
    println!("  local -a _a_model_meta=({})", model_meta_words());
    println!("  local -a _a_skill_meta=({})", skill_meta_words());
    println!("  local -a _a_agent_meta=({})", agent_meta_words());
    println!("  local -a _a_effort_levels=(minimal low medium high xhigh max auto off)");
    print!(
        "{}",
        r#"  # 智能名称匹配：0=前缀, 1=名称+次字段两段式, 2=逐段前缀（与交互式补全一致）
  _a_name_rank() {
    local query="$1" word="$2" platform="$3"
    case "$word" in
      "$query"*) print -r -- 0; return 0 ;;
    esac
    local qseg="${query##*[._/-]}"
    if [[ -n "$qseg" && "$qseg" != "$query" ]]; then
      local qhead="${query%[._/-]*}"
      if [[ -n "$qhead" ]]; then
        case "$word" in
          "$qhead"*)
            case "$platform" in
              "$qseg"*) print -r -- 1; return 0 ;;
            esac
            ;;
        esac
      fi
    fi
    local qs="${query//[._\/-]/ }" ws="${word//[._\/-]/ }"
    local -a qa wa
    qa=(${(s: :)qs})
    wa=(${(s: :)ws})
    local qi=1 w
    for w in $wa; do
      if (( qi <= ${#qa} )) && [[ "$w" == "${qa[$qi]}"* ]]; then
        (( qi++ ))
        (( qi > ${#qa} )) && { print -r -- 2; return 0; }
      fi
    done
    return 1
  }
  # 通用候选生成：第一个参数是 `'name|secondary'` 条目数组的名字，
  # 按 rank 0/1/2 分组后 compadd（与交互式补全一致）。
  _a_name_candidates() {
    local -a _r0 _r1 _r2
    local entry w p r
    local -a _meta
    _meta=(${(@P)1})
    for entry in "${_meta[@]}"; do
      # 无 `|` 的条目（skill/agent 只喂名字）没有次字段；若直接取 `${entry#*|}`，
      # 会返回整个名字，导致 rank-1 两段式误把名字当次字段命中。次字段只属于
      # 带 `|` 的 model 条目（rank-1 仅用于 model 的 name|platform）。
      if [[ "$entry" == *"|"* ]]; then
        w="${entry%%|*}"
        p="${entry#*|}"
      else
        w="$entry"
        p=""
      fi
      r="$(_a_name_rank "$PREFIX" "$w" "$p")"
      case "$r" in
        0) _r0+=("$w") ;;
        1) _r1+=("$w") ;;
        2) _r2+=("$w") ;;
      esac
    done
    compadd -S ' ' -- $_r0 $_r1 $_r2
  }
"#
    );
    println!("  local _a_subagent_command=0");
    println!("  case \"$words[2]\" in {SUBAGENT_SHELL_COMMANDS}) _a_subagent_command=1 ;; esac");
    // Only /use and /subagent own the long model flag after the command word.
    println!(
        "  if [[ \"$words[CURRENT-1]\" == -m || ( \"$words[CURRENT-1]\" == --model && $_a_subagent_command == 0 ) ]]; then"
    );
    println!("    _a_name_candidates _a_model_meta");
    println!("    return");
    println!("  fi");
    // `--model=VALUE` / `-m=VALUE` (equals form): set `--model=` as IPREFIX so
    // only the part after the equals sign is matched, keeping the prefix on
    // candidate insertion.
    println!(
        "  if [[ \"$words[CURRENT]\" == -m=* || ( \"$words[CURRENT]\" == --model=* && $_a_subagent_command == 0 ) ]]; then"
    );
    println!("    local _mdl_ip='--model='");
    println!("    [[ \"$words[CURRENT]\" == -m=* ]] && _mdl_ip='-m='");
    println!("    PREFIX=\"${{PREFIX#$_mdl_ip}}\"");
    println!("    IPREFIX=\"$_mdl_ip\"");
    println!("    _a_name_candidates _a_model_meta");
    println!("    return");
    println!("  fi");
    println!();
    // If a subcommand of an internal command is being completed, handle it as a
    // subcommand first and return, instead of falling back to flags / top-level
    // command completion.
    //
    // In zsh, in scenarios like `a /personas <TAB>` ("a single space typed right
    // after a first-level command"), CURRENT can still be 2, so we cannot rely on
    // `CURRENT >= 3` alone. Accept both:
    // - CURRENT >= 3: already inside the third word;
    // - CURRENT == 2 with LBUFFER ending in whitespace: a first-level command was
    //   just typed and followed by a space.
    // Note: in zsh completion $words[1] is the command name a itself; internal
    // commands live in $words[2].
    println!("  local _a_subcmd_owner=''");
    println!("  if (( CURRENT >= 3 )); then");
    println!("    _a_subcmd_owner=\"$words[2]\"");
    println!("  elif (( CURRENT == 2 )) && [[ \"$LBUFFER\" == *[[:space:]] ]]; then");
    println!("    _a_subcmd_owner=\"$words[2]\"");
    println!("  fi");
    println!("  case \"$_a_subcmd_owner\" in");
    // `/subagent` shares the backend/worker-model grammar with `/use`, but it
    // never changes sticky skills, so both share one completion block.
    println!("      {SUBAGENT_SHELL_COMMANDS})");
    println!("        if (( CURRENT <= 3 )); then");
    println!("          if [[ \"$_a_subcmd_owner\" == [/:]subagent && \"$PREFIX\" == -* ]]; then");
    println!("            compadd -S ' ' -- --model");
    println!("          else");
    println!("            compadd -S ' ' -- \"${{_a_use_backends[@]}}\"");
    println!("          fi");
    println!(
        "        elif (( CURRENT == 4 )) || {{ (( CURRENT == 5 )) && [[ \"$words[4]\" == --model ]]; }}; then"
    );
    println!("          case \"$words[3]\" in");
    for descriptor in subagent_shell_model_backends() {
        println!("            {})", descriptor.use_names.join("|"));
        println!("              if (( CURRENT == 4 )) && [[ \"$PREFIX\" == -* ]]; then");
        println!("                compadd -S ' ' -- --model");
        println!("              elif [[ \"$PREFIX\" != -* ]]; then");
        if descriptor.model_discovery.is_some() {
            let backend = backend_completion_key(descriptor);
            println!("                _a_refresh_{backend}_models");
            println!("                _a_name_candidates _a_{backend}_models_cache");
        } else {
            let models = static_model_completion_candidates(descriptor);
            println!("                compadd -S ' ' -- {models}");
        }
        println!("              fi");
        println!("              ;;");
    }
    println!("          esac");
    println!("        fi");
    println!("        return ;;");
    println!("      /usage|:usage)");
    println!("        _describe 'usage subcommand' _a_usage_subcmds && return");
    println!("        ;;");
    println!("      /git|:git)");
    println!("        _describe 'checkpoint subcommand' _a_checkpoint_subcmds && return");
    println!("        ;;");
    println!("      /history|:history)");
    println!("        _describe 'history subcommand' _a_history_subcmds");
    // Stored session ids (best-effort default sessions dir; non-default
    // roots still complete in the interactive REPL).
    println!("        local -a _a_hist_sess");
    println!("        _a_hist_sess=($HOME/.history_file.sessions/*.sqlite(N:t:r))");
    println!("        (( ${{#_a_hist_sess}} )) && compadd -a _a_hist_sess");
    println!("        ;;");
    println!("      /sessions|:sessions|/ss|:ss)");
    println!("        _describe 'session subcommand' _a_session_subcmds && return");
    println!("        ;;");
    println!("      /agent|:agent|/agents|:agents)");
    println!("        if (( CURRENT >= 4 )) && [[ \"$words[3]\" == \"use\" ]]; then");
    println!("          _a_name_candidates _a_agent_meta && return");
    println!("        fi");
    println!("        if (( CURRENT <= 3 )); then");
    println!("          _a_name_candidates _a_agent_meta");
    println!("          local _ag_sub");
    println!("          for _ag_sub in \"${{_a_agent_subcmds[@]}}\"; do");
    println!("            [[ \"$_ag_sub\" == \"$PREFIX\"* ]] && compadd -S ' ' -- \"$_ag_sub\"");
    println!("          done");
    println!("          return");
    println!("        fi");
    println!("        return");
    println!("        ;;");
    println!("      /skills|:skills|/skill|:skill)");
    println!("        if (( CURRENT <= 3 )); then");
    println!("          _a_name_candidates _a_skill_meta");
    println!("          local _sk_sub");
    println!("          for _sk_sub in \"${{_a_skill_subcmds[@]}}\"; do");
    println!("            [[ \"$_sk_sub\" == \"$PREFIX\"* ]] && compadd -S ' ' -- \"$_sk_sub\"");
    println!("          done");
    println!("          return");
    println!("        fi");
    println!("        return");
    println!("        ;;");
    println!("      /personas|:personas)");
    println!("        _describe 'persona subcommand' _a_persona_subcmds && return");
    println!("        ;;");
    println!("      /model|:model)");
    println!("        if (( CURRENT >= 4 )) && [[ \"$words[3]\" == \"effort\" ]]; then");
    println!("          _describe 'reasoning effort' _a_effort_levels && return");
    println!("        fi");
    println!("        if (( CURRENT <= 3 )); then");
    println!("          _a_name_candidates _a_model_meta");
    println!("          local _m_sub");
    println!("          for _m_sub in \"${{_a_model_subcmds[@]}}\"; do");
    println!("            [[ \"$_m_sub\" == \"$PREFIX\"* ]] && compadd -S ' ' -- \"$_m_sub\"");
    println!("          done");
    println!("          return");
    println!("        fi");
    println!("        return");
    println!("        ;;");
    println!("  esac");
    println!();
    // `_arguments` needs the array expansion inside its candidate specification;
    // otherwise it completes the literal variable name.
    println!("  _arguments $_a_args ':first command:(($_a_internal_cmds))'");
    println!("}}");
    println!();
    // fpath autoloads this file as _a when completion is first requested.
    println!("if [[ \"$funcstack[1]\" == _a ]]; then");
    println!("  _a \"$@\"");
    println!("else");
    println!("  compdef _a a");
    println!("fi");
}

fn backend_model_completion_fish(descriptor: &Descriptor) -> String {
    backend_model_completion_template(
        descriptor,
        r#"function __a_{backend}_models
  set -l _a_now (date +%s)
  set -l _a_bin {binary}
  if set -q {binary_env}; and test -n "${binary_env}"
    set _a_bin "${binary_env}"
  end
  if not set -q __a_{cache_key}_time; or test "$__a_{cache_key}_binary" != "$_a_bin"; or test (math "$_a_now - $__a_{cache_key}_time") -ge 60
    set -g __a_{cache_key}_time $_a_now
    set -g __a_{cache_key}_binary "$_a_bin"
    set -g __a_{backend}_models_cache
    set -l _a_output ({query})
    if test $status -eq 0
      set -g __a_{backend}_models_cache (string match -r '^[A-Za-z0-9][A-Za-z0-9._:/-]*$' -- $_a_output)
    end
  end
  if set -q __a_{backend}_models_cache[1]
    printf '%s\n' $__a_{backend}_models_cache
  end
end
"#,
    )
}

fn generate_fish(
    info: &[(String, String, String, Vec<String>)],
    is_bool: fn(&str) -> bool,
    _has_value: fn(&str) -> bool,
) {
    for descriptor in backend_model_completion_descriptors() {
        print!("{}", backend_model_completion_fish(descriptor));
    }
    println!(
        r#"function __a_subagent_command
  set -l words (commandline -opc)
  contains -- "$words[2]" /use :use /subagent :subagent; or return 1
  not set -q argv[1]; or contains -- "$words[3]" $argv
end
function __a_subagent_model_option
  set -l words (commandline -opc)
  test (count $words) -eq 3; or begin
    test (count $words) -eq 4; and test "$words[4]" = --model
  end
end"#
    );
    let use_backends = backend_registry().use_names().join(" ");
    println!(
        "complete -c a -n '__a_subagent_command; and test (count (commandline -opc)) -eq 2' -f -a '{use_backends}' -d 'subagent backend'"
    );
    println!(
        "complete -c a -n '__fish_seen_subcommand_from /subagent :subagent; and test (count (commandline -opc)) -eq 2' -l model -x -d 'active subagent model'"
    );
    for descriptor in subagent_shell_model_backends() {
        let models = if descriptor.model_discovery.is_some() {
            format!("(__a_{}_models)", backend_completion_key(descriptor))
        } else {
            static_model_completion_candidates(descriptor)
        };
        let names = descriptor.use_names.join(" ");
        let condition = format!("__a_subagent_command {names}");
        let label = descriptor
            .text
            .worker_model_label
            .unwrap_or(descriptor.text.display_name)
            .replace('\'', "'\\''");
        println!(
            "complete -c a -n '{condition}; and test (count (commandline -opc)) -eq 3' -f -a '{models}' -d '{label}'"
        );
        println!(
            "complete -c a -n '{condition}; and __a_subagent_model_option; and not commandline -ct | string match -q -- \"--model=*\"' -l model -x -a '{models}' -d '{label}'"
        );
    }
    for (name, ty, usage, aliases) in info {
        if name == "model" {
            continue;
        }
        let escaped = usage.replace('\'', "'\\''");
        if is_bool(ty) {
            println!("complete -c a -l '{name}' -d '{escaped}'");
            for a in aliases {
                if a.len() > 1 {
                    println!("complete -c a -l {a} -d '{escaped}'");
                }
            }
        } else {
            println!("complete -c a -l {name} -d '{escaped}' -r");
            for a in aliases {
                if a.len() > 1 {
                    println!("complete -c a -l {a} -d '{escaped}' -r");
                }
            }
        }
    }
    // Append "/" / ":" internal commands.
    for cmd in INTERNAL_COMMANDS {
        println!("complete -c a -a '{cmd}' -d 'internal command'");
    }
    println!(
        "complete -c a -n '__fish_seen_subcommand_from /model :model' -a '{}' -d 'model selector'",
        model_selector_words().replace('\'', "\\'")
    );
    println!(
        "complete -c a -n 'not __a_subagent_command' -l model -r -a '{}' -d 'model selector'",
        model_selector_words().replace('\'', "\\'")
    );
    println!(
        "complete -c a -s m -r -a '{}' -d 'model selector'",
        model_selector_words().replace('\'', "\\'")
    );
    println!(
        "complete -c a -n '__fish_seen_subcommand_from /model :model' -a 'current list help effort' -d 'model command'"
    );
    println!(
        "complete -c a -n '__fish_seen_subcommand_from effort' -a 'minimal low medium high xhigh max auto off' -d 'reasoning effort'"
    );
    println!(
        "complete -c a -n '__fish_seen_subcommand_from /skills :skills /skill :skill' -a '{}' -d 'skill name'",
        skill_names().replace('\'', "\\'")
    );
    println!(
        "complete -c a -n '__fish_seen_subcommand_from /agent :agent /agents :agents' -a '{}' -d 'agent name'",
        agent_names().replace('\'', "\\'")
    );
    // `/history` subcommands complete at every depth, so both
    // `a /history <TAB>` and `a /history <session> <TAB>` offer the display
    // verbs (`last`, `replay`, filters, ...).
    println!(
        "complete -c a -n '__fish_seen_subcommand_from /history :history' -a 'full user assistant tool system grep rewind export copy last replay help 3 6 10 20' -d 'history subcommand'"
    );
    // Stored session ids (best-effort default sessions dir).
    println!(
        "complete -c a -n '__fish_seen_subcommand_from /history :history' -a '(for f in ~/.history_file.sessions/*.sqlite; test -e \"$f\" && basename -s .sqlite \"$f\"; end 2>/dev/null)' -d 'session id'"
    );
}

#[cfg(test)]
#[path = "cli_tests.rs"]
mod tests;
