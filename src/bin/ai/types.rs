use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use reqwest::Client;
use rust_tools::commonw::FastMap;
use rust_tools::cw::SkipMap;
use rustc_hash::{FxHashMap, FxHashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use aios_kernel::kernel::SharedKernel;

use super::{
    agents::AgentManifest,
    cli::ParsedCli,
    middleware::{RequestMiddleware, ToolMiddleware},
    persona::PersonaProfile,
    pipeline::HookRegistry,
    prompt::PromptEditor,
    tools::task_tools::BackendId,
};

/// Reasoning side-channel map (replay owner -> Responses reasoning items).
/// Tool rounds use the first call id; plain rounds use the full marker's digest.
///
/// Values are shared rather than owned because every request projection
/// overlays the current-turn side channel with decoded history; a deep clone
/// per preview would copy the encrypted payloads.
pub(crate) type ReasoningItemMap = FxHashMap<String, Arc<Vec<Value>>>;

/// Configuration for the AI application, including API credentials,
/// endpoint, model settings, and conversation history parameters.
#[derive(Clone)]
pub(super) struct AppConfig {
    pub(super) api_key: String,
    pub(super) base_history_file: PathBuf,
    pub(super) history_file: PathBuf,
    /// Endpoint fallback for unregistered model names.
    /// `load_config` in `config.rs` leaves it empty; registered models use their
    /// own endpoint or adapter default through `endpoint_for_model` in `models.rs`.
    pub(super) endpoint: String,
    pub(super) vl_default_model: String,
    pub(super) history_max_chars: usize,
    pub(super) history_keep_last: usize,
    pub(super) history_summary_max_chars: usize,
    pub(super) intent_model: Option<String>,
}

impl App {
    pub(super) fn worker_model(&self, backend: BackendId) -> Option<&str> {
        self.session_default_subagent_worker_models
            .get(backend.as_str())
            .map(String::as_str)
    }

    /// Create the common isolated baseline used by driver snapshots and child work.
    ///
    /// Process-local extensions and one-shot foreground state are intentionally reset,
    /// while shared runtime handles keep their existing `Arc` identity. One exception:
    /// the stream filter chain is inherited (Arc-shared) so that forked turns apply the
    /// same content-transformation policy as the foreground turn.
    fn fork_baseline(&self) -> Self {
        Self {
            cli: self.cli.clone(),
            config: self.config.clone(),
            session_id: self.session_id.clone(),
            session_history_file: self.session_history_file.clone(),
            active_persona: self.active_persona.clone(),
            client: self.client.clone(),
            current_model: self.current_model.clone(),
            current_agent: self.current_agent.clone(),
            session_default_subagent_backend: self.session_default_subagent_backend,
            session_default_subagent_worker_models: self
                .session_default_subagent_worker_models
                .clone(),
            session_default_kernel_subagent_model: self
                .session_default_kernel_subagent_model
                .clone(),
            session_default_skills: self.session_default_skills.clone(),
            current_agent_manifest: self.current_agent_manifest.clone(),
            pending_files: self.pending_files.clone(),
            forced_skills: self.forced_skills.clone(),
            forced_skill_source: self.forced_skill_source,
            scoped_preflight_required: self.scoped_preflight_required.clone(),
            // This state belongs only to the next user message in the foreground;
            // `App` forks also serve driver snapshots, subagents, and
            // background tasks, which must not inherit this continuation.
            pending_skill_continuation: None,
            forced_question: self.forced_question.clone(),
            attached_image_files: self.attached_image_files.clone(),
            shutdown: self.shutdown.clone(),
            streaming: self.streaming.clone(),
            cancel_stream: self.cancel_stream.clone(),
            ignore_next_prompt_interrupt: self.ignore_next_prompt_interrupt,
            prompt_editor: None,
            agent_context: self.agent_context.clone(),
            last_skill_bias: self.last_skill_bias.clone(),
            os: self.os.clone(),
            agent_reload_counter: self.agent_reload_counter,
            observers: Vec::new(),
            // Tool middleware is attached separately where the child uses it.
            tool_middlewares: Vec::new(),
            // LLM request middleware follows the same process-local policy.
            llm_middlewares: Vec::new(),
            // Stage/global hook callbacks stay process-local. Stream filters carry
            // the content-transformation policy into forked turns because their
            // output reaches parent history and subagent payloads.
            hooks: {
                let mut hooks = HookRegistry::new();
                hooks.inherit_stream_filters(&self.hooks);
                hooks
            },
            // Request feedback belongs to one sequential request stream, never
            // to a driver snapshot, detached helper, or forked child.
            last_known_prompt_tokens: None,
            last_known_cached_prompt_tokens: None,
            goal_mode: self.goal_mode.clone(),
            proxy_mode: None,
            last_turn_had_tool_calls: self.last_turn_had_tool_calls,
            last_turn_interrupted: self.last_turn_interrupted,
            prune_marks: self.prune_marks.clone(),
            turn_reasoning_items: self.turn_reasoning_items.clone(),
            turn_tool_errors: self.turn_tool_errors.clone(),
            stale_patch_targets: self.stale_patch_targets.clone(),
        }
    }

    pub(super) fn snapshot_for_driver_context(&self) -> Self {
        let mut app = self.fork_baseline();
        app.inherit_team_tool_permissions(self);
        app
    }

    pub(super) fn inherit_team_tool_permissions(&mut self, parent: &Self) {
        self.tool_middlewares.extend(
            parent
                .tool_middlewares
                .iter()
                .filter(|mw| mw.applies_to_team_workers())
                .cloned(),
        );
    }

    pub(super) fn fork_for_subagent(&self) -> Self {
        let mut app = self.fork_baseline();
        // Child history is independent; retain inherited grants as runtime roots before restore.
        for root in app.cli.session_add_dirs.drain(..) {
            if root.is_dir() && !app.cli.add_dirs.contains(&root) {
                app.cli.add_dirs.push(root);
            }
        }
        Self::reset_child_reasoning_controls(&mut app);
        // Team orchestration belongs to the parent turn; worker turns keep
        // their own manifest instead of activating the session's team default.
        app.session_default_skills
            .retain(|name| !name.eq_ignore_ascii_case("agent-team"));
        app
    }

    pub(super) fn snapshot_for_detached_helper(&self) -> Self {
        let mut app = self.fork_baseline();
        Self::reset_child_reasoning_controls(&mut app);
        app
    }

    /// Child work has an independent reasoning context. The foreground's
    /// `reasoning_effort_override = Some(None)` disables thinking, so inheriting
    /// it would suppress delegated reasoning. Also clear turn-scoped
    /// `thinking_disabled_override` and the parent's one-shot default so the
    /// child resolves its own defaults.
    fn reset_child_reasoning_controls(app: &mut Self) {
        app.cli.reasoning_effort_override = None;
        app.cli.thinking_disabled_override = false;
        app.cli.one_shot_prompt = false;
    }
}

#[cfg(test)]
impl Clone for App {
    fn clone(&self) -> Self {
        self.fork_baseline()
    }
}

/// A command-supplied question and the persistence origin it must use.
///
/// Most trailing questions are real user input. Generated host prompts instead
/// carry the exact submitted command so preparation can persist the real command
/// before the runtime-synthetic followup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ForcedQuestion {
    User(String),
    GeneratedFollowup {
        prompt: String,
        user_request: String,
    },
}

impl ForcedQuestion {
    pub(super) fn user(question: impl Into<String>) -> Self {
        Self::User(question.into())
    }

    pub(super) fn generated_followup(prompt: String, user_request: String) -> Self {
        Self::GeneratedFollowup {
            prompt,
            user_request,
        }
    }

    /// Returns the executable question and, for generated followups, the real
    /// submitted command that must precede it in canonical history.
    pub(super) fn into_turn_parts(self) -> (String, Option<String>) {
        match self {
            Self::User(question) => (question, None),
            Self::GeneratedFollowup {
                prompt,
                user_request,
            } => (prompt, Some(user_request)),
        }
    }

    pub(super) fn user_request(&self) -> Option<&str> {
        match self {
            Self::User(_) => None,
            Self::GeneratedFollowup { user_request, .. } => Some(user_request),
        }
    }
}

impl std::fmt::Display for ForcedQuestion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self)
    }
}

impl std::ops::Deref for ForcedQuestion {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::User(question) => question,
            Self::GeneratedFollowup { prompt, .. } => prompt,
        }
    }
}

pub(super) struct App {
    pub(super) cli: ParsedCli,
    pub(super) config: AppConfig,
    pub(super) session_id: String,
    pub(super) session_history_file: PathBuf,
    pub(super) active_persona: PersonaProfile,
    pub(super) client: Client,
    pub(super) current_model: String,
    pub(super) current_agent: String,
    pub(super) session_default_subagent_backend: BackendId,
    /// Worker model preferences by canonical backend ID.
    pub(super) session_default_subagent_worker_models: FastMap<String, String>,
    /// Kernel model the kernel backend runs subagents with; independent of the
    /// main turn model and the external worker models.
    pub(super) session_default_kernel_subagent_model: Option<String>,
    /// Skills activated on ordinary turns unless the user explicitly selects skills.
    pub(super) session_default_skills: Vec<String>,
    pub(super) current_agent_manifest: Option<AgentManifest>,
    pub(super) pending_files: Option<String>,
    /// Forced skill list explicitly selected by the user via `@skills:<name>` or
    /// `/skills <name>...` in the input box, effective for **this turn only**
    /// (selection order preserved; multiple skills treated equally).
    /// Turn preparation reads it, force-injects these skills, and clears it at the
    /// end of the turn; the next turn is not forced.
    pub(super) forced_skills: Vec<String>,
    /// Source of `forced_skills`. Only explicit user selection carries this value,
    /// for per-turn persistence auditing.
    pub(super) forced_skill_source: Option<ForcedSkillSource>,
    /// Mutation targets paused by the scoped-instruction preflight in a previous
    /// turn but not yet injected into the system prompt. Transient per-turn state
    /// (created at turn start) would lose them, re-pausing the same mutation on
    /// every new turn; keeping them on `App` lets the first iteration of the next
    /// turn inject the documents and unblock the retry.
    pub(super) scoped_preflight_required: Vec<std::path::PathBuf>,
    /// One-shot continuation saved after the current skill explicitly requested
    /// user input via `request_user_input`. Consumed by the next ordinary user
    /// message; an explicit skill selection or session switch overwrites/clears it.
    pub(super) pending_skill_continuation: Option<PendingSkillContinuation>,
    /// Command-supplied question plus its real-user/generated-followup origin.
    pub(super) forced_question: Option<ForcedQuestion>,
    pub(super) attached_image_files: Vec<String>,
    pub(super) shutdown: Arc<AtomicBool>,
    pub(super) streaming: Arc<AtomicBool>,
    pub(super) cancel_stream: Arc<AtomicBool>,
    pub(super) ignore_next_prompt_interrupt: bool,
    pub(super) prompt_editor: Option<PromptEditor>,
    pub(super) agent_context: Option<AgentContext>,
    pub(super) last_skill_bias: Option<SkillBiasMemory>,
    pub(super) os: SharedKernel,
    pub(super) agent_reload_counter: Option<usize>,
    pub(super) observers: Vec<Box<dyn crate::ai::driver::observer::TurnObserver>>,
    /// Tool execution middleware chain, built per turn via
    /// `build_tool_executor_chain`; an empty chain leaves tool execution unchanged.
    /// Shared via `Arc`: `dyn` middleware is not Clone, and the Arc refcount can be
    /// safely copied when building the chain each turn.
    pub(super) tool_middlewares: Vec<Arc<dyn ToolMiddleware>>,
    /// Process-level LLM request middleware chain (same policy as
    /// `tool_middlewares`: `request_model_response` builds the chain via
    /// `build_llm_client_chain` per request; empty chain = zero behavior change).
    /// Shared via `Arc`: like `tool_middlewares`, safely copyable per request
    /// chain build.
    pub(super) llm_middlewares: Vec<Arc<dyn RequestMiddleware>>,
    /// Process-level hook registry for the driver turn lifecycle.
    /// Empty registry = zero behavior change; turn start/end fire in `run_turn`.
    pub(super) hooks: HookRegistry,
    /// Pending/observed prompt usage bound to its normalized request identity.
    pub(super) last_known_prompt_tokens: Option<super::request::PromptTokenFeedback>,
    /// Prompt cache hit token count returned by the server on the last request.
    /// Used only for TPM, after the companion request snapshot confirms an
    /// unchanged prefix and the same endpoint/model/session/schema/API key.
    /// Cache hits still occupy the full context window.
    pub(super) last_known_cached_prompt_tokens: Option<u64>,
    /// Goal mode state. `None` = not enabled; `Some("")` = waiting for the user's
    /// goal; `Some(goal)` = goal set, the agent keeps driving automatically until
    /// completion.
    pub(super) goal_mode: Option<String>,
    /// Direct TraeCLI relay state, scoped to the local REPL.
    pub(super) proxy_mode: Option<super::driver::proxy::ProxyMode>,
    /// Whether the previous turn called tools. In goal mode this decides whether
    /// the goal is complete: if a turn ends with no tool calls, the agent is
    /// considered to have delivered its final result.
    pub(super) last_turn_had_tool_calls: bool,
    /// Whether the previous turn was interrupted by Ctrl+C. Both interruption and
    /// "natural no-tool completion" set `last_turn_had_tool_calls` to false, but
    /// with opposite semantics: the former does not mean the goal was achieved.
    /// Goal mode distinguishes them — when interrupted, keep goal_mode and fall
    /// back to waiting for user input, without printing the misleading
    /// "Goal achieved" message.
    pub(super) last_turn_interrupted: bool,

    /// LLM-guided context pruning counters (tool_call_id → consecutive mark count)
    pub(super) prune_marks: FxHashMap<String, u8>,

    /// Current-turn Responses reasoning items (including encrypted content),
    /// keyed by the replay owner described by `ReasoningItemMap`.
    ///
    /// Kept beside `Message` so provider-specific replay data stays separate from
    /// the common message schema.
    pub(super) turn_reasoning_items: ReasoningItemMap,

    /// Per-tool-call failure flag for the current turn, keyed by `tool_call_id`.
    /// Kept outside `Message` like `turn_reasoning_items`; the Messages dialect
    /// uses the flags to emit Anthropic `tool_result.is_error`.
    pub(super) turn_tool_errors: FxHashMap<String, bool>,

    /// Runtime ledger of stale `apply_patch` targets: the set of target file paths
    /// whose last patch failed with `context mismatch` / `ambiguous patch` and for
    /// which no successful `read_file` / `write_file` / `apply_patch` has happened
    /// on the same path since.
    ///
    /// Semantics: a failed patch means the model's view of the file is stale;
    /// re-patching before re-fetching ground truth (successful read/write/patch)
    /// risks using the same stale view, so guard [`patch_retry_requires_fresh_read`]
    /// rejects it.
    ///
    /// Why a dedicated ledger instead of scanning `messages`: history compression
    /// folds failed apply_patch groups into `internal_note` stubs (dropping the
    /// `role=tool` results and `assistant.tool_calls`), so a message-scan-based
    /// guard loses the stale state and cannot intercept retries. The ledger is
    /// maintained directly from tool execution results and synced to the current
    /// session's SQLite meta; it is reloaded on session switch/restore, so it is
    /// unaffected by message compression and cannot leak across sessions. Legacy
    /// databases replay it from still-visible structured messages on first load.
    pub(super) stale_patch_targets: FxHashSet<PathBuf>,
}

impl App {
    pub(super) fn refresh_prompt_editor_for_current_session(&mut self) {
        self.prompt_editor = Some(PromptEditor::new(
            &self.session_id,
            self.config.history_file.as_path(),
        ));
    }

    pub(super) fn sync_persona_session_binding(&mut self) {
        self.refresh_prompt_editor_for_current_session();
        let _ = crate::ai::persona::PersonaStore::new()
            .remember_session(&self.active_persona.id, &self.session_id);
    }

    pub(super) fn current_persona_memory_file(&self) -> PathBuf {
        crate::ai::persona::memory_file_for_persona(&self.active_persona.id)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SkillBiasMemory {
    pub(super) skill_name: String,
    pub(super) question: String,
}

/// A skill that has explicitly requested user input. It only allows continuing
/// with the next ordinary user message and must not be treated as a vague
/// cross-turn skill preference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PendingSkillContinuation {
    /// Currently active skill list (when multiple skills stack, keep all of them,
    /// treated equally with no precedence).
    pub(super) skill_names: Vec<String>,
}

/// Origin of a skill selection. Session defaults remain distinct from explicit
/// per-turn selections in activation history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ForcedSkillSource {
    SkillsCommandInline,
    SkillsCommandNextTurn,
    InlineReference,
    /// Skills assigned by a host-rendered task/discuss room card delivered
    /// through the talk inbox (see `driver/task.rs` and `driver/discuss.rs`).
    RoomCard,
    /// Sticky skills selected by a session-default command such as `/use`.
    SessionDefault,
}

impl ForcedSkillSource {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::SkillsCommandInline => "/skills-inline",
            Self::SkillsCommandNextTurn => "/skills-next-turn",
            Self::InlineReference => "@skills",
            Self::RoomCard => "room-card",
            Self::SessionDefault => "session-default",
        }
    }
}

/// Schema definition for a tool that can be offered to the AI model,
/// wrapping a function definition with a type discriminator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ToolDefinition {
    #[serde(rename = "type")]
    pub(crate) tool_type: String,
    pub(crate) function: FunctionDefinition,
}

/// Describes a callable function: its name, human-readable description,
/// and JSON Schema for parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FunctionDefinition {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) parameters: Value,
}

/// A request from the AI model to invoke a specific tool,
/// identified by a unique call ID and containing the function name and arguments.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct ToolCall {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) tool_type: String,
    pub(crate) function: FunctionCall,
}

impl ToolCall {
    /// Function names from interrupted streams and older history may be invalid on replay.
    pub(in crate::ai) fn has_valid_replay_function_name(&self) -> bool {
        let name = self.function.name.as_str();
        normalize_tool_call_name(name) == name
            && (!name.bytes().any(|byte| matches!(byte, b'.' | b':' | b'/'))
                || name.starts_with("mcp_"))
    }
}

/// The function invocation details within a `ToolCall`,
/// containing the function name and a JSON-encoded argument string.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct FunctionCall {
    pub(crate) name: String,
    pub(crate) arguments: String,
}

/// Reserved name used when a provider emits a function name that cannot be
/// displayed or persisted safely. Collapsing every malformed name to one value
/// also lets the existing repeated-tool-call guard converge.
pub(crate) const INVALID_TOOL_CALL_NAME: &str = "__invalid_tool_call_name__";

/// Response-envelope markers of the machine-checked audit protocol. The driver
/// validates the payload and the terminal projection hides it, so both sides
/// read the same markers instead of keeping private copies that can drift.
pub(crate) const AUDIT_REPORT_OPEN: &str = "<audit_report>";
pub(crate) const AUDIT_REPORT_CLOSE: &str = "</audit_report>";

/// Function names are model-visible protocol identifiers, not arbitrary text.
/// Keep the accepted alphabet broad enough for namespaced MCP tools while
/// excluding whitespace, markup, quotes, and unbounded transcript fragments.
pub(crate) fn normalize_tool_call_name(name: &str) -> &str {
    const MAX_TOOL_CALL_NAME_BYTES: usize = 128;

    if !name.is_empty()
        && name.len() <= MAX_TOOL_CALL_NAME_BYTES
        && name.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':' | b'/')
        })
    {
        name
    } else {
        INVALID_TOOL_CALL_NAME
    }
}

/// The output produced after executing a tool call,
/// linking back to the original call ID with the result content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ToolResult {
    pub(crate) tool_call_id: String,
    pub(crate) content: String,
    /// Display metadata travels beside the unchanged model/terminal result text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) task_report: Option<crate::ai::tools::task_tools::TaskReport>,
}

/// Runtime context for an agent, containing its available tools,
/// MCP server configurations, and iteration limits.
#[derive(Debug, Clone, Default)]
pub(super) struct AgentContext {
    pub(super) tools: Vec<ToolDefinition>,
    pub(super) mcp_servers: SkipMap<String, McpServerConfig>,
    pub(super) max_iterations: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(in crate::ai) enum McpTransportKind {
    Stdio,
    #[serde(alias = "streamable-http", alias = "streamable_http")]
    Http,
    Sse,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::ai) struct McpServerConfig {
    /// Stdio transport: executable to spawn. Empty for HTTP/SSE servers.
    #[serde(default)]
    pub(in crate::ai) command: String,
    #[serde(default)]
    pub(in crate::ai) args: Vec<String>,
    #[serde(default)]
    pub(in crate::ai) env: SkipMap<String, String>,
    /// HTTP/SSE transport: MCP endpoint URL. Empty for stdio servers.
    #[serde(default)]
    pub(in crate::ai) url: String,
    /// Extra HTTP headers (for example `Authorization`) for HTTP/SSE servers.
    #[serde(default)]
    pub(in crate::ai) headers: SkipMap<String, String>,
    /// Explicit transport. When omitted, `command` means stdio and `url` means
    /// Streamable HTTP. `type: "sse"` selects the legacy HTTP+SSE transport.
    #[serde(default, rename = "type", alias = "transport")]
    pub(in crate::ai) transport: Option<McpTransportKind>,
    #[serde(default = "default_mcp_request_timeout_ms")]
    pub(in crate::ai) request_timeout_ms: u64,
    #[serde(default)]
    pub(in crate::ai) disabled: bool,
}

impl McpServerConfig {
    /// Resolve the configured transport and reject ambiguous entries. Keeping
    /// this check next to the config type means the stdio and HTTP connection
    /// paths cannot disagree about which fields are required.
    pub(in crate::ai) fn transport_kind(&self) -> Result<McpTransportKind, String> {
        let has_command = !self.command.trim().is_empty();
        let has_url = !self.url.trim().is_empty();
        match (has_command, has_url) {
            (true, true) => {
                Err("configure either 'command' (stdio) or 'url' (HTTP/SSE), not both".to_string())
            }
            (false, false) => Err("missing 'command' for stdio or 'url' for HTTP/SSE".to_string()),
            (true, false) => match self.transport.unwrap_or(McpTransportKind::Stdio) {
                McpTransportKind::Stdio => Ok(McpTransportKind::Stdio),
                other => Err(format!(
                    "transport '{:?}' requires 'url', but only 'command' is configured",
                    other
                )),
            },
            (false, true) => match self.transport.unwrap_or(McpTransportKind::Http) {
                McpTransportKind::Http => Ok(McpTransportKind::Http),
                McpTransportKind::Sse => Ok(McpTransportKind::Sse),
                McpTransportKind::Stdio => Err(
                    "transport 'stdio' requires 'command', but only 'url' is configured"
                        .to_string(),
                ),
            },
        }
    }
}

fn default_mcp_request_timeout_ms() -> u64 {
    30000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::ai) struct McpTool {
    pub(in crate::ai) name: String,
    pub(in crate::ai) description: Option<String>,
    #[serde(rename = "inputSchema")]
    pub(in crate::ai) input_schema: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::ai) struct McpResource {
    pub(in crate::ai) uri: String,
    pub(in crate::ai) name: String,
    #[serde(default)]
    pub(in crate::ai) description: Option<String>,
    #[serde(default, rename = "mimeType")]
    pub(in crate::ai) mime_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::ai) struct McpPrompt {
    pub(in crate::ai) name: String,
    #[serde(default)]
    pub(in crate::ai) description: Option<String>,
    #[serde(default)]
    pub(super) arguments: Vec<McpPromptArgument>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct McpPromptArgument {
    pub(super) name: String,
    #[serde(default)]
    pub(super) description: Option<String>,
    #[serde(default)]
    pub(super) required: bool,
}

pub(super) fn take_stream_cancelled(app: &App) -> bool {
    let cancelled = app.cancel_stream.swap(false, Ordering::Relaxed);
    if cancelled {
        crate::ai::driver::signal::clear_request_interrupt();
    }
    cancelled
}

pub(super) fn clear_stream_cancel(app: &App) {
    app.cancel_stream.store(false, Ordering::Relaxed);
    crate::ai::driver::signal::clear_request_interrupt();
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) enum StreamOutcome {
    #[default]
    Completed,
    EmptyResponse,
    /// This turn's response was truncated: the server returned
    /// `finish_reason=length` (output cap hit), or a tool call was dropped for
    /// incomplete arguments JSON, leaving the turn with no valid tool call. Neither
    /// should silently count as normal completion; retry automatically and prompt
    /// the model to shrink each output (e.g. chunked file writes).
    Truncated,
    Cancelled,
    ToolCall,
}

#[derive(Debug, Clone, Default)]
pub(super) struct StreamResult {
    pub(super) outcome: StreamOutcome,
    pub(super) tool_calls: Vec<ToolCall>,
    pub(super) assistant_text: String,
    pub(super) hidden_meta: String,
    /// Raw reasoning_content emitted by the model in thinking mode,
    /// passed back to the backend on multi-turn requests as the server requires.
    pub(super) reasoning_text: String,
    /// Upstream route of the accepted request that produced the plaintext reasoning.
    pub(super) plaintext_reasoning_source: Option<super::models::PlaintextReasoningSource>,
    /// Full `reasoning` output items (including encrypted_content) captured from
    /// the Responses stream this turn. Replayed through the current-turn side
    /// channel and persisted as continuation markers when the model supports it.
    pub(super) reasoning_items: Vec<serde_json::Value>,
    pub(super) skip_response_drain: bool,
    /// Server returned finish_reason=length (output cap hit). Even when the outcome
    /// is Completed (with visible text), the flag is kept so upper layers can
    /// decide whether to inject an "output may be incomplete" hint.
    pub(super) truncated_by_length: bool,
    /// Truncation was caused by a stream read error (network jitter / server
    /// disconnect), not by the model hitting the output cap. The outcome is
    /// Truncated, but lowering reasoning_effort or injecting shrink hints is
    /// pointless — the model did not output too much; the server dropped the
    /// stream. Upper layers should do a plain retry rather than shrink-and-rewrite.
    pub(super) stream_error: bool,
    /// The attempt delivered deliverable model output (visible text or growing tool-call
    /// arguments) before its stream was cut. Hidden reasoning alone does not set this flag;
    /// retry policy keeps such productive long attempts on the automatic retry ladder
    /// instead of treating them as prompt failures.
    pub(super) had_meaningful_progress: bool,
    /// The response was incomplete: the provider declared a stop (for example,
    /// a Responses `incomplete` event without a named reason), or terminal
    /// output reconciliation found omitted streamed calls. Such a response is
    /// not a completed generation even when `truncated_by_length` and
    /// `stream_error` stay false, so the malformed-tool-call retry path must
    /// not treat it as one.
    pub(super) response_incomplete: bool,
    /// Tool-call assembly dropped at least one call because its arguments were
    /// not valid JSON. The response itself completed (`finish_reason` is
    /// typically `tool_calls`), so this is a malformed-arguments retry, not a
    /// length truncation: shrinking the output budget does not address it.
    pub(super) dropped_malformed_tool_call: bool,
    /// Raw finish_reason returned by the server (e.g. `stop` / `length` /
    /// `tool_calls`). Used for truncation diagnostics, distinguishing "output cap
    /// hit" from other causes.
    pub(super) finish_reason_value: Option<String>,
    /// Server usage stats: prompt tokens (normalized).
    pub(super) usage_prompt_tokens: u64,
    /// Server usage stats: cached_tokens hit within this prompt.
    pub(super) usage_cached_prompt_tokens: u64,
    /// Server usage stats: completion tokens (normalized, includes reasoning).
    pub(super) usage_completion_tokens: u64,
    /// Server usage stats: reasoning tokens (from completion_tokens_details).
    /// Some providers (GLM thinking mode) report reasoning tokens separately;
    /// this is the key metric for diagnosing "reasoning exhausting the budget
    /// causing zero-output truncation".
    pub(super) usage_reasoning_tokens: u64,
}

impl StreamResult {
    /// True when malformed tool-call arguments are the only truncation signal.
    /// The model completed the response, so the effort/max_tokens ladder does
    /// not apply; the retry should correct the JSON instead.
    pub(super) fn is_malformed_tool_call_truncation(&self) -> bool {
        self.dropped_malformed_tool_call
            && !self.truncated_by_length
            && !self.stream_error
            && !self.response_incomplete
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct QuestionContext {
    /// The user's pure prompt input (excluding selectors and attached content).
    /// Used for routing / intent detection / skill matching scenarios that need to
    /// see "user intent".
    pub(super) question: String,
    /// Additional text injected via @file, binaries (pdf), pending_files, etc.
    /// Only concatenated into the final user_message sent to the LLM; not used for
    /// routing/feature extraction.
    pub(super) attachments_text: String,
    /// Original input retained for retry if reference validation rejects the turn.
    pub(super) input_draft: Option<String>,
    /// Explicit current-turn selectors, frozen only after acquiring the turn lease.
    pub(super) reply_selectors: Vec<crate::ai::history::reply_reference::ReplySelector>,
    pub(super) history_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct FileParseResult {
    pub(super) text_files: Vec<String>,
    pub(super) image_files: Vec<String>,
    pub(super) binary_files: Vec<String>,
}

#[cfg(test)]
mod tests {
    use std::{path::Path, sync::Arc};

    use super::{INVALID_TOOL_CALL_NAME, PendingSkillContinuation, normalize_tool_call_name};
    use crate::ai::{
        driver::observer::TurnObserver,
        middleware::{RequestMiddleware, ToolMiddleware, test_util::test_app},
        ports::{llm::LlmClient, stream::PassthroughFilter, tool::ToolExecutor},
        prompt::PromptEditor,
    };

    struct MarkerObserver;

    impl TurnObserver for MarkerObserver {}

    struct PassthroughToolMiddleware;

    impl ToolMiddleware for PassthroughToolMiddleware {
        fn wrap(&self, inner: Box<dyn ToolExecutor>) -> Box<dyn ToolExecutor> {
            inner
        }
    }

    struct PassthroughRequestMiddleware;

    #[test]
    fn tool_call_names_reject_transcript_fragments_but_keep_namespaces() {
        for valid in ["read_file", "mcp-browser.click", "server:tool/name"] {
            assert_eq!(normalize_tool_call_name(valid), valid);
        }
        for invalid in [
            "",
            "`",
            "read file",
            "read_file\n[assistant]",
            "<invoke>",
            "工具",
        ] {
            assert_eq!(normalize_tool_call_name(invalid), INVALID_TOOL_CALL_NAME);
        }
        assert_eq!(
            normalize_tool_call_name(&"a".repeat(129)),
            INVALID_TOOL_CALL_NAME
        );
    }

    impl RequestMiddleware for PassthroughRequestMiddleware {
        fn wrap(&self, inner: Box<dyn LlmClient>) -> Box<dyn LlmClient> {
            inner
        }
    }

    #[test]
    fn app_forks_reset_process_local_state_and_preserve_shared_handles() {
        let mut app = test_app();
        app.pending_skill_continuation = Some(PendingSkillContinuation {
            skill_names: vec!["continuation".to_string()],
        });
        app.prompt_editor = Some(PromptEditor::new(
            "clone-characterization",
            Path::new("clone-characterization.sqlite"),
        ));
        app.observers = vec![Box::new(MarkerObserver)];
        app.tool_middlewares = vec![Arc::new(PassthroughToolMiddleware)];
        app.llm_middlewares = vec![Arc::new(PassthroughRequestMiddleware)];
        app.hooks
            .register_global_before("clone-characterization", |_| Ok(()));
        app.hooks.register_stream_filter(PassthroughFilter);
        app.forced_skills = vec!["source-skill".to_string()];
        app.prune_marks.insert("source-call".to_string(), 1);

        let mut cloned = app.fork_for_subagent();

        let driver_snapshot = app.snapshot_for_driver_context();
        let detached_snapshot = app.snapshot_for_detached_helper();
        assert!(driver_snapshot.pending_skill_continuation.is_none());
        assert!(driver_snapshot.tool_middlewares.is_empty());
        assert!(detached_snapshot.pending_skill_continuation.is_none());
        assert!(detached_snapshot.tool_middlewares.is_empty());

        assert!(cloned.pending_skill_continuation.is_none());
        assert!(cloned.prompt_editor.is_none());
        assert!(cloned.observers.is_empty());
        assert!(cloned.tool_middlewares.is_empty());
        assert!(cloned.llm_middlewares.is_empty());
        // Stream filters are content-transformation policy: forked turns must apply
        // the parent's registered filters (their output lands in parent history and
        // subagent payloads), while stage/global hook callbacks stay process-local.
        assert_eq!(cloned.hooks.stream_filters().len(), 1);
        assert_eq!(driver_snapshot.hooks.stream_filters().len(), 1);
        assert_eq!(detached_snapshot.hooks.stream_filters().len(), 1);
        // len() counts only the inherited filter: the registered global hook did not
        // propagate into any fork.
        assert_eq!(cloned.hooks.len(), 1);

        assert!(Arc::ptr_eq(&app.shutdown, &cloned.shutdown));
        assert!(Arc::ptr_eq(&app.streaming, &cloned.streaming));
        assert!(Arc::ptr_eq(&app.cancel_stream, &cloned.cancel_stream));
        assert!(Arc::ptr_eq(&app.os, &cloned.os));

        cloned.forced_skills.push("clone-only-skill".to_string());
        cloned.prune_marks.insert("clone-only-call".to_string(), 2);
        assert_eq!(app.forced_skills, ["source-skill"]);
        assert_eq!(app.prune_marks.len(), 1);
        assert_eq!(app.prune_marks.get("source-call"), Some(&1));

        assert!(app.pending_skill_continuation.is_some());
        assert!(app.prompt_editor.is_some());
        assert_eq!(app.observers.len(), 1);
        assert_eq!(app.tool_middlewares.len(), 1);
        assert_eq!(app.llm_middlewares.len(), 1);
        assert_eq!(app.hooks.len(), 2);
    }
}
