use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;
use sha2::{Digest, Sha256};

use super::agents::{AgentManifest, AgentModelTier};
use super::cli::ParsedCli;
use super::config_schema::AiConfig;
use super::model_names::{self, ModelDef};
use super::provider::{self, ApiProvider, ModelQualityTier, ReasoningEffort};
use super::request_protocol::RequestProtocolDialect;
use crate::commonw::configw;

fn model_def(model: &str) -> Option<&'static ModelDef> {
    model_names::find_by_identifier(model)
}

fn model_handle(model: &ModelDef) -> String {
    model_names::model_handle(model)
}

pub(super) fn request_model_name(model: &str) -> String {
    model_def(model)
        .map(|m| maybe_decrypt(&m.name))
        .unwrap_or_else(|| model.trim().to_string())
}

pub(super) fn model_display_label(model: &str) -> String {
    match model_def(model) {
        Some(def) => model_names::model_handle(def),
        None => model.trim().to_string(),
    }
}

pub(super) fn is_vl_model(model: &str) -> bool {
    model_def(model).map(|m| m.is_vl).unwrap_or(false)
}

pub(super) fn search_enabled(model: &str) -> bool {
    model_def(model).map(|m| m.search_enabled).unwrap_or(false)
}

pub(super) fn tools_enabled(model: &str) -> bool {
    model_def(model)
        .map(|m| m.tools_default_enabled)
        .unwrap_or(true)
}

pub(super) fn explicit_prompt_cache_enabled(model: &str) -> bool {
    model_def(model)
        .map(|m| m.explicit_prompt_cache)
        .unwrap_or(false)
}

/// Whether Responses requests for `model` carry a session-scoped `prompt_cache_key`.
pub(super) fn prompt_cache_key_enabled(model: &str) -> bool {
    model_def(model)
        .map(|m| m.prompt_cache_key)
        .unwrap_or(false)
}

pub(super) fn enable_thinking(model: &str) -> bool {
    model_def(model).map(|m| m.enable_thinking).unwrap_or(false)
}

/// Return the model registry's default reasoning effort. Request-layer CLI and
/// `/model effort` overrides are applied separately.
pub(super) fn default_reasoning_effort(model: &str) -> Option<ReasoningEffort> {
    model_def(model).and_then(|m| m.reasoning_effort)
}

pub(super) fn supported_reasoning_efforts(model: &str) -> &'static [ReasoningEffort] {
    model_def(model).map_or(&[], |m| m.supported_reasoning_efforts.as_slice())
}

pub(super) fn reasoning_effort_wire(model: &str) -> Option<model_names::ReasoningEffortWire> {
    model_def(model).and_then(|m| m.reasoning_effort_wire)
}

/// Whether lowering this model's reasoning effort actually shortens its thinking chain.
///
/// A registry-declared effort wire means the field is part of the model protocol;
/// otherwise fall back to the provider thinking dialect's default capability.
pub(super) fn reasoning_effort_reduces_thinking(model: &str) -> bool {
    let endpoint = endpoint_for_model(model, "");
    let request_model = request_model_name(model);
    reasoning_effort_reduces_thinking_from_parts(
        reasoning_effort_wire(model),
        model_adapter(model),
        &request_model,
        &endpoint,
    )
}

/// Registry-free core of [`reasoning_effort_reduces_thinking`]: same rule over
/// pre-resolved inputs so behavior tests can pin the wire rule without
/// depending on registry keys (which churn on every model rename).
pub(super) fn reasoning_effort_reduces_thinking_from_parts(
    effort_wire: Option<model_names::ReasoningEffortWire>,
    adapter: provider::ApiProvider,
    request_model: &str,
    endpoint: &str,
) -> bool {
    if effort_wire.is_some() {
        return true;
    }
    provider::reasoning_effort_reduces_thinking_for(adapter, request_model, endpoint)
}

/// Whether this model declares `reasoning_effort` incompatible with `tools`.
/// When true, the request layer omits `reasoning_effort` whenever tools are
/// sent, avoiding 400 responses from gateways such as bytedance modelhub.
/// Tool-less requests are unaffected and still send `reasoning_effort` so thinking
/// remains enabled.
pub(super) fn reasoning_effort_conflicts_with_tools(model: &str) -> bool {
    model_def(model)
        .map(|m| m.reasoning_effort_conflicts_with_tools)
        .unwrap_or(false)
}

/// Return the output cap declared in the model registry. An unset cap leaves
/// the response limit to the provider.
pub(super) fn max_output_tokens(model: &str) -> Option<u32> {
    model_def(model).and_then(ModelDef::output_cap)
}

pub(super) fn explicit_max_completion_tokens(model: &str) -> bool {
    model_def(model)
        .is_some_and(|m| m.use_max_completion_tokens || m.max_completion_tokens.is_some())
}

/// Return the model registry's positive TPM preflight limit; an unset or zero
/// value disables preflight waiting.
pub(super) fn request_tpm_limit(model: &str) -> Option<u64> {
    model_def(model)
        .and_then(|m| m.request_tpm_limit)
        .filter(|limit| *limit > 0)
}

/// Return the request protocol dialect currently in effect for this model.
///
/// Prefer the explicit `request_protocol` in the model registry (models/); when
/// absent, infer it from the endpoint shape so legacy configs keep their wire
/// behavior without edits.
pub(super) fn request_protocol_dialect(model: &str, endpoint: &str) -> RequestProtocolDialect {
    model_def(model)
        .and_then(|m| m.request_protocol)
        .unwrap_or_else(|| RequestProtocolDialect::infer_from_endpoint(endpoint))
}

/// Whether this model enables encrypted reasoning-item replay (meaningful only
/// for the `responses` protocol). Off by default; when enabled, requests carry
/// `include: ["reasoning.encrypted_content"]` and replay server-returned
/// reasoning items across the same turn's tool chain.
pub(super) fn reasoning_encrypted_replay_enabled(model: &str) -> bool {
    model_def(model)
        .map(|m| m.reasoning_encrypted_replay)
        .unwrap_or(false)
}

/// Whether this Chat Completions model requires exact replay of
/// `reasoning_content` for tool-call rounds and for completed answers on
/// thinking+tools requests.
pub(super) fn reasoning_content_replay_enabled(model: &str) -> bool {
    model_def(model)
        .map(|m| m.reasoning_content_replay)
        .unwrap_or(false)
}

/// How exact assistant reasoning may be replayed on a later request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ai) struct ReasoningReplayPolicy {
    pub(in crate::ai) tool_call_replay: ToolCallReplayMode,
    /// Replay source-tagged final-answer reasoning when the next request has
    /// thinking enabled and carries tools.
    pub(in crate::ai) answer_replay_with_thinking_and_tools: bool,
    /// Echo an empty `reasoning_content` field on replay-eligible messages
    /// that have no replayable reasoning text.
    pub(in crate::ai) empty_reasoning_echo: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::ai) enum ToolCallReplayMode {
    Disabled,
    ThinkingWithTools,
    Always,
}

impl ToolCallReplayMode {
    pub(in crate::ai) fn enabled(self, thinking_with_tools: bool) -> bool {
        match self {
            Self::Disabled => false,
            Self::ThinkingWithTools => thinking_with_tools,
            Self::Always => true,
        }
    }
}

/// Resolve a model's reasoning replay contract from registry metadata plus
/// dialect defaults. Chat Completions models declaring exact replay must keep
/// completed-answer reasoning available too; otherwise the first tool-free
/// answer silently drops the chain on the next request.
#[cfg(test)]
pub(in crate::ai) fn reasoning_replay_policy(model: &str, endpoint: &str) -> ReasoningReplayPolicy {
    reasoning_replay_policy_for_request(model, &request_model_name(model), endpoint)
}

pub(in crate::ai) fn reasoning_replay_policy_for_request(
    model: &str,
    request_model: &str,
    endpoint: &str,
) -> ReasoningReplayPolicy {
    let defaults = provider::thinking_dialect_for(model_adapter(model), request_model, endpoint)
        .replay_defaults();
    let chat_completions =
        request_protocol_dialect(model, endpoint) == RequestProtocolDialect::ChatCompletions;
    reasoning_replay_policy_from_parts(
        reasoning_content_replay_enabled(model),
        defaults,
        chat_completions,
    )
}

/// Pure policy assembly shared by model lookup and request-side test helpers.
pub(in crate::ai) fn reasoning_replay_policy_from_parts(
    exact_replay: bool,
    defaults: provider::ThinkingReplayDefaults,
    chat_completions: bool,
) -> ReasoningReplayPolicy {
    let tool_call_replay = match defaults.tool_call_replay {
        provider::ToolCallReasoningReplay::RegistryOptIn => {
            if exact_replay {
                ToolCallReplayMode::Always
            } else {
                ToolCallReplayMode::Disabled
            }
        }
        provider::ToolCallReasoningReplay::Always => ToolCallReplayMode::Always,
        provider::ToolCallReasoningReplay::ThinkingWithTools => {
            ToolCallReplayMode::ThinkingWithTools
        }
    };
    ReasoningReplayPolicy {
        tool_call_replay,
        answer_replay_with_thinking_and_tools: chat_completions
            && (exact_replay || defaults.answer_replay_with_thinking_and_tools),
        empty_reasoning_echo: defaults.empty_reasoning_echo,
    }
}

/// Whether this model can need the original reasoning from a completed answer
/// when a later thinking request carries tools.
#[cfg(test)]
pub(super) fn supports_answer_reasoning_replay(model: &str) -> bool {
    let endpoint = endpoint_for_model(model, "");
    reasoning_replay_policy(model, &endpoint).answer_replay_with_thinking_and_tools
}

/// Per-model silence allowance for the response stream, declared as `stream_silence_timeout_secs`
/// in the model registry. `None` keeps the runtime's calibrated default; a declared value widens the
/// window for silence with no provider-declared work in progress, which some gateways hide long
/// thinking behind.
pub(super) fn stream_silence_timeout_for_model(model: &str) -> Option<u64> {
    model_def(model)
        .and_then(|m| m.stream_silence_timeout_secs)
        .filter(|secs| *secs > 0)
}

pub(super) fn model_adapter(model: &str) -> ApiProvider {
    model_def(model).map(|m| m.adapter).unwrap_or_default()
}

pub(super) fn model_platform_label(model: &str) -> String {
    model_def(model)
        .map(model_names::platform_label)
        .unwrap_or_else(|| model.trim().to_string())
}

fn default_endpoint_for_adapter(adapter: ApiProvider) -> &'static str {
    provider::adapter_for(adapter, "").default_endpoint()
}

fn default_api_key_config_candidates(adapter: ApiProvider) -> &'static [&'static str] {
    provider::adapter_for(adapter, "").api_key_candidates()
}

pub(super) fn endpoint_for_model(model: &str, global_fallback: &str) -> String {
    if let Some(model_def) = model_def(model) {
        if let Some(endpoint) = model_def
            .endpoint
            .as_deref()
            .map(str::trim)
            .filter(|endpoint| !endpoint.is_empty())
        {
            return maybe_decrypt(endpoint);
        }

        return maybe_decrypt(default_endpoint_for_adapter(model_def.adapter));
    }

    let global_fallback = global_fallback.trim();
    if !global_fallback.is_empty() {
        return maybe_decrypt(global_fallback);
    }

    maybe_decrypt(default_endpoint_for_adapter(model_adapter(model)))
}

/// Decrypt automatically when the value starts with `enc:`; otherwise return it
/// unchanged. On decryption failure, print a warning and return the raw value so
/// the request does not fail silently.
fn maybe_decrypt(value: &str) -> String {
    if !crate::commonw::secret::is_encrypted(value) {
        return value.to_string();
    }
    match crate::commonw::secret::decrypt(value) {
        Ok(plain) => plain,
        Err(e) => {
            eprintln!("[models] failed to decrypt api_key: {e}");
            value.to_string()
        }
    }
}

/// Stable, non-secret identity of the resource behind a resolved endpoint.
///
/// Responses encrypted reasoning items are created by one backing resource and
/// are only accepted by that same resource. Replay therefore has to be bound to
/// the endpoint that actually served the request, not just to the model key;
/// persisting the plaintext endpoint (which is resolved from an `enc:` value)
/// would write deployment URLs into session history, so only a SHA-256 digest
/// of its identifying parts is stored. The digest covers scheme, host,
/// non-default port and path: a gateway can route different backing resources
/// under different paths on one host, so the host alone is not enough. Query
/// and fragment are excluded from this identity.
///
/// Returns `None` when `endpoint` is not an absolute URL with a host; callers
/// must then keep the identity-less behaviour (nothing to compare against, so
/// replay stays enabled).
pub(super) fn endpoint_resource_identity(endpoint: &str) -> Option<String> {
    let url = reqwest::Url::parse(endpoint.trim()).ok()?;
    let host = url.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    // `Url` drops an explicit port equal to the scheme's default while
    // parsing, so `port()` is already the non-default port (if any).
    let mut identity = String::with_capacity(64);
    identity.push_str(&url.scheme().to_ascii_lowercase());
    identity.push_str("://");
    identity.push_str(&host);
    if let Some(port) = url.port() {
        identity.push(':');
        identity.push_str(&port.to_string());
    }
    identity.push_str(url.path().trim_end_matches('/'));
    Some(sha256_fingerprint(&identity))
}

fn sha256_fingerprint(identity: &str) -> String {
    let digest = Sha256::digest(identity);
    let mut fingerprint = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(fingerprint, "{byte:02x}");
    }
    fingerprint
}

/// Bind plaintext replay to the upstream model and resource used on the wire.
pub(in crate::ai) fn plaintext_reasoning_route(
    request_model: &str,
    endpoint: &str,
) -> Option<String> {
    if request_model.is_empty() {
        return None;
    }
    let mut url = reqwest::Url::parse(endpoint.trim()).ok()?;
    url.host_str()?;
    url.set_fragment(None);
    url.set_username("").ok()?;
    url.set_password(None).ok()?;
    // The query can select a deployment. Keep it in the digest while storing
    // neither the request URL nor the upstream model name in history.
    let mut identity = url.to_string();
    identity.push('\0');
    identity.push_str(request_model);
    Some(sha256_fingerprint(&identity))
}

#[derive(Clone, Debug)]
pub(in crate::ai) struct PlaintextReasoningSource {
    pub(in crate::ai) route: String,
    pub(in crate::ai) policy: ReasoningReplayPolicy,
}

impl PlaintextReasoningSource {
    #[cfg(test)]
    pub(in crate::ai) fn from_request(
        model: &str,
        request_model: &str,
        endpoint: &str,
    ) -> Option<Self> {
        Some(Self {
            route: plaintext_reasoning_route(request_model, endpoint)?,
            policy: reasoning_replay_policy_for_request(model, request_model, endpoint),
        })
    }
}

pub(super) fn api_key_for_model(model: &str, global_fallback: &str) -> String {
    let cfg = configw::get_all_config();

    // 1. Literal api_key (declared directly in the model registry models/; highest priority)
    if let Some(value) = model_def(model)
        .and_then(|m| m.api_key.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return maybe_decrypt(value);
    }

    // 2. api_key_config_key (looked up through configw)
    if let Some(config_key) = model_def(model)
        .and_then(|m| m.api_key_config_key.as_deref())
        .map(|k| maybe_decrypt(k))
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
        && let Some(value) = cfg
            .get_opt(config_key)
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    {
        return maybe_decrypt(&value);
    }

    // 3. Adapter's default candidate keys
    for key in default_api_key_config_candidates(model_adapter(model)) {
        if let Some(value) = cfg
            .get_opt(key)
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
        {
            return maybe_decrypt(&value);
        }
    }

    // 4. Global fallback
    maybe_decrypt(global_fallback.trim())
}

/// `true` for loopback HTTP endpoints: local inference servers that serve
/// every request from the same process and device.
pub(super) fn endpoint_is_local(endpoint: &str) -> bool {
    let endpoint = endpoint.trim().to_ascii_lowercase();
    endpoint.starts_with("http://127.0.0.1")
        || endpoint.starts_with("http://localhost")
        || endpoint.starts_with("http://0.0.0.0")
        || endpoint.starts_with("http://[::1]")
}

pub(super) fn endpoint_supports_anonymous_auth(endpoint: &str) -> bool {
    endpoint_is_local(endpoint)
}

pub(super) fn model_quality_tier(model: &str) -> ModelQualityTier {
    model_def(model).map(|m| m.quality_tier).unwrap_or_default()
}

fn default_context_window_tokens_for_tier(tier: ModelQualityTier) -> usize {
    match tier {
        ModelQualityTier::Flagship => 256_000,
        ModelQualityTier::Strong => 200_000,
        ModelQualityTier::Standard => 128_000,
        ModelQualityTier::Basic => 100_000,
    }
}

/// Return the model's context window in tokens. When the model registry
/// (models/) does not declare one, use a conservative tier default for dynamic
/// compaction budgeting.
pub(super) fn context_window_tokens(model: &str) -> usize {
    if let Some(def) = model_def(model) {
        return def
            .context_window_tokens
            .filter(|v| *v > 0)
            .unwrap_or_else(|| default_context_window_tokens_for_tier(def.quality_tier));
    }
    default_context_window_tokens_for_tier(model_quality_tier(model))
}

fn all_model_search_candidates() -> Vec<(String, String)> {
    model_names::all()
        .iter()
        .flat_map(|m| {
            let handle = model_handle(m);
            [(m.name.clone(), handle.clone()), (handle.clone(), handle)]
        })
        .collect()
}

fn vl_model_search_candidates() -> Vec<(String, String)> {
    model_names::all()
        .iter()
        .filter(|m| m.is_vl)
        .flat_map(|m| {
            let handle = model_handle(m);
            [(m.name.clone(), handle.clone()), (handle.clone(), handle)]
        })
        .collect()
}

pub(super) fn default_model() -> String {
    // Keep error reporting with the caller when no model can be selected.
    choose_default_model_name(false)
        .or_else(|| choose_default_model_name(true))
        .unwrap_or_default()
}

fn disabled_model_tokens() -> Vec<String> {
    let raw = configw::get_all_config()
        .get_opt(AiConfig::MODEL_DISABLED)
        .unwrap_or_default();
    parse_disabled_model_tokens(&raw)
}

fn parse_disabled_model_tokens(raw: &str) -> Vec<String> {
    raw.split([',', '\n', ';'])
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(|token| token.to_ascii_lowercase())
        .collect()
}

fn model_matches_disabled_tokens(model: &ModelDef, disabled: &[String]) -> bool {
    disabled.iter().any(|token| {
        let handle = model_names::model_handle(model);
        token.eq_ignore_ascii_case(&model.key)
            || token.eq_ignore_ascii_case(&model.name)
            || token.eq_ignore_ascii_case(&handle)
            || model
                .aliases
                .iter()
                .any(|alias| token.eq_ignore_ascii_case(alias))
    })
}

fn model_auto_select_enabled(model: &ModelDef, disabled: &[String]) -> bool {
    !model_matches_disabled_tokens(model, disabled) && !runtime_model_disabled(model)
}

/// Validate that the registry has a model eligible for automatic default
/// selection so startup can report an unusable registry early.
pub(super) fn ensure_models_available() -> Result<(), String> {
    if model_names::all().is_empty() {
        return Err(
            "[model_names] model registry is empty; please populate models/ before launching ai"
                .to_string(),
        );
    }
    if choose_default_model_name(false).is_none() && choose_default_model_name(true).is_none() {
        return Err(
            "[model_names] no usable default model; check model registry entries".to_string(),
        );
    }
    Ok(())
}

pub(super) fn default_vl_model() -> String {
    choose_default_model_name(true).unwrap_or_else(default_model)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubagentTaskDifficulty {
    Light,
    Standard,
    Heavy,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub(crate) enum ModelStrengthTier {
    Light,
    Standard,
    Heavy,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct AutoModelFallbackSpec {
    pub(super) require_thinking: bool,
    pub(super) target_tier: ModelStrengthTier,
}

pub(super) struct AutoSubagentModelChoice {
    pub(super) model: String,
    pub(super) fallback: AutoModelFallbackSpec,
}

pub(super) struct SubagentModelChoice {
    pub(super) model: String,
    pub(super) is_auto_selected: bool,
    pub(super) fallback: Option<AutoModelFallbackSpec>,
}

pub(super) fn initial_model(cli: &ParsedCli) -> String {
    if let Some(ref model) = cli.model
        && !model.trim().is_empty()
    {
        return determine_model(model);
    }
    let cfg = crate::commonw::configw::get_all_config();
    cfg.get_opt(AiConfig::MODEL_DEFAULT)
        .filter(|v| !v.trim().is_empty())
        .map(|v| determine_model(&v))
        .unwrap_or_else(default_model)
}

pub(super) fn determine_model(model: &str) -> String {
    let raw = model.trim();
    if raw.is_empty() {
        return default_model();
    }
    if let Some(def) = model_names::find_by_identifier(raw) {
        return model_handle(def);
    }
    best_match_model_handle(
        &raw.to_lowercase(),
        all_model_search_candidates().into_iter(),
        default_model(),
    )
}

pub(super) fn determine_vl_model(model: &str) -> String {
    let raw = model.trim();
    let model = raw.to_lowercase();
    if model.is_empty() {
        return default_vl_model();
    }

    if let Ok(idx) = model.parse::<usize>() {
        let all = model_names::all();
        let vl = all.iter().filter(|m| m.is_vl).nth(idx);
        if let Some(vl) = vl {
            return model_handle(vl);
        }
        return default_vl_model();
    }

    if let Some(def) = model_names::find_by_identifier(&model)
        && def.is_vl
    {
        return model_handle(def);
    }

    // The user named a known model that is not VL: fall back to the default VL
    // model instead of fuzzily matching within the VL pool.
    if let Some(def) = model_names::find_by_identifier(&model)
        && !def.is_vl
    {
        eprintln!("[note] 模型 `{}` 不支持图片输入，自动使用默认视觉模型", raw);
        return default_vl_model();
    }

    best_match_model_handle(
        &model,
        vl_model_search_candidates().into_iter(),
        default_vl_model(),
    )
}

pub(super) fn supports_image_input(model: &str) -> bool {
    is_vl_model(model)
}

const MODEL_RUNTIME_COOLDOWN: Duration = Duration::from_secs(15 * 60);
const MODEL_RUNTIME_VERIFIED_TTL: Duration = Duration::from_secs(30 * 60);

static RUNTIME_DISABLED_MODELS: LazyLock<Mutex<FxHashMap<String, Instant>>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));
static RUNTIME_VERIFIED_MODELS: LazyLock<Mutex<FxHashMap<String, Instant>>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

fn normalize_model_token(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

pub(super) fn mark_model_temporarily_unavailable(model: &str, reason: &str) {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut verified) = RUNTIME_VERIFIED_MODELS.lock() {
        verified.remove(&normalize_model_token(trimmed));
    }
    let until = Instant::now() + MODEL_RUNTIME_COOLDOWN;
    if let Ok(mut disabled) = RUNTIME_DISABLED_MODELS.lock() {
        if let Some(def) = model_names::find_by_identifier(trimmed) {
            disabled.insert(normalize_model_token(&def.name), until);
            disabled.insert(normalize_model_token(&def.key), until);
            disabled.insert(
                normalize_model_token(&model_names::model_handle(def)),
                until,
            );
            for alias in &def.aliases {
                disabled.insert(normalize_model_token(alias), until);
            }
        } else {
            disabled.insert(normalize_model_token(trimmed), until);
        }
    }
    eprintln!(
        "[model] temporarily disabled '{}' for auto-selection: {}",
        trimmed, reason
    );
}

pub(super) fn subagent_model_needs_probe(model: &str) -> bool {
    let token = normalize_model_token(model);
    if token.is_empty() {
        return false;
    }
    let now = Instant::now();
    let Ok(mut verified) = RUNTIME_VERIFIED_MODELS.lock() else {
        return true;
    };
    verified.retain(|_, until| *until > now);
    !verified.contains_key(&token)
}

pub(super) fn mark_subagent_model_verified(model: &str) {
    let token = normalize_model_token(model);
    if token.is_empty() {
        return;
    }
    if let Ok(mut verified) = RUNTIME_VERIFIED_MODELS.lock() {
        verified.insert(token, Instant::now() + MODEL_RUNTIME_VERIFIED_TTL);
    }
}

fn runtime_model_disabled(model: &ModelDef) -> bool {
    let now = Instant::now();
    let Ok(mut disabled) = RUNTIME_DISABLED_MODELS.lock() else {
        return false;
    };
    disabled.retain(|_, until| *until > now);
    let handle = model_names::model_handle(model);
    disabled.contains_key(&normalize_model_token(&model.name))
        || disabled.contains_key(&normalize_model_token(&model.key))
        || disabled.contains_key(&normalize_model_token(&handle))
        || model
            .aliases
            .iter()
            .any(|alias| disabled.contains_key(&normalize_model_token(alias)))
}

pub(super) fn auto_subagent_model_for_agent(
    agent: &AgentManifest,
    description: &str,
    prompt: &str,
) -> String {
    auto_subagent_model_choice_for_agent(agent, description, prompt).model
}

/// Inherit a non-empty parent model unless `ai.subagent.model_inherit` is
/// exactly `false` or `0`. Without inheritance, select from the registry using
/// task difficulty and the agent's model tier.
pub(super) fn choose_model_for_subagent(
    parent_model: Option<&str>,
    agent: &AgentManifest,
    description: &str,
    prompt: &str,
) -> SubagentModelChoice {
    if let Some(model) = parent_model
        && !model.trim().is_empty()
    {
        let cfg = crate::commonw::configw::get_all_config();
        let inherit = cfg.get_opt(super::config_schema::AiConfig::SUBAGENT_MODEL_INHERIT);
        if !matches!(inherit.as_deref(), Some("false" | "0")) {
            return SubagentModelChoice {
                model: model.trim().to_string(),
                is_auto_selected: false,
                fallback: None,
            };
        }
    }
    let auto = auto_subagent_model_choice_for_agent(agent, description, prompt);
    SubagentModelChoice {
        model: auto.model,
        is_auto_selected: true,
        fallback: Some(auto.fallback),
    }
}

pub(super) fn auto_subagent_model_choice_for_agent(
    agent: &AgentManifest,
    description: &str,
    prompt: &str,
) -> AutoSubagentModelChoice {
    let difficulty = classify_subagent_task_difficulty(description, prompt);
    let target_tier = merge_agent_tier_with_difficulty(agent_model_tier(agent), difficulty);
    let require_thinking = !matches!(target_tier, ModelStrengthTier::Light);
    AutoSubagentModelChoice {
        model: pick_subagent_model(require_thinking, target_tier),
        fallback: AutoModelFallbackSpec {
            require_thinking,
            target_tier,
        },
    }
}

pub(super) fn fallback_subagent_model_after_failure(
    failed_model: &str,
    spec: AutoModelFallbackSpec,
) -> Option<String> {
    pick_subagent_model_excluding(spec.require_thinking, spec.target_tier, Some(failed_model))
}

fn agent_model_tier(agent: &AgentManifest) -> ModelStrengthTier {
    match agent.model_tier {
        Some(AgentModelTier::Light) => ModelStrengthTier::Light,
        Some(AgentModelTier::Standard) => ModelStrengthTier::Standard,
        Some(AgentModelTier::Heavy) => ModelStrengthTier::Heavy,
        None => ModelStrengthTier::Standard,
    }
}

fn merge_agent_tier_with_difficulty(
    base_tier: ModelStrengthTier,
    difficulty: SubagentTaskDifficulty,
) -> ModelStrengthTier {
    match difficulty {
        SubagentTaskDifficulty::Heavy => ModelStrengthTier::Heavy,
        SubagentTaskDifficulty::Standard => base_tier,
        SubagentTaskDifficulty::Light => match base_tier {
            ModelStrengthTier::Heavy => ModelStrengthTier::Standard,
            other => other,
        },
    }
}

fn classify_subagent_task_difficulty(description: &str, prompt: &str) -> SubagentTaskDifficulty {
    let combined = format!("{}\n{}", description.trim(), prompt.trim());
    let lower = combined.to_lowercase();
    let char_count = combined.chars().count();
    let line_count = combined
        .lines()
        .filter(|line| !line.trim().is_empty())
        .count();
    let conjunction_hits = [
        " and ", " then ", " after ", "同时", "然后", "并且", "接着", "最后",
    ]
    .iter()
    .filter(|marker| lower.contains(**marker))
    .count();
    let complex_markers = [
        "multi-step",
        "end-to-end",
        "across files",
        "cross-file",
        "debug",
        "refactor",
        "migrate",
        "integrate",
        "repair",
        "fix failing",
        "panic",
        "compile error",
        "test failure",
        "run tests",
        "implement a fix",
        "implement fixes",
        "implement the change",
        "make code changes",
        "architecture",
        "design",
        "复杂",
        "端到端",
        "跨文件",
        "调试",
        "排查",
        "修复",
        "重构",
        "迁移",
        "联调",
        "实现修复",
        "实现改动",
        "跑测试",
        "报错",
    ];
    let light_markers = [
        "find",
        "search",
        "locate",
        "where",
        "list",
        "summarize",
        "show",
        "identify",
        "look up",
        "read-only",
        "read only",
        "which file",
        "which files",
        "查找",
        "定位",
        "看看",
        "看一下",
        "列出",
        "总结",
        "只读",
        "搜索",
        "梳理位置",
    ];

    let heavy = char_count >= 360
        || line_count >= 8
        || conjunction_hits >= 2
        || complex_markers.iter().any(|marker| lower.contains(marker));
    if heavy {
        return SubagentTaskDifficulty::Heavy;
    }

    let light = char_count <= 140
        && line_count <= 4
        && light_markers.iter().any(|marker| lower.contains(marker));
    if light {
        return SubagentTaskDifficulty::Light;
    }

    SubagentTaskDifficulty::Standard
}

/// Prefer models satisfying `target_tier`, then higher `subagent_priority` and
/// `quality_tier`. If none are eligible, relax the thinking requirement before
/// falling back to `default_model`.
fn pick_subagent_model(require_thinking: bool, target_tier: ModelStrengthTier) -> String {
    pick_subagent_model_excluding(require_thinking, target_tier, None).unwrap_or_else(default_model)
}

fn pick_subagent_model_excluding(
    require_thinking: bool,
    target_tier: ModelStrengthTier,
    excluded_model: Option<&str>,
) -> Option<String> {
    let disabled = disabled_model_tokens();
    let excluded = excluded_model.and_then(|model| {
        model_names::find_by_identifier(model)
            .map(|def| {
                vec![
                    normalize_model_token(&def.name),
                    normalize_model_token(&def.key),
                    normalize_model_token(&model_names::model_handle(def)),
                ]
            })
            .or_else(|| Some(vec![normalize_model_token(model)]))
    });
    let mut candidates: Vec<&ModelDef> = model_names::all()
        .into_iter()
        .filter(|model| {
            model_auto_select_enabled(model, &disabled)
                && subagent_model_eligible(model, require_thinking)
                && !model_matches_excluded_tokens(model, excluded.as_deref())
        })
        .collect();

    candidates.sort_by(|a, b| {
        let a_satisfies = quality_tier_satisfies_target(a.quality_tier, target_tier) as u8;
        let b_satisfies = quality_tier_satisfies_target(b.quality_tier, target_tier) as u8;
        b_satisfies
            .cmp(&a_satisfies)
            .then(b.subagent_priority.cmp(&a.subagent_priority))
            .then(b.quality_tier.cmp(&a.quality_tier))
    });

    if let Some(model) = candidates.first() {
        return Some(model_handle(model));
    }

    // Fallback: relax the thinking requirement and only require tools.
    if require_thinking {
        let mut tools_only: Vec<&ModelDef> = model_names::all()
            .into_iter()
            .filter(|model| {
                model_auto_select_enabled(model, &disabled)
                    && model.tools_default_enabled
                    && !model_matches_excluded_tokens(model, excluded.as_deref())
            })
            .collect();
        tools_only.sort_by(|a, b| {
            b.subagent_priority
                .cmp(&a.subagent_priority)
                .then(b.quality_tier.cmp(&a.quality_tier))
        });
        if let Some(model) = tools_only.first() {
            return Some(model_handle(model));
        }
    }

    None
}

fn model_matches_excluded_tokens(model: &ModelDef, excluded: Option<&[String]>) -> bool {
    excluded.is_some_and(|tokens| {
        tokens.iter().any(|token| {
            let handle = model_names::model_handle(model);
            token.eq_ignore_ascii_case(&model.key)
                || token.eq_ignore_ascii_case(&model.name)
                || token.eq_ignore_ascii_case(&handle)
                || model
                    .aliases
                    .iter()
                    .any(|alias| token.eq_ignore_ascii_case(alias))
        })
    })
}

fn subagent_model_eligible(model: &ModelDef, require_thinking: bool) -> bool {
    model.tools_default_enabled && (!require_thinking || model.enable_thinking)
}

fn choose_default_model_name(require_vl: bool) -> Option<String> {
    let disabled = disabled_model_tokens();
    let candidates = model_names::all()
        .into_iter()
        .enumerate()
        .filter(|(_, model)| {
            model.is_vl == require_vl && model_auto_select_enabled(model, &disabled)
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return None;
    }

    choose_best_default_candidate(
        &candidates
            .iter()
            .copied()
            .filter(|(_, model)| {
                matches!(
                    model.adapter,
                    ApiProvider::Alibaba | ApiProvider::Compatible
                )
            })
            .collect::<Vec<_>>(),
    )
    .or_else(|| choose_best_default_candidate(&candidates))
    .map(|(_, model)| model_handle(model))
}

fn choose_best_default_candidate<'a>(
    candidates: &[(usize, &'a ModelDef)],
) -> Option<(usize, &'a ModelDef)> {
    candidates
        .iter()
        .copied()
        .max_by(|(left_idx, left), (right_idx, right)| {
            default_candidate_rank(left, *left_idx).cmp(&default_candidate_rank(right, *right_idx))
        })
}

fn default_candidate_rank(
    model: &ModelDef,
    preferred_index: usize,
) -> (ModelQualityTier, u8, usize) {
    (
        model.quality_tier,
        model.tools_default_enabled as u8,
        usize::MAX - preferred_index,
    )
}

fn quality_tier_satisfies_target(
    quality_tier: ModelQualityTier,
    target_tier: ModelStrengthTier,
) -> bool {
    match target_tier {
        ModelStrengthTier::Light => quality_tier >= ModelQualityTier::Basic,
        ModelStrengthTier::Standard => quality_tier >= ModelQualityTier::Strong,
        ModelStrengthTier::Heavy => quality_tier >= ModelQualityTier::Flagship,
    }
}

fn best_match_model_handle(
    input_lowercase: &str,
    candidates: impl Iterator<Item = (String, String)>,
    default: String,
) -> String {
    let mut best = default;
    let mut best_dist = f32::MAX;
    for (candidate, handle) in candidates {
        let candidate_lower = candidate.to_ascii_lowercase();
        let dist = levenshtein(input_lowercase.as_bytes(), candidate_lower.as_bytes()) as f32
            / (input_lowercase.len() + candidate_lower.len()) as f32;
        if dist < best_dist {
            best_dist = dist;
            best = handle;
        }
    }
    best
}

fn levenshtein(left: &[u8], right: &[u8]) -> usize {
    if left.is_empty() {
        return right.len();
    }
    if right.is_empty() {
        return left.len();
    }
    let mut prev: Vec<usize> = (0..=right.len()).collect();
    let mut curr = vec![0usize; right.len() + 1];
    for (i, left_byte) in left.iter().enumerate() {
        curr[0] = i + 1;
        for (j, right_byte) in right.iter().enumerate() {
            let cost = if left_byte == right_byte { 0 } else { 1 };
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[right.len()]
}

#[cfg(test)]
#[path = "models_tests.rs"]
mod tests;
