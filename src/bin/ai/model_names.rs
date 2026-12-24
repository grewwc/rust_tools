use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use crate::commonw::utils::expanduser;
use rust_tools::cw::SkipMap;
use rust_tools::cw::SkipSet;

use super::provider::{ApiProvider, ModelQualityTier, ReasoningEffort};
use super::request_protocol::RequestProtocolDialect;

/// Default tool support to enabled, matching `models::tools_enabled` in
/// `models.rs` so minimal registry entries retain tool access.
fn default_true() -> bool {
    true
}

/// Parse a human-friendly token count: plain numbers (`131072`), grouped
/// digits (`1_048_576`, `1,048,576`), or `k`/`M` magnitudes (`128k` = 131072,
/// `1M` = 1048576; `k` = 1024, `M` = 1024*1024, matching how providers quote
/// context/output limits). Anything else is rejected so typos fail fast
/// instead of silently becoming a default.
fn parse_token_count(text: &str) -> Result<u64, String> {
    let trimmed = text.trim();
    let (digits, multiplier) = if let Some(rest) = trimmed
        .strip_suffix('k')
        .or_else(|| trimmed.strip_suffix('K'))
    {
        (rest, 1024u64)
    } else if let Some(rest) = trimmed
        .strip_suffix('m')
        .or_else(|| trimmed.strip_suffix('M'))
    {
        (rest, 1024 * 1024u64)
    } else {
        (trimmed, 1u64)
    };
    let cleaned: String = digits
        .chars()
        .filter(|ch| *ch != '_' && *ch != ',')
        .collect();
    let base: u64 = cleaned
        .trim()
        .parse()
        .map_err(|_| format!("invalid token count '{text}'"))?;
    base.checked_mul(multiplier)
        .ok_or_else(|| format!("invalid token count '{text}'"))
}

/// Parse an optional token count from a JSON number or a human-friendly string
/// (see `parse_token_count`). Missing/null stays `None`; any other shape
/// is a hard parse error so typos still fail fast instead of silently
/// becoming a default.
fn deserialize_optional_usize_string_or_number<'de, D>(
    deserializer: D,
) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let raw = Option::<serde_json::Value>::deserialize(deserializer)?;
    match raw {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid token count {n}"))),
        Some(serde_json::Value::String(s)) => {
            let value = parse_token_count(&s).map_err(serde::de::Error::custom)?;
            usize::try_from(value)
                .map(Some)
                .map_err(|_| serde::de::Error::custom(format!("invalid token count '{s}'")))
        }
        Some(other) => Err(serde::de::Error::custom(format!(
            "invalid token count {other}"
        ))),
    }
}

/// Same tolerance as the `usize` variant, for the per-response output cap.
fn deserialize_optional_u32_string_or_number<'de, D>(
    deserializer: D,
) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let raw = Option::<serde_json::Value>::deserialize(deserializer)?;
    match raw {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid token count {n}"))),
        Some(serde_json::Value::String(s)) => {
            let value = parse_token_count(&s).map_err(serde::de::Error::custom)?;
            u32::try_from(value)
                .map(Some)
                .map_err(|_| serde::de::Error::custom(format!("invalid token count '{s}'")))
        }
        Some(other) => Err(serde::de::Error::custom(format!(
            "invalid token count {other}"
        ))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffortWire {
    TopLevel,
    Nested,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDef {
    pub key: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub name: String,
    /// Request wire-profile adapter. Determines request body / streaming parse / auth candidate chain behavior.
    /// New configs should use `adapter`; `provider` is kept as a backward-compatible alias.
    #[serde(default, alias = "provider")]
    pub adapter: ApiProvider,
    /// Platform identifier, used only for display names, selector suffixes, logs, and config semantics.
    /// Defaults to the `adapter` slug when unset (e.g. `compatible` / `openai`).
    #[serde(default)]
    pub platform: Option<String>,
    #[serde(default, alias = "base_url")]
    pub endpoint: Option<String>,
    #[serde(default)]
    pub api_key_config_key: Option<String>,
    /// Optional: specify the API key literal directly (takes precedence over api_key_config_key).
    /// For cases that should not go through configw lookup (e.g. temporary tests, custom endpoints).
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub quality_tier: ModelQualityTier,
    /// Defaults to false, matching the `models::is_vl_model` fallback for unknown models.
    #[serde(default)]
    pub is_vl: bool,
    /// Provider-native web search. Enable only when the request protocol has a clear wire mapping:
    /// DashScope Chat Completions uses `enable_search`, OpenAI Responses uses the built-in
    /// `web_search` tool; client-side tools are not part of this field.
    /// Defaults to false, matching the `models::search_enabled` fallback for unknown models.
    #[serde(default)]
    pub search_enabled: bool,
    /// Defaults to true, matching the `models::tools_enabled` fallback for unknown models.
    #[serde(default = "default_true")]
    pub tools_default_enabled: bool,
    /// Whether `cache_control: {"type":"ephemeral"}` can be injected onto message content blocks
    /// to enable explicit prompt caching.
    #[serde(default, alias = "supports_explicit_prompt_cache")]
    pub explicit_prompt_cache: bool,
    /// Optional: only effective for the `responses` protocol. When enabled, main requests carry
    /// `prompt_cache_key: <session id>` so the provider routes every request of one session to the
    /// same prompt-cache shard instead of hashing the shared system-prompt prefix, which collides
    /// across concurrent sessions and lowers hit rates. Encrypted-replay models on non-OpenCode
    /// gateways also get the key automatically for resource affinity: replayed reasoning item ids
    /// belong to one backing resource, so a gateway that spreads a session across resources rejects
    /// them. OpenCode uses its `x-opencode-session` header instead. Off by default otherwise:
    /// declare it only for gateways that accept the field (unknown fields are a 400 on strict
    /// relays).
    #[serde(default)]
    pub prompt_cache_key: bool,
    #[serde(default)]
    pub enable_thinking: bool,
    /// Total token budget for one request: prompt + reserved output combined.
    /// Copy the provider's "context" number here (e.g. `1048576` for a 1M model;
    /// `"1M"` / `"128k"` spellings are accepted). Rough scale: ~2 characters per
    /// token on Chinese-heavy text, so 1M tokens hold about 2MB of text.
    /// Used for the driver's dynamic compression budget estimation and for
    /// clamping the declared output cap to what still fits (see
    /// `clamp_with_estimated_prompt`): when unset, a conservative per-tier
    /// fallback applies (flagship 256k / strong 200k / standard 128k / basic
    /// 100k), which over-compresses history and squeezes the output cap on
    /// large-context tasks. An explicitly declared context window must be at
    /// least as large as either output cap.
    #[serde(
        default,
        alias = "context_window",
        alias = "max_context_tokens",
        deserialize_with = "deserialize_optional_usize_string_or_number"
    )]
    pub context_window_tokens: Option<usize>,
    /// Maximum tokens for a single response (visible text + hidden reasoning
    /// combined), sent using the protocol's output-cap field. Copy the provider's
    /// "output" number here (e.g. `131072`; `"128k"` accepted).
    /// Many OpenAI-compatible providers apply a conservative completion cap when the client does not specify one,
    /// truncating large `write_file` payloads / long documents mid-generation. Declaring a value close to the
    /// model's real limit mitigates truncation; an omitted budget leaves ordinary requests uncapped by the client.
    /// When both are declared, this must not exceed `context_window_tokens`.
    /// Equality leaves no separate prompt reserve, so the request clamp reduces
    /// the cap to what fits; on long tasks it can reach the 1024 floor and every
    /// response truncates.
    #[serde(
        default,
        alias = "max_tokens",
        deserialize_with = "deserialize_optional_u32_string_or_number"
    )]
    pub max_output_tokens: Option<u32>,
    /// Same budget, explicitly requesting the modern Chat Completions wire key on gateways.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_u32_string_or_number"
    )]
    pub max_completion_tokens: Option<u32>,
    /// Select the modern Chat cap key even for request-local limits, without
    /// requiring a registry budget. Does not by itself send a cap.
    #[serde(default)]
    pub use_max_completion_tokens: bool,
    /// Optional: request-layer prompt-token-per-minute preflight budget. Only when the model registry
    /// explicitly sets this field does the request layer wait before sending; when unset (or 0) the TPM preflight is
    /// skipped entirely, so a wrong default never penalizes different providers / keys.
    #[serde(default)]
    pub request_tpm_limit: Option<u64>,
    /// Optional: HTTP protocol dialect for requests. Most models default to
    /// `chat_completions`; only a few models (e.g. modelhub GPT-5.x) explicitly use
    /// `responses`. When unset, a compatible inference is made from the endpoint shape for smooth upgrades of historical configs.
    #[serde(default)]
    pub request_protocol: Option<RequestProtocolDialect>,
    /// Optional: only effective for the `responses` protocol. When enabled, requests carry
    /// `include: ["reasoning.encrypted_content"]` to request encrypted reasoning items, and replay the server-returned `reasoning` output
    /// item verbatim into the input on subsequent tool-call rounds within the same turn,
    /// letting the model retain the previous hop's reasoning context across a multi-step tool chain. Off by default: undeclared
    /// models behave unchanged, and when a gateway does not pass through `encrypted_content` the replay degrades to no replay automatically.
    #[serde(default)]
    pub reasoning_encrypted_replay: bool,
    /// Optional: whether a Chat Completions model requires exact replay of the assistant's
    /// `reasoning_content` verbatim on subsequent requests: tool-call rounds, and completed
    /// answers when the next request enables thinking with tools. This differs from protocols
    /// that only require the field to exist (it may be an empty string); off by default so
    /// unrelated models neither accumulate nor leak hidden reasoning text.
    #[serde(default)]
    pub reasoning_content_replay: bool,
    /// Subagent model preference (higher wins). Primary selection first favors
    /// candidates that satisfy the target quality tier.
    /// Defaults to 0; users can override it in ~/.config/rust_tools/models/ (or the legacy single-file
    /// ~/.config/rust_tools/models.json) to adjust preference without recompiling.
    #[serde(default)]
    pub subagent_priority: i32,

    /// Optional: how long the response stream may stay silent while *no* provider-declared work is
    /// in progress before the attempt is treated as a stalled connection (seconds). Unset keeps the
    /// runtime's calibrated connection bound (45s).
    ///
    /// Declare this for models whose gateway hides long stretches of work behind total wire silence:
    /// hidden thinking streams no content at all, and the quiet stretch does not always hold an open
    /// output item, so the default bound cuts healthy generations that would have continued (observed
    /// repeatedly on muse-spark-1.3 at xhigh effort, where the wire stayed silent past 45s after the
    /// narration and the whole generation was replayed). It widens only that no-declaration case: a
    /// provider-held open item and a stream that produced nothing yet keep their own allowances.
    #[serde(default)]
    pub stream_silence_timeout_secs: Option<u64>,

    /// Optional: override the adapter's reasoning-effort wire shape. Different model families behind the same gateway may use
    /// different fields (e.g. DashScope DeepSeek / GLM use the top-level `reasoning_effort`;
    /// undeclared Alibaba models do not send unconfirmed reasoning-effort fields).
    #[serde(default)]
    pub reasoning_effort_wire: Option<ReasoningEffortWire>,

    /// Accepted effort values on the wire. Empty preserves the provider dialect defaults.
    #[serde(default)]
    pub supported_reasoning_efforts: Vec<ReasoningEffort>,

    /// Optional: default reasoning effort tier. The concrete wire shape prefers the model-level override above, and otherwise comes
    /// from the provider adapter. CLI / `/model effort` command overrides take precedence over this.
    ///
    /// Values accepted in the model registry (models/ directory), case-insensitive:
    /// - `"auto"` / `"none"` / `"off"` or the field omitted: equivalent to `None`, no `reasoning_effort` in the request
    ///   (compatible with historical behavior);
    /// - `"minimal"` / `"low"` / `"medium"` / `"high"` / `"xhigh"` / `"max"`: the corresponding tiers.
    #[serde(
        default,
        alias = "reasoning_effort",
        rename = "default_reasoning_effort",
        deserialize_with = "deserialize_default_reasoning_effort"
    )]
    pub reasoning_effort: Option<ReasoningEffort>,

    /// The model's `reasoning_effort` conflicts with the `tools` parameter in the request body.
    /// Some gateways (e.g. bytedance modelhub) reject requests carrying both on `/v1/chat/completions`, returning
    /// 400 "Function tools with reasoning_effort are not
    /// supported". When true, the request layer automatically omits `reasoning_effort` whenever tools is non-empty;
    /// requests without tools still carry the field as usual,
    /// preserving thinking capability.
    #[serde(default)]
    pub reasoning_effort_conflicts_with_tools: bool,
    /// Ignored annotation slot so JSON files can carry reviewer notes
    /// (`"_comment": "..."`) without tripping `deny_unknown_fields`.
    /// Never read at runtime.
    #[serde(default)]
    pub _comment: Option<serde_json::Value>,
}

/// Deserialize a reasoning effort tier from a string; accepts literals such as `auto` / `none` / `off` as
/// "unset" semantics, equivalent to omitting the field.
fn deserialize_default_reasoning_effort<'de, D>(
    deserializer: D,
) -> Result<Option<ReasoningEffort>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    let raw = Option::<String>::deserialize(deserializer)?;
    let Some(value) = raw else {
        return Ok(None);
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "auto" | "none" | "off" | "default" | "null" => Ok(None),
        _ => match ReasoningEffort::parse(trimmed) {
            Some(level) => Ok(Some(level)),
            None => Err(serde::de::Error::custom(format!(
                "unknown default_reasoning_effort '{}': expected auto/minimal/low/medium/high/xhigh/max/off",
                trimmed
            ))),
        },
    }
}

/// Shared model-registry snapshot. `registry_state` reloads it when the stamps
/// from `registry_stamp` change. Previous allocations stay live across reloads
/// so callers can retain the returned `&'static ModelDef` references.
struct RegistryState {
    user_models: Vec<ModelDef>,
    builtin_models: Vec<ModelDef>,
    user_by_key: SkipMap<String, usize>,
    builtin_by_key: SkipMap<String, usize>,
    user_by_name: SkipMap<String, usize>,
    builtin_by_name: SkipMap<String, usize>,
    /// On-disk stamp this snapshot was loaded from, used to detect reloads.
    stamp: Option<(Option<SystemTime>, Option<SystemTime>)>,
}

fn empty_registry_state() -> &'static RegistryState {
    Box::leak(Box::new(RegistryState {
        user_models: Vec::new(),
        builtin_models: Vec::new(),
        user_by_key: SkipMap::default(),
        builtin_by_key: SkipMap::default(),
        user_by_name: SkipMap::default(),
        builtin_by_name: SkipMap::default(),
        stamp: None,
    }))
}

static REGISTRY: LazyLock<Mutex<&'static RegistryState>> =
    LazyLock::new(|| Mutex::new(empty_registry_state()));

#[cfg(test)]
thread_local! {
    static TEST_REGISTRY: std::cell::Cell<Option<&'static RegistryState>> = const { std::cell::Cell::new(None) };
}

/// Shadow bundled entries for one test thread without changing the process environment.
#[cfg(test)]
pub(super) fn with_test_user_models<T>(user_models: Vec<ModelDef>, f: impl FnOnce() -> T) -> T {
    let base = registry_state().expect("load test model registry");
    let state = Box::leak(Box::new(RegistryState {
        user_by_key: build_user_key_index(&user_models),
        user_by_name: build_user_name_index(&user_models),
        builtin_models: base.builtin_models.clone(),
        builtin_by_key: build_builtin_key_index(&base.builtin_models),
        builtin_by_name: build_builtin_name_index(&base.builtin_models),
        user_models,
        stamp: None,
    }));
    struct Restore(Option<&'static RegistryState>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_REGISTRY.set(self.0);
        }
    }
    let _restore = Restore(TEST_REGISTRY.replace(Some(state)));
    f()
}

/// Reload stamps are the newest JSON-file modification times in each directory,
/// or the legacy user file's time when its directory is absent. Computing the
/// stamps scans the directories; unchanged stamps reuse the parsed registry.

fn registry_stamp() -> Option<(Option<SystemTime>, Option<SystemTime>)> {
    let builtin_stamp = dir_stamp(&builtin_config_dir());
    let user_stamp = user_registry_stamp();
    Some((builtin_stamp, user_stamp))
}

fn dir_stamp(dir: &Path) -> Option<SystemTime> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut newest: Option<SystemTime> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file()
            || !path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        let modified = entry.metadata().and_then(|meta| meta.modified()).ok();
        if let Some(modified) = modified
            && newest.is_none_or(|current| modified > current)
        {
            newest = Some(modified);
        }
    }
    newest
}

/// The user registry is either the new-format directory (with its own stamp)
/// or the legacy single file (whose mtime is the stamp).
fn user_registry_stamp() -> Option<SystemTime> {
    let dir = user_config_dir();
    if dir.is_dir() {
        return dir_stamp(&dir);
    }
    std::fs::metadata(legacy_user_config_path())
        .and_then(|meta| meta.modified())
        .ok()
}

/// Reload the registry when the on-disk stamp moved. A broken registry is kept
/// out of the cache (the previous snapshot stays live) and the load error is
/// returned to the caller, so a transient edit neither poisons the cache nor
/// aborts the process.
fn registry_state() -> Result<&'static RegistryState, String> {
    #[cfg(test)]
    if let Some(state) = TEST_REGISTRY.get() {
        return Ok(state);
    }
    let stamp = registry_stamp();
    let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    if registry.stamp == stamp && stamp.is_some() {
        return Ok(*registry);
    }
    let user_models = load_user_models()?;
    let builtin_models = load_builtin_models()?;
    let state = Box::leak(Box::new(RegistryState {
        user_by_key: build_user_key_index(&user_models),
        user_by_name: build_user_name_index(&user_models),
        builtin_by_key: build_builtin_key_index(&builtin_models),
        builtin_by_name: build_builtin_name_index(&builtin_models),
        user_models,
        builtin_models,
        stamp,
    }));
    *registry = state;
    Ok(state)
}

fn lookup_key(value: &str) -> String {
    let mut normalized = String::new();
    let mut pending_dash = false;
    for ch in value.trim().to_ascii_lowercase().chars() {
        if ch.is_whitespace() {
            if !normalized.is_empty() {
                pending_dash = true;
            }
            continue;
        }
        if pending_dash && !normalized.ends_with('-') {
            normalized.push('-');
        }
        pending_dash = false;
        normalized.push(ch);
    }
    normalized.trim_matches('-').to_string()
}

pub fn adapter_slug(adapter: ApiProvider) -> &'static str {
    match adapter {
        ApiProvider::Alibaba => "alibaba",
        ApiProvider::Compatible => "compatible",
        ApiProvider::OpenAi => "openai",
        ApiProvider::OpenCode => "opencode",
    }
}

pub fn platform_slug(model: &ModelDef) -> String {
    model
        .platform
        .as_deref()
        .map(str::trim)
        .filter(|platform| !platform.is_empty())
        .map(lookup_key)
        .filter(|platform| !platform.is_empty())
        .unwrap_or_else(|| adapter_slug(model.adapter).to_string())
}

pub fn platform_label(model: &ModelDef) -> String {
    platform_slug(model)
}

pub fn model_handle(model: &ModelDef) -> String {
    // If name is in encrypted form (enc: prefix), use the key as the display name
    // to avoid showing garbled enc:xxx-<platform> in the completion panel.
    let is_encrypted = model.name.starts_with("enc:");
    let name = if is_encrypted {
        String::new()
    } else {
        lookup_key(&model.name)
    };
    if name.is_empty() {
        return lookup_key(&model.key);
    }
    format!("{}-{}", name, platform_slug(model))
}

pub fn legacy_adapter_handle(model: &ModelDef) -> Option<String> {
    let is_encrypted = model.name.starts_with("enc:");
    if is_encrypted {
        return None;
    }
    let name = lookup_key(&model.name);
    if name.is_empty() {
        return None;
    }
    let legacy = format!("{}-{}", name, adapter_slug(model.adapter));
    if legacy.eq_ignore_ascii_case(&model_handle(model)) {
        None
    } else {
        Some(legacy)
    }
}

/// User model registry directory (new format, recommended): `~/.config/rust_tools/models/`,
/// following the same convention as the built-in `models/` directory (one JSON file per model).
fn user_config_dir() -> PathBuf {
    let home = expanduser("~/.config/rust_tools/models");
    match home {
        std::borrow::Cow::Owned(s) => PathBuf::from(s),
        std::borrow::Cow::Borrowed(s) => PathBuf::from(s),
    }
}

/// Legacy format compatibility: single-file `~/.config/rust_tools/models.json` user overrides.
/// The new directory format takes precedence when present; the legacy file is only a fallback.
fn legacy_user_config_path() -> PathBuf {
    let home = expanduser("~/.config/rust_tools/models.json");
    match home {
        std::borrow::Cow::Owned(s) => PathBuf::from(s),
        std::borrow::Cow::Borrowed(s) => PathBuf::from(s),
    }
}

fn builtin_config_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models")
}

/// Parse a single model file: supports both a single object `{...}` and an object array `[{...}]`.
/// Returns `None` on read/parse/validation failure (error already printed).
fn load_models_from_file(path: &Path) -> Option<Vec<ModelDef>> {
    let content = match std::fs::read_to_string(path) {
        Ok(content) => content,
        Err(e) => {
            eprintln!("[model_names] failed to read {}: {}", path.display(), e);
            return None;
        }
    };
    // Parse as an array first (for merged files), then as a single object on failure.
    if let Ok(models) = serde_json::from_str::<Vec<ModelDef>>(&content) {
        for model in &models {
            if let Err(reason) = validate_model_def(model, path) {
                eprintln!(
                    "[model_names] invalid model in {}: {}",
                    path.display(),
                    reason
                );
                return None;
            }
        }
        return Some(models);
    }
    match serde_json::from_str::<ModelDef>(&content) {
        Ok(model) => {
            if let Err(reason) = validate_model_def(&model, path) {
                eprintln!(
                    "[model_names] invalid model in {}: {}",
                    path.display(),
                    reason
                );
                return None;
            }
            Some(vec![model])
        }
        Err(e) => {
            eprintln!("[model_names] failed to parse {}: {}", path.display(), e);
            None
        }
    }
}

impl ModelDef {
    pub(super) fn output_cap(&self) -> Option<u32> {
        self.max_output_tokens.or(self.max_completion_tokens)
    }
}

/// Reject unusable declared values before publishing a registry snapshot.
/// Empty keys, zero limits, and output caps strictly above an explicitly declared
/// context window are errors; suspicious values only produce warnings.
fn validate_model_def(model: &ModelDef, path: &Path) -> Result<(), String> {
    if model.key.trim().is_empty() {
        return Err("model with empty `key` will never resolve; check for a typo".to_string());
    }
    if model.name.trim().is_empty() {
        eprintln!(
            "[model_names] {}: model '{}' has an empty `name`; request routing falls back to the key",
            path.display(),
            model.key
        );
    }
    if let Some(window) = model.context_window_tokens {
        if window == 0 {
            return Err(format!(
                "model '{}' declares context_window_tokens 0; omit the field for the tier fallback or declare the provider's context number",
                model.key
            ));
        } else if window < 8_192 {
            eprintln!(
                "[model_names] {}: model '{}' declares a suspiciously small window {window}; prompt clamping may squeeze the output cap to the floor",
                path.display(),
                model.key
            );
        }
    }
    let cap = match (model.max_output_tokens, model.max_completion_tokens) {
        (Some(_), Some(_)) => {
            return Err(format!(
                "model '{}' declares both max_output_tokens (alias max_tokens) and max_completion_tokens; choose one output cap",
                model.key
            ));
        }
        (Some(out), None) => Some(("max_output_tokens (alias max_tokens)", out)),
        (None, Some(out)) => Some(("max_completion_tokens", out)),
        (None, None) => None,
    };
    if let Some((field, out)) = cap {
        if out == 0 {
            return Err(format!(
                "model '{}' declares {field} 0; omit the field to send no cap or declare the provider's output number",
                model.key
            ));
        }
        if let Some(window) = model.context_window_tokens
            && out as usize > window
        {
            return Err(format!(
                "model '{}' declares {field} {out} above context window {window}; declare a window at least as large as the cap",
                model.key
            ));
        }
    }
    if model.stream_silence_timeout_secs == Some(0) {
        return Err(format!(
            "model '{}' declares stream_silence_timeout_secs 0; omit the field to keep the default connection bound",
            model.key
        ));
    }
    if let Some(endpoint) = model.endpoint.as_deref()
        && endpoint.trim().is_empty()
    {
        eprintln!(
            "[model_names] {}: model '{}' declares an empty `endpoint`; it is treated as unset",
            path.display(),
            model.key
        );
    }
    Ok(())
}

/// Load JSON model files in filename order for deterministic indexing.
/// With `strict` set, any file read, parse, or validation error fails the load;
/// otherwise invalid files are skipped. Both registry loaders use strict mode.
fn load_models_from_dir(dir: &Path, strict: bool) -> Option<Vec<ModelDef>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => {
            eprintln!("[model_names] failed to read {}: {}", dir.display(), e);
            return None;
        }
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    paths.sort();
    let mut models = Vec::new();
    for path in paths {
        match load_models_from_file(&path) {
            Some(file_models) => models.extend(file_models),
            None if strict => return None,
            None => {}
        }
    }
    // Duplicate keys in one directory shadow each other in the key index (last
    // file wins). Reject so a copy-paste `key` does not silently hide a model.
    // User-overrides-builtin shadowing across registries is intentional and
    // not affected here.
    let mut keys: Vec<String> = models.iter().map(|m| lookup_key(&m.key)).collect();
    keys.sort();
    for pair in keys.windows(2) {
        if !pair[0].is_empty() && pair[0] == pair[1] {
            eprintln!(
                "[model_names] duplicate model key '{}' in {}; fix the copy-paste `key`",
                pair[0],
                dir.display()
            );
            return None;
        }
    }
    Some(models)
}

fn load_user_models() -> Result<Vec<ModelDef>, String> {
    // The directory takes precedence over the legacy single file. Propagate
    // load failures so the cache can retain the previous registry snapshot.
    let dir = user_config_dir();
    if dir.is_dir() {
        return load_models_from_dir(&dir, true).ok_or_else(|| {
            format!(
                "[model_names] failed to load user models from {}",
                dir.display()
            )
        });
    }
    let legacy = legacy_user_config_path();
    if legacy.exists() {
        load_models_from_file(&legacy).ok_or_else(|| {
            format!(
                "[model_names] failed to load user models from {}",
                legacy.display()
            )
        })
    } else {
        Ok(Vec::new())
    }
}

fn load_builtin_models() -> Result<Vec<ModelDef>, String> {
    let dir = builtin_config_dir();
    if !dir.is_dir() {
        return Err(format!(
            "[model_names] builtin models dir not found at {}",
            dir.display()
        ));
    }
    load_models_from_dir(&dir, true).ok_or_else(|| {
        format!(
            "[model_names] failed to load builtin models from {}",
            dir.display()
        )
    })
}

fn build_user_key_index(models: &[ModelDef]) -> SkipMap<String, usize> {
    let mut index = SkipMap::default();
    // Phase 1: unique identifiers (handles, keys, declared aliases).
    for (i, m) in models.iter().enumerate() {
        insert_model_key_aliases(&mut index, m, i);
    }
    insert_legacy_aliases_after_keys(&mut index, models);
    index
}

fn build_builtin_key_index(models: &[ModelDef]) -> SkipMap<String, usize> {
    let mut index = SkipMap::default();
    // Phase 1: unique identifiers (handles, keys, declared aliases).
    for (i, m) in models.iter().enumerate() {
        insert_model_key_aliases(&mut index, m, i);
    }
    insert_legacy_aliases_after_keys(&mut index, models);
    index
}

/// Insert legacy `name-adapter` aliases only when they do not collide with
/// handles, keys, or declared aliases already in the index. This keeps a legacy
/// alias from hijacking another entry's explicit identifier.
fn insert_legacy_aliases_after_keys(index: &mut SkipMap<String, usize>, models: &[ModelDef]) {
    for (i, m) in models.iter().enumerate() {
        if let Some(legacy) = legacy_adapter_handle(m) {
            let key = lookup_key(&legacy);
            if !key.is_empty() && !index.contains_key(&key) {
                index.insert(key, i);
            }
        }
    }
}

fn insert_key_alias(index: &mut SkipMap<String, usize>, alias: &str, i: usize) {
    let key = lookup_key(alias);
    if !key.is_empty() {
        index.insert(key, i);
    }
}

fn insert_model_key_aliases(index: &mut SkipMap<String, usize>, model: &ModelDef, i: usize) {
    insert_key_alias(index, &model_handle(model), i);
    insert_key_alias(index, &model.key, i);
    for alias in &model.aliases {
        insert_key_alias(index, alias, i);
    }
}

fn build_user_name_index(models: &[ModelDef]) -> SkipMap<String, usize> {
    let mut index = SkipMap::default();
    for (i, m) in models.iter().enumerate() {
        let key = lookup_key(&m.name);
        if !key.is_empty() && !index.contains_key(&key) {
            index.insert(key, i);
        }
    }
    index
}

fn build_builtin_name_index(models: &[ModelDef]) -> SkipMap<String, usize> {
    let mut index = SkipMap::default();
    for (i, m) in models.iter().enumerate() {
        let key = lookup_key(&m.name);
        if !key.is_empty() && !index.contains_key(&key) {
            index.insert(key, i);
        }
    }
    index
}

pub fn all() -> Vec<&'static ModelDef> {
    let state = match registry_state() {
        Ok(state) => state,
        Err(e) => {
            eprintln!("{e}");
            return Vec::new();
        }
    };
    let mut seen = SkipSet::new(16);
    let mut result = Vec::new();

    for m in state.user_models.iter() {
        let key = lookup_key(&model_handle(m));
        if seen.insert(key) {
            result.push(m);
        }
    }

    for m in state.builtin_models.iter() {
        let key = lookup_key(&model_handle(m));
        if seen.insert(key) {
            result.push(m);
        }
    }

    result
}

pub fn find_by_name(name: &str) -> Option<&'static ModelDef> {
    find_name_in(registry_state().ok()?, name)
}

pub fn find_by_key(key: &str) -> Option<&'static ModelDef> {
    find_key_in(registry_state().ok()?, key)
}

/// Key-index lookup inside one snapshot; user entries shadow builtin entries.
fn find_key_in<'a>(state: &'a RegistryState, key: &str) -> Option<&'a ModelDef> {
    let key_lower = lookup_key(key);

    if let Some(&i) = state.user_by_key.get_ref(&key_lower) {
        return Some(&state.user_models[i]);
    }

    state
        .builtin_by_key
        .get_ref(&key_lower)
        .map(|&i| &state.builtin_models[i])
}

/// Compare replay tags with the same key and handle index used by model selection.
pub(super) fn same_replay_model(source: &str, request: &str) -> bool {
    if source == request {
        return !request.is_empty();
    }
    let Ok(state) = registry_state() else {
        return false;
    };
    find_key_in(state, source)
        .zip(find_key_in(state, request))
        .is_some_and(|(source, request)| std::ptr::eq(source, request))
}

/// Name-index lookup inside one snapshot; user entries shadow builtin entries.
fn find_name_in<'a>(state: &'a RegistryState, name: &str) -> Option<&'a ModelDef> {
    let name_lower = lookup_key(name);

    if let Some(&i) = state.user_by_name.get_ref(&name_lower) {
        return Some(&state.user_models[i]);
    }

    state
        .builtin_by_name
        .get_ref(&name_lower)
        .map(|&i| &state.builtin_models[i])
}

/// Resolve by key index first, then by name index. Both lookups run on one
/// registry snapshot: a second `registry_state` call would re-stat both
/// registry directories and could observe a different registry than the key
/// lookup did.
pub fn find_by_identifier(identifier: &str) -> Option<&'static ModelDef> {
    let trimmed = identifier.trim();
    if trimmed.is_empty() {
        return None;
    }
    let state = registry_state().ok()?;
    find_key_in(state, trimmed).or_else(|| find_name_in(state, trimmed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::time::{Duration, UNIX_EPOCH};

    /// Registry entry whose `name` is absent from the key index, so the name
    /// fallback is its only resolution path.
    const NAME_ONLY_KEY: &str = "hermetic-name-fallback";
    const NAME_ONLY_NAME: &str = "Hermetic Name Fallback Fixture";

    /// Points `HOME` at a scratch tree until dropped, so `expanduser("~/.config/...")`
    /// resolves there instead of the developer's real registry. Restores the previous
    /// value on drop, so a failed assertion cannot leak the scratch home into later
    /// tests. Declare it after the `ENV_LOCK` guard so the restore stays serialized.
    struct FakeHome(Option<OsString>);

    impl FakeHome {
        fn set(home: &Path) -> Self {
            let previous = std::env::var_os("HOME");
            // SAFETY: the caller holds `ENV_LOCK`, which serializes environment mutation.
            unsafe { std::env::set_var("HOME", home) };
            Self(previous)
        }
    }

    impl Drop for FakeHome {
        fn drop(&mut self) {
            // SAFETY: dropped before the caller releases `ENV_LOCK`.
            match &self.0 {
                Some(previous) => unsafe { std::env::set_var("HOME", previous) },
                None => unsafe { std::env::remove_var("HOME") },
            }
        }
    }

    #[test]
    fn chat_cap_validation_names_the_declared_field() {
        for key in ["max_output_tokens", "max_tokens", "max_completion_tokens"] {
            for cap in [0, 8192] {
                let def = serde_json::from_value(serde_json::json!({
                    "key":"cap-fixture", "name":"cap-fixture", "context_window_tokens":8192,
                    (key):cap,
                }))
                .unwrap();
                let err = validate_model_def(&def, Path::new("fixture")).unwrap_err();
                assert!(err.contains(key) && err.contains(&cap.to_string()), "{err}");
            }
        }
        let both = serde_json::from_value(serde_json::json!({
            "key":"cap-fixture", "name":"cap-fixture", "max_tokens":100, "max_completion_tokens":200,
        })).unwrap();
        let err = validate_model_def(&both, Path::new("fixture")).unwrap_err();
        assert!(
            err.contains("max_tokens") && err.contains("max_completion_tokens"),
            "{err}"
        );
    }

    /// A `name` that is absent from the key index must resolve through the
    /// name fallback to the entry `find_by_name` returns, while unknown and
    /// blank identifiers stay unresolved. The registry is a fixture under a
    /// scratch `HOME`, so the outcome never depends on the developer's real
    /// `~/.config/rust_tools/models` or on which builtin entries exist.
    #[test]
    fn identifier_falls_back_to_name_and_rejects_unknown() {
        let _guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());

        let root = std::env::temp_dir().join(format!(
            "rust_tools_model_names_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let models_dir = root.join(".config/rust_tools/models");
        std::fs::create_dir_all(&models_dir).unwrap();
        let fixture_path = models_dir.join("name_only.json");
        let fixture = serde_json::json!({
            "key": NAME_ONLY_KEY,
            "name": NAME_ONLY_NAME,
            "adapter": "compatible",
            "quality_tier": "standard",
        });
        std::fs::write(&fixture_path, fixture.to_string()).unwrap();
        // The registry cache is keyed by the newest on-disk mtime. Pin a fixed
        // stamp so the scratch registry always replaces the previously cached
        // snapshot, whatever the filesystem's timestamp granularity.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture_path)
            .unwrap()
            .set_modified(UNIX_EPOCH + Duration::from_secs(1_000_000_000))
            .unwrap();

        let _home = FakeHome::set(&root);

        // Sanity: the scratch registry is live under the fake HOME.
        find_by_key(NAME_ONLY_KEY).expect("scratch registry loaded under the fake HOME");
        // Precondition: the name is not a key, alias, or handle, so only the
        // name index can resolve it.
        assert!(
            find_by_key(NAME_ONLY_NAME).is_none(),
            "fixture name must stay out of the key index"
        );
        let expected = find_by_name(NAME_ONLY_NAME).expect("name resolves through the name index");
        assert_eq!(expected.key, NAME_ONLY_KEY);

        let resolved = find_by_identifier(NAME_ONLY_NAME).expect("name fallback resolves");
        assert_eq!(resolved.key, expected.key);
        assert_eq!(resolved.name, expected.name);

        // Trimming and case folding apply before either index is consulted.
        let padded = format!("  {}  ", NAME_ONLY_NAME.to_ascii_uppercase());
        let resolved = find_by_identifier(&padded).expect("padded uppercase name resolves");
        assert_eq!(resolved.key, expected.key);

        // A real key still resolves through the key index.
        let resolved =
            find_by_identifier(NAME_ONLY_KEY).expect("key resolves through the key index");
        assert_eq!(resolved.key, NAME_ONLY_KEY);

        assert!(find_by_identifier("__no_such_model_identifier__").is_none());
        assert!(find_by_identifier("   \t ").is_none());

        let _ = std::fs::remove_dir_all(&root);
    }
}
