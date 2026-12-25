//! Built-in tool metadata loading.
//!
//! One JSON file per tool: `src/bin/ai/tool_descriptions/<tool>.json`,
//! shaped like:
//!
//! ```json
//! {
//!   "name": "read_file",
//!   "description": "...",
//!   "parameters": { "type": "object", "properties": { ... } },
//!   "first_use_guidance": "...",
//!   "raw_body_parameter": "command",
//!   "groups": ["builtin", "core"]
//! }
//! ```
//!
//! `parameters` is the compact JSON Schema used in model-visible tool definitions.
//! Optional `first_use_guidance` is injected once after the tool's first call in
//! each user turn, so detailed operational guidance does not occupy every
//! request. `groups` lists the tool's turn groups using names from [`ToolGroup`]
//! in `registry::tool_groups`. It determines group loading and the `builtin`
//! eligibility flag for `enable_tools`. The separate `hidden` flag controls
//! eager-load deferral and hidden-tool gating.
//! `execute` is a Rust function and must stay in code; description,
//! parameters schema, and group membership are declarative metadata and live
//! here.
//! Optional `raw_body_parameter` names the string parameter that receives a
//! bare XML body such as `<execute_command>pwd</execute_command>`. Recovery
//! must not infer it from `required`: session-capable tools intentionally allow
//! calls without their primary string argument.
//!
//! At compile time, build.rs scans this directory, embeds every file with
//! `include_str!`, and generates `BUILTIN_TOOL_DESCRIPTION_FILES`; the files are
//! parsed and cached on first runtime access.
//!
//! Users may place same-named override files in these locations (partial files
//! are supported), ordered from highest to lowest priority:
//! 1. The directory named by `AIO_TOOL_DESCRIPTIONS_DIR`
//! 2. The directory named by `ai.tool_descriptions.dir` (configured in `~/.configW`)
//! 3. `~/.config/rust_tools/tool_descriptions/`
//! 4. `tool_descriptions/` next to the executable
//!
//! The registration site keeps empty description placeholders and no group literals.
//! Parse errors and unknown group names are reported and the entry is skipped.
//! Missing metadata falls back to the registration description, an empty object
//! schema, and no groups. Empty descriptions or omitted groups do not discard
//! otherwise parsed fields; `every_registered_tool_has_builtin_metadata` enforces
//! complete, usable metadata and matching filenames for built-in registrations.
//!
//! A user override file may omit optional fields to change only part of a
//! tool's metadata. Omitted `parameters`, `first_use_guidance`,
//! `raw_body_parameter`, `groups`, and `hidden` inherit from the entry being
//! replaced, so a `description` override retains the schema and turn groups.
//! An explicit `groups: []` declares no group membership.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;
use serde_json::Value;

use crate::ai::config_schema::AiConfig;
use crate::commonw::{configw, utils::expanduser};

use super::tool_groups::ToolGroup;

include!(concat!(env!("OUT_DIR"), "/tool_description_files.rs"));

/// JSON shape of one tool metadata file.
#[derive(Debug, Deserialize)]
struct ToolMetadataFile {
    name: String,
    description: String,
    // An absent field inherits from a user override's base entry. An explicit
    // empty string disables inherited guidance for that tool.
    first_use_guidance: Option<String>,
    // Optional explicit raw-body parameter. Absent inherits from the entry
    // being replaced; an explicit empty string disables inheritance.
    raw_body_parameter: Option<String>,
    // Distinguish "field absent" (None) from a declared schema: a user override
    // that omits the field inherits the entry being replaced instead of
    // resetting the tool's input schema to the empty default. Built-in files
    // pass `base = None`, so an absent schema still degrades to the empty
    // object (the coverage test requires a valid object schema for every
    // built-in tool).
    parameters: Option<Value>,
    // Distinguish "field absent" (None) from "declared empty" (Some(vec![])).
    // The coverage test requires the field to be present for every built-in
    // tool; empty is reserved for driver-injected-only tools.
    groups: Option<Vec<String>>,
    // Distinguish "field absent" (None) from "declared false" (Some(false)):
    // a user override that omits the field inherits the entry being replaced,
    // while an explicit `false` un-hides a built-in hidden primitive.
    hidden: Option<bool>,
}

fn empty_parameters() -> Value {
    serde_json::json!({ "type": "object" })
}

#[derive(Debug, Clone)]
pub(crate) struct ToolMetadata {
    pub(crate) description: String,
    pub(crate) parameters: Value,
    pub(crate) first_use_guidance: Option<String>,
    /// Parameter that receives a bare XML body, when the tool supports one.
    pub(crate) raw_body_parameter: Option<String>,
    // Stable slices avoid allocation in group lookups. Parsed group storage
    // is leaked, and the effective metadata is cached in OnceLock.
    pub(crate) groups: &'static [ToolGroup],
    // Tools marked hidden stay out of the default model's `enable_tools`
    // catalog: their schemas are only meaningful to agents that manage kernel
    // processes / IPC (e.g. the executor primitives), so they are gated behind
    // an explicit group declaration (see `registry::common::group_gates_hidden_tools`).
    // The flag is orthogonal to group membership: a core tool (apply_patch /
    // read_file) that also carries the executor tag is NOT hidden, because it
    // must stay resident for every agent.
    pub(crate) hidden: bool,
}

/// Parse a metadata file into its declared fields (no inheritance). Returns
/// the inner `name` so the caller can resolve the entry being replaced for
/// optional-field inheritance.
fn parse_metadata_file(content: &str, source: &str) -> Option<(String, ToolMetadataFile)> {
    match serde_json::from_str::<ToolMetadataFile>(content) {
        Ok(file) => Some((file.name.clone(), file)),
        Err(err) => {
            eprintln!("[tools] failed to parse tool metadata from {source}: {err}");
            None
        }
    }
}

/// Build effective [`ToolMetadata`], inheriting each omitted optional field from
/// the replaced entry. Built-in files have no base, so optional fields use
/// defaults. An override can change only the description without losing the
/// tool's schema, guidance, or group membership.
fn finalize_metadata(
    file: ToolMetadataFile,
    base: Option<&ToolMetadata>,
    source: &str,
) -> Option<ToolMetadata> {
    let groups = match file.groups {
        Some(names) => match parse_groups(names) {
            Ok(groups) => groups,
            Err(err) => {
                eprintln!("[tools] failed to parse tool metadata from {source}: {err}");
                return None;
            }
        },
        None => base.map_or(&[][..], |b| b.groups),
    };
    let parameters = match file.parameters {
        Some(parameters) => parameters,
        None => base.map_or_else(empty_parameters, |b| b.parameters.clone()),
    };
    let first_use_guidance = match file.first_use_guidance {
        Some(guidance) => (!guidance.trim().is_empty()).then_some(guidance),
        None => base.and_then(|b| b.first_use_guidance.clone()),
    };
    let raw_body_parameter = match file.raw_body_parameter {
        Some(parameter) => (!parameter.trim().is_empty()).then_some(parameter),
        None => base.and_then(|b| b.raw_body_parameter.clone()),
    };
    Some(ToolMetadata {
        description: file.description,
        parameters,
        first_use_guidance,
        raw_body_parameter,
        groups,
        hidden: file
            .hidden
            .unwrap_or_else(|| base.map_or(false, |b| b.hidden)),
    })
}

/// Resolve the JSON `groups` array against the closed [`ToolGroup`] vocabulary.
/// Unknown names are a hard parse error (the whole file is rejected), so a
/// typo cannot silently detach a tool from every turn that would otherwise
/// load it. Duplicates are dropped.
fn parse_groups(names: Vec<String>) -> Result<&'static [ToolGroup], String> {
    let mut groups: Vec<ToolGroup> = Vec::with_capacity(names.len());
    for name in names {
        let group = ToolGroup::from_name(&name)
            .ok_or_else(|| format!("unknown tool group {name:?} (see registry::tool_groups)"))?;
        if !groups.contains(&group) {
            groups.push(group);
        }
    }
    Ok(Box::leak(groups.into_boxed_slice()) as &'static [ToolGroup])
}

/// User-defined tool metadata directories, ordered lowest to highest priority
/// (`load_metadata` applies them in order, so the last entry wins). See the
/// module documentation.
fn user_tool_description_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();

    // 4. Next to the executable (lowest priority).
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let dir = exe_dir.join("tool_descriptions");
            if dir.is_dir() {
                dirs.push(dir);
            }
        }
    }

    // 3. ~/.config/rust_tools/tool_descriptions/.
    if let Some(home) = std::env::var_os("HOME") {
        let dir = PathBuf::from(home).join(".config/rust_tools/tool_descriptions");
        if dir.is_dir() {
            dirs.push(dir);
        }
    }

    // 2. The ai.tool_descriptions.dir config key (~/.configW).
    if let Some(raw) = configw::get_all_config().get_opt(AiConfig::TOOL_DESCRIPTIONS_DIR) {
        let raw = raw.trim().to_string();
        if !raw.is_empty() {
            let dir = PathBuf::from(expanduser(&raw).as_ref());
            if dir.is_dir() {
                dirs.push(dir);
            }
        }
    }

    // 1. The AIO_TOOL_DESCRIPTIONS_DIR environment variable (highest priority).
    if let Ok(dir) = std::env::var("AIO_TOOL_DESCRIPTIONS_DIR") {
        let dir = PathBuf::from(dir);
        if dir.is_dir() {
            dirs.push(dir);
        }
    }

    dirs
}

fn load_user_dir(dir: &Path, into: &mut HashMap<String, ToolMetadata>) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let source = path.display().to_string();
        match std::fs::read_to_string(&path) {
            Ok(content) => {
                if let Some((name, file)) = parse_metadata_file(&content, &source) {
                    let base = into.get(&name);
                    if let Some(metadata) = finalize_metadata(file, base, &source) {
                        into.insert(name, metadata);
                    }
                }
            }
            Err(err) => {
                eprintln!("[tools] failed to read {source}: {err}");
            }
        }
    }
}

/// Built-in metadata embedded at compile time. Kept separate so tests can
/// validate complete registry coverage without user-directory overrides.
fn load_builtin_metadata() -> HashMap<String, ToolMetadata> {
    let mut metadata = HashMap::new();
    for (name, content) in BUILTIN_TOOL_DESCRIPTION_FILES {
        let source = format!("builtin:{name}");
        if let Some((parsed_name, mut file)) = parse_metadata_file(content, &source) {
            if let Some(parameters) = file.parameters.as_mut() {
                crate::ai::tools::task_tools::backends::backend_registry()
                    .expand_tool_schema(parameters);
            }
            if let Some(entry) = finalize_metadata(file, None, &source) {
                metadata.insert(parsed_name, entry);
            }
        }
    }
    metadata
}

fn load_metadata() -> &'static HashMap<String, ToolMetadata> {
    static CACHE: OnceLock<HashMap<String, ToolMetadata>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut metadata = load_builtin_metadata();
        // Apply user-directory overrides from low to high priority.
        for dir in user_tool_description_dirs() {
            load_user_dir(&dir, &mut metadata);
        }
        metadata
    })
}

/// Return a non-empty effective description, or the registration fallback when
/// metadata is missing or its description is blank.
pub(crate) fn tool_description(name: &str, fallback: &str) -> String {
    let metadata = load_metadata();
    metadata
        .get(name)
        .map(|m| m.description.clone())
        .filter(|description| !description.trim().is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

/// Return the effective schema after overrides and inheritance; missing
/// metadata uses an empty object schema.
pub(crate) fn tool_parameters(name: &str) -> Value {
    let mut parameters = load_metadata()
        .get(name)
        .map(|m| m.parameters.clone())
        .unwrap_or_else(empty_parameters);
    if super::common::irreversible_tool(name).is_some() {
        // Keep this optional in the wire schema so missing IDs reach the gate's recovery note.
        if let Some(schema) = parameters.as_object_mut()
            && let Some(properties) = schema
                .entry("properties")
                .or_insert_with(|| serde_json::json!({}))
                .as_object_mut()
        {
            properties.insert(
                crate::ai::tools::decision_receipts::RECEIPT_ID_ARGUMENT.to_owned(),
                serde_json::json!({"type": "string", "description": "Required before dispatch: fresh decision_receipt ID for these exact arguments."}),
            );
        }
    }
    parameters
}

/// Returns detailed guidance to inject after this tool's first call in a user
/// turn. Empty or missing guidance means no injection.
pub(crate) fn tool_first_use_guidance(name: &str) -> Option<&'static str> {
    load_metadata()
        .get(name)
        .and_then(|metadata| metadata.first_use_guidance.as_deref())
}

/// Returns the parameter that receives a bare XML body for a built-in tool.
///
/// This is explicit metadata rather than a `required`-schema inference: a tool
/// may allow calls without its primary argument (for example, polling an
/// existing command session), while a bare `<tool>text</tool>` body still has
/// an unambiguous destination.
pub(crate) fn tool_raw_body_parameter(name: &str) -> Option<String> {
    load_metadata()
        .get(name)
        .and_then(|metadata| metadata.raw_body_parameter.clone())
}

/// Group membership of a registered tool, sourced from the `groups` field of
/// its metadata JSON (`tool_descriptions/<tool>.json`). This is the single
/// source of truth for group membership — the Rust `ToolSpec` carries no
/// group data, and the name vocabulary is the closed [`ToolGroup`] enum. An
/// empty slice means the tool belongs to no group (e.g. driver-injected
/// control tools). Missing metadata also yields `&[]`; the coverage test pins
/// that every built-in tool declares the field.
pub(crate) fn tool_groups(name: &str) -> &'static [ToolGroup] {
    load_metadata().get(name).map(|m| m.groups).unwrap_or(&[])
}

/// Whether a tool is hidden from the default model's `enable_tools` catalog.
/// Hidden tools carry the `hidden` flag in their metadata JSON
/// (`tool_descriptions/<tool>.json`); they only become visible to agents that
/// declare a group gating hidden tools (see `registry::common::group_gates_hidden_tools`).
/// Missing metadata yields `false`, so this never hides a driver-injected tool.
pub(crate) fn tool_is_hidden(name: &str) -> bool {
    load_metadata().get(name).map(|m| m.hidden).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::tools::registry::common::ToolRegistration;

    #[test]
    fn builtin_metadata_files_parse() {
        assert!(!BUILTIN_TOOL_DESCRIPTION_FILES.is_empty());
        let metadata = load_builtin_metadata();
        assert!(metadata.contains_key("read_file"));
        assert!(metadata["read_file"].description.contains("line-numbered"));
        assert!(metadata["read_file"].parameters.get("properties").is_some());
        assert_eq!(
            metadata["execute_command"].raw_body_parameter.as_deref(),
            Some("command"),
            "bare XML recovery needs an explicit raw-body parameter"
        );
        assert!(metadata["read_file"].raw_body_parameter.is_none());
        assert!(
            metadata["plan"]
                .first_use_guidance
                .as_deref()
                .is_some_and(|guidance| guidance.contains("plan_update"))
        );
        // Every built-in file should parse successfully.
        assert_eq!(
            metadata.len(),
            BUILTIN_TOOL_DESCRIPTION_FILES.len(),
            "all builtin tool metadata files should parse"
        );
    }

    #[test]
    fn removed_synchronous_task_tool_is_not_discoverable() {
        let metadata = load_builtin_metadata();
        assert!(!metadata.contains_key("task"));
        assert!(
            crate::ai::tools::get_tool_definitions_by_names(&["task".to_string()]).is_empty(),
            "the removed synchronous `task` tool must not be callable"
        );
    }

    #[test]
    fn task_spawn_batch_schema_bounds() {
        let metadata = load_builtin_metadata();
        let tasks = &metadata["task_spawn"].parameters["properties"]["tasks"];

        assert_eq!(tasks["minItems"], serde_json::json!(1));
        assert_eq!(tasks["maxItems"], serde_json::json!(8));
        assert_eq!(
            metadata["task_spawn"].parameters["required"],
            serde_json::json!(["tasks"])
        );

        // The per-item sandbox selector is a closed enum limited to the two
        // permitted modes, and its description is expanded from the backends
        // that support the field without advertising the forbidden one.
        let sandbox = &tasks["items"]["properties"]["backend_sandbox"];
        assert_eq!(sandbox["type"], "string");
        assert_eq!(
            sandbox["enum"],
            serde_json::json!(["read-only", "workspace-write"])
        );
        let sandbox_description = crate::ai::tools::task_tools::backends::backend_registry()
            .descriptors()
            .filter_map(|descriptor| descriptor.text.sandbox_schema)
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(sandbox["description"], sandbox_description);
        assert!(!sandbox_description.contains("{subagent."));
        assert!(!sandbox_description.contains("danger-full-access"));
    }

    #[test]
    fn task_spawn_backend_schema_matches_registry() {
        use crate::ai::tools::task_tools::backends::backend_registry;

        let metadata = load_builtin_metadata();
        let properties =
            &metadata["task_spawn"].parameters["properties"]["tasks"]["items"]["properties"];
        let descriptors: Vec<_> = backend_registry().descriptors().collect();
        let canonical_names: Vec<_> = descriptors.iter().map(|entry| entry.id.as_str()).collect();
        assert_eq!(canonical_names, ["kernel", "traecli", "codex"]);
        assert_eq!(
            properties["backend"]["enum"],
            serde_json::json!(canonical_names)
        );

        let selection = properties["backend"]["description"].as_str().unwrap();
        assert!(selection.contains("/subagent or /use"));
        for name in canonical_names {
            assert!(selection.contains(&format!("'{name}'")));
        }
        let model = properties["model"]["description"].as_str().unwrap();
        let worker_model = properties["backend_model"]["description"].as_str().unwrap();
        assert!(
            !worker_model.contains("ignored otherwise"),
            "{worker_model}"
        );
        for descriptor in descriptors {
            let name = format!("'{}'", descriptor.id.as_str());
            assert_eq!(model.contains(&name), descriptor.supports_worker_model);
            if let Some(hint) = descriptor.text.worker_model_schema {
                assert!(hint.starts_with(&format!("For {name},")), "{worker_model}");
            }
            for (field, text) in [
                ("backend_model", descriptor.text.worker_model_schema),
                ("backend_continue_from", descriptor.text.continuation_schema),
                ("backend_sandbox", descriptor.text.sandbox_schema),
            ] {
                let description = properties[field]["description"].as_str().unwrap();
                assert!(!description.contains("{subagent."));
                if let Some(text) = text {
                    assert!(text.contains(descriptor.id.as_str()));
                    assert!(description.contains(text));
                } else {
                    assert!(!description.contains(&name));
                }
            }
        }
    }

    #[test]
    fn resolve_description_falls_back_when_absent() {
        let resolved = tool_description("__definitely_missing_tool__", "fallback text");
        assert_eq!(resolved, "fallback text");
    }

    #[test]
    fn resolve_parameters_defaults_to_object_when_absent() {
        let params = tool_parameters("__definitely_missing_tool__");
        assert_eq!(params, serde_json::json!({ "type": "object" }));
    }

    #[test]
    fn user_override_inherits_optional_fields_when_omitted() {
        // A user override file that only tweaks `description` must keep the
        // replaced entry's `parameters` / `groups` / `hidden`; otherwise the
        // tool would silently detach from every turn group (empty membership)
        // or lose its input schema (empty object).
        let base_json = r#"{
            "name": "read_file",
            "description": "base description",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            "groups": ["builtin", "core"],
            "hidden": true,
            "first_use_guidance": "base guidance"
        }"#;
        let base =
            finalize_metadata(serde_json::from_str(base_json).unwrap(), None, "test:base").unwrap();

        // Override omits `parameters`, `groups` and `hidden` -> inherit all
        // three from the base.
        let override_json = r#"{
            "name": "read_file",
            "description": "overridden description"
        }"#;
        let merged = finalize_metadata(
            serde_json::from_str(override_json).unwrap(),
            Some(&base),
            "test:override",
        )
        .unwrap();
        assert_eq!(merged.description, "overridden description");
        assert_eq!(merged.parameters, base.parameters);
        assert_eq!(merged.first_use_guidance.as_deref(), Some("base guidance"));
        assert!(merged.parameters["properties"].get("path").is_some());
        assert_eq!(merged.groups, &[ToolGroup::Builtin, ToolGroup::Core][..]);
        assert!(merged.hidden);

        // An explicit `parameters` schema wins over the base; explicit
        // `groups: []` still means "no membership", and explicit
        // `hidden: false` un-hides, regardless of the base.
        let detach_json = r#"{
            "name": "read_file",
            "description": "explicitly detached",
            "parameters": {"type": "object", "properties": {}},
            "groups": [],
            "hidden": false,
            "first_use_guidance": ""
        }"#;
        let detached = finalize_metadata(
            serde_json::from_str(detach_json).unwrap(),
            Some(&base),
            "test:detach",
        )
        .unwrap();
        assert!(detached.parameters["properties"].get("path").is_none());
        assert!(detached.groups.is_empty());
        assert!(!detached.hidden);
        assert!(detached.first_use_guidance.is_none());
    }

    #[test]
    fn user_override_dir_inherits_groups_via_base_lookup() {
        // End-to-end for `load_user_dir`: a real override file that omits
        // `parameters` / `groups` must inherit from the entry it replaces
        // (looked up by its inner name), not silently detach from every turn
        // group or wipe the tool's input schema.
        let dir = std::env::temp_dir().join(format!(
            "tool_metadata_override_test_{}_{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("unnamed")
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("read_file.json"),
            r#"{
                "name": "read_file",
                "description": "overridden description only"
            }"#,
        )
        .unwrap();

        let mut metadata = load_builtin_metadata();
        let builtin_parameters = metadata
            .get("read_file")
            .expect("built-in read_file present")
            .parameters
            .clone();
        load_user_dir(&dir, &mut metadata);

        let entry = metadata.get("read_file").expect("read_file present");
        assert_eq!(entry.description, "overridden description only");
        // Inherited from the built-in entry, so the tool stays resident and
        // keeps its real input schema instead of the empty-object default.
        assert!(entry.groups.contains(&ToolGroup::Core));
        assert_eq!(entry.parameters, builtin_parameters);
        assert_ne!(entry.parameters, empty_parameters());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn every_registered_tool_has_builtin_metadata() {
        // Pins the bidirectional full-coverage contract between the registry
        // and the built-in JSON files:
        // 1. Every registered tool must have a JSON file with a non-empty
        //    description, a valid object schema, and a present `groups` field
        //    (possibly `[]`) whose entries all name a `ToolGroup` variant.
        // 2. Every built-in JSON must correspond to a registered tool (no
        //    orphan files, so stale metadata cannot keep getting embedded
        //    after a tool is removed).
        // 3. The inner `name` field must equal the filename stem, otherwise
        //    build.rs registers by stem while runtime lookup uses the inner
        //    name and lookups silently miss.
        //
        // Uses load_builtin_metadata() (no user-directory overrides) and builds
        // the built-in manifest keyed separately by stem and inner name to
        // expose mismatches.
        let metadata = load_builtin_metadata();
        // Registered tools with no JSON file (or an inner-name mismatch).
        let mut missing = Vec::new();
        let mut empty_desc = Vec::new();
        let mut bad_schema = Vec::new();
        for reg in inventory::iter::<ToolRegistration> {
            let name = &*reg.spec.name;
            match metadata.get(name) {
                None => missing.push(name.to_string()),
                Some(entry) => {
                    if entry.description.trim().is_empty() {
                        empty_desc.push(name.to_string());
                    }
                    // A valid schema has type=="object" and an object-valued
                    // properties field, which may itself be empty.
                    let props = entry.parameters.get("properties");
                    let is_object_schema =
                        entry.parameters.get("type").and_then(|v| v.as_str()) == Some("object");
                    if !(is_object_schema && props.map(|v| v.is_object()).unwrap_or(false)) {
                        bad_schema.push(name.to_string());
                    }
                }
            }
        }

        // Reverse direction: reject built-in JSON files with no registered
        // tool. Metadata is keyed by the inner name, which must be registered.
        let registered: std::collections::BTreeSet<&str> = inventory::iter::<ToolRegistration>
            .into_iter()
            .map(|r| r.spec.name)
            .collect();
        let mut orphan = Vec::new();
        let mut missing_groups = Vec::new();
        let mut unknown_groups = Vec::new();
        for (stem, content) in BUILTIN_TOOL_DESCRIPTION_FILES {
            let parsed: ToolMetadataFile =
                serde_json::from_str(content).expect("builtin metadata must parse");
            if parsed.name != *stem {
                orphan.push(format!("{}.json has inner name {:?}", stem, parsed.name));
            }
            if !registered.contains(parsed.name.as_str()) {
                orphan.push(format!(
                    "{}.json (name {:?}) has no registered tool",
                    stem, parsed.name
                ));
            }
            if parsed.groups.is_none() {
                missing_groups.push(format!("{}.json has no `groups` field", stem));
            }
            for group in parsed.groups.unwrap_or_default() {
                if ToolGroup::from_name(&group).is_none() {
                    unknown_groups.push(format!("{}.json has unknown group {group:?}", stem));
                }
            }
        }

        assert!(
            missing.is_empty(),
            "registered tools missing builtin metadata file (or inner `name` mismatch): {missing:?}"
        );
        assert!(
            empty_desc.is_empty(),
            "registered tools with empty metadata description: {empty_desc:?}"
        );
        assert!(
            bad_schema.is_empty(),
            "registered tools whose `parameters` is not an object schema with `properties`: {bad_schema:?}"
        );
        assert!(
            orphan.is_empty(),
            "builtin metadata files with no matching registered tool, or filename/inner-name mismatch: {orphan:?}"
        );
        assert!(
            missing_groups.is_empty(),
            "builtin metadata files missing the `groups` field: {missing_groups:?}"
        );
        assert!(
            unknown_groups.is_empty(),
            "builtin metadata files naming unknown groups (extend ToolGroup in \
             registry/tool_groups.rs): {unknown_groups:?}"
        );
    }
}
