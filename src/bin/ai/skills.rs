// =============================================================================
// AIOS Skills - Agent Capabilities System
// =============================================================================
// Skills are the equivalent of commands in a CLI - they provide capabilities
// that AI agents can invoke to perform specific tasks.
//
// Similar to agents:
//   - Loaded from .skill files or package directories/zips (with YAML front-matter)
//   - Have name, description, prompt, system_prompt
//   - Support tools, tool_groups, mcp_servers
//
// Key differences from agents:
//   - Model-facing tools and explicit user commands can activate skills
//   - Lower priority in skill matching wins ties
//   - Don't have model/temperature (use agent's settings)
//   - No routing tags or disabled/hidden flags
//
// User skills are searched from the configured skills directory.
// =============================================================================

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    sync::LazyLock,
};

use rust_tools::cw::SkipMap;

use crate::ai::config_schema::AiConfig;
use crate::commonw::{configw, utils::expanduser};

/// Lowercase hex encoding. `sha2` 0.11's digest output (`hybrid-array::Array`) no
/// longer implements `LowerHex`, so format the digest bytes manually.
fn sha256_hex(payload: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(payload);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push(char::from_digit((byte >> 4) as u32, 16).unwrap());
        out.push(char::from_digit((byte & 0x0f) as u32, 16).unwrap());
    }
    out
}

const BUILTIN_SKILLS: &[(&str, &str)] = &[
    (
        "audit_own_changes.skill",
        include_str!("builtin_skills/audit_own_changes.skill"),
    ),
    ("code.skill", include_str!("builtin_skills/code.skill")),
    (
        "agent-team.skill",
        include_str!("builtin_skills/agent-team.skill"),
    ),
    (
        "generate_svg.skill",
        include_str!("builtin_skills/generate_svg.skill"),
    ),
];

/// Builtin manifests parsed once per process with `source_path` set. The inputs
/// are `include_str!` constants, so the parse is a pure function of compile-time
/// data and memoizing it is exactly equivalent to re-parsing on every load:
/// `parse_skill_front_matter` has no side effect for these inputs because none
/// declares `tools:`, so its unknown-tool warning never fires. Callers receive
/// clones and may mutate them freely.
fn builtin_skill_manifests() -> &'static [SkillManifest] {
    static PARSED: LazyLock<Vec<SkillManifest>> = LazyLock::new(|| {
        BUILTIN_SKILLS
            .iter()
            .filter_map(|(filename, content)| {
                let mut skill = parse_skill_front_matter(content).ok()?;
                skill.source_path = Some(format!("builtin:{filename}"));
                Some(skill)
            })
            .collect()
    });
    PARSED.as_slice()
}

/// Body of a builtin skill (front matter stripped), resolved through the same parser the
/// builtin load path uses. Runtime notes that must stay in sync with a shipped skill quote
/// this text instead of restating it, so editing the `.skill` file updates both readers.
pub(super) fn builtin_skill_body(name: &str) -> Option<String> {
    builtin_skill_manifests()
        .iter()
        .find(|manifest| manifest.name == name)
        .map(|manifest| manifest.prompt.clone())
        .filter(|body| !body.trim().is_empty())
}

fn default_skill_version() -> String {
    "1.0.0".to_string()
}

const fn default_model_invocable() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SkillDiscoveryLevel {
    Builtin = 0,
    External = 1,
    User = 2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct SkillManifest {
    pub(super) name: String,
    #[serde(default = "default_skill_version")]
    pub(super) version: String,
    /// Skill description used as the primary model-routing signal.
    #[serde(default)]
    pub(super) description: String,
    #[serde(default)]
    pub(super) author: Option<String>,
    #[serde(default)]
    pub(super) tools: Vec<String>,
    #[serde(default)]
    pub(super) tool_groups: Vec<String>,
    #[serde(default)]
    pub(super) delegation: Option<String>,
    /// Whether model-facing skill tools may discover and activate this skill.
    /// Explicit user command paths resolve manifests independently of this flag.
    #[serde(default = "default_model_invocable")]
    pub(super) model_invocable: bool,
    #[serde(default)]
    pub(super) mcp_servers: Vec<String>,
    #[serde(default)]
    pub(super) disable_builtin_tools: bool,
    #[serde(default)]
    pub(super) disable_mcp_tools: bool,
    #[serde(default)]
    pub(super) prompt: String,
    #[serde(default)]
    pub(super) system_prompt: Option<String>,
    /// Priority used only when multiple skills have similar match scores.
    #[serde(default)]
    pub(super) priority: i32,
    #[serde(default)]
    pub(super) excludes: Vec<String>,
    /// Parent skill name when this is a subskill.
    #[serde(default)]
    pub(super) parent: Option<String>,
    #[serde(skip)]
    pub(super) source_path: Option<String>,
    #[serde(skip)]
    pub(super) resource_path: Option<String>,
}

impl SkillManifest {
    /// 构建系统提示词
    pub(super) fn build_system_prompt(&self) -> String {
        let mut prompt = self.system_prompt.clone().unwrap_or_default();

        if !self.prompt.is_empty() {
            if !prompt.is_empty() {
                prompt.push_str("\n\n");
            }
            prompt.push_str(self.prompt.as_str());
        }

        prompt
    }

    pub(super) fn routing_source_hash(&self) -> String {
        let payload = serde_json::json!({
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "tools": self.tools,
            "tool_groups": self.tool_groups,
            "delegation": self.delegation,
            "model_invocable": self.model_invocable,
            "mcp_servers": self.mcp_servers,
            "disable_builtin_tools": self.disable_builtin_tools,
            "disable_mcp_tools": self.disable_mcp_tools,
            "prompt": self.prompt,
            "system_prompt": self.system_prompt,
            "priority": self.priority,
            "source_path": self.source_path,
            "resource_path": self.resource_path,
            "parent": self.parent,
        });
        sha256_hex(payload.to_string().as_bytes())
    }
    /// 是否为子 skill
    pub(super) fn is_subskill(&self) -> bool {
        self.parent.is_some()
    }
}

pub(super) fn delegation_required(active_names: &[String], manifests: &[SkillManifest]) -> bool {
    manifests.iter().any(|manifest| {
        active_names.iter().any(|name| name == &manifest.name)
            && manifest.delegation.as_deref() == Some("required")
    })
}

/// Render active parent skills as plain instructions for an external headless
/// runner (e.g. TraeCLI). Only the model-visible text travels: name,
/// description, and the combined system/prompt body. Parent-only routing
/// fields (tools, tool groups, MCP servers) are meaningless outside this
/// runtime and stay behind; the header tells the runner to use its own tools.
/// Only skills in `active_names` are rendered: external backends must receive
/// the instructions the parent actually runs with, not the whole catalog.
/// Returns `None` when no active skill other than `agent-team` has body text
/// or a description.
pub(super) fn render_external_skill_context(
    skills: &[SkillManifest],
    active_names: &[String],
) -> Option<String> {
    let mut out = String::new();
    for skill in skills {
        if !active_names.iter().any(|name| name == &skill.name) {
            continue;
        }
        // Team orchestration belongs to the parent. A leaf worker cannot spawn
        // further subagents, so forwarding this skill would tell it to do
        // something its tool set does not support.
        if skill.name == "agent-team" {
            continue;
        }
        let body = skill.build_system_prompt();
        if body.trim().is_empty() && skill.description.trim().is_empty() {
            continue;
        }
        out.push_str(&format!("## Skill: {}\n", skill.name));
        if !skill.description.trim().is_empty() {
            out.push_str(skill.description.trim());
            out.push('\n');
        }
        if !body.trim().is_empty() {
            out.push_str(body.trim());
            out.push('\n');
        }
        out.push('\n');
    }
    if out.trim().is_empty() {
        return None;
    }
    Some(format!(
        "<parent_skills>\nThe parent agent runs with these skills active. Follow their instructions using your own tools; parent-only tool names mentioned below do not exist in your environment.\n\n{out}</parent_skills>"
    ))
}

pub(super) fn load_all_skills() -> Vec<SkillManifest> {
    let dir = skills_dir();
    let _ = ensure_seeded_skills_dir(&dir);
    let mut by_name: Box<SkipMap<String, (SkillDiscoveryLevel, SkillManifest)>> =
        SkipMap::new(16, |a: &String, b: &String| a.cmp(b) as i32);

    for skill in builtin_skill_manifests() {
        by_name.insert(
            skill.name.clone(),
            (SkillDiscoveryLevel::Builtin, skill.clone()),
        );
    }

    for skill in load_external_skills() {
        if should_insert_skill(&by_name, &skill.name, SkillDiscoveryLevel::External) {
            by_name.insert(skill.name.clone(), (SkillDiscoveryLevel::External, skill));
        }
    }

    for skill in load_skills_from_dir(&dir) {
        if should_insert_skill(&by_name, &skill.name, SkillDiscoveryLevel::User) {
            by_name.insert(skill.name.clone(), (SkillDiscoveryLevel::User, skill));
        }
    }

    let mut out = (&*by_name)
        .into_iter()
        .map(|(_, (_, v))| v.clone())
        .collect::<Vec<_>>();
    out.sort_by(|a, b| b.priority.cmp(&a.priority).then(a.name.cmp(&b.name)));
    out
}

fn should_insert_skill(
    by_name: &SkipMap<String, (SkillDiscoveryLevel, SkillManifest)>,
    name: &str,
    incoming_level: SkillDiscoveryLevel,
) -> bool {
    match by_name.get_ref(&name.to_string()) {
        Some((SkillDiscoveryLevel::Builtin, _)) => false,
        Some((level, _)) => incoming_level > *level,
        None => true,
    }
}

pub(super) fn skills_dir() -> PathBuf {
    let cfg = configw::get_all_config();
    let raw = cfg.get_opt(AiConfig::SKILLS_DIR).unwrap_or_default();
    let path = if raw.trim().is_empty() {
        "~/.config/rust_tools/skills".to_string()
    } else {
        raw
    };
    PathBuf::from(expanduser(&path).as_ref())
}

/// 返回需要监听的根目录。用户技能目录始终监听；外部技能只监听实际的技能容器，
/// 避免递归监听整个 Trae 数据目录产生大量无关事件。
pub(super) fn skill_watch_roots() -> Vec<PathBuf> {
    let mut roots = BTreeSet::new();
    roots.insert(skills_dir());
    roots.extend(discover_external_skill_roots());
    roots.into_iter().collect()
}

fn looks_like_front_matter_skill(content: &str) -> bool {
    content.lines().next().is_some_and(|l| l.trim() == "---")
}

fn file_looks_like_front_matter_skill(path: &Path) -> bool {
    let Ok(content) = std::fs::read_to_string(path) else {
        return false;
    };
    looks_like_front_matter_skill(&content)
}

fn parse_list_value(s: &str) -> Vec<String> {
    let s = s.trim();
    if s.is_empty() {
        return Vec::new();
    }
    let s = s.trim_start_matches('[').trim_end_matches(']');
    s.split(',')
        .map(|x| x.trim().trim_matches('"').trim_matches('\''))
        .filter(|x| !x.is_empty())
        .map(|x| x.to_string())
        .collect()
}

fn parse_bool_value(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Some(true),
        "false" | "no" | "off" | "0" => Some(false),
        _ => None,
    }
}

pub(crate) fn parse_skill_front_matter(content: &str) -> Result<SkillManifest, String> {
    let mut lines = content.lines();
    let Some(first) = lines.next() else {
        return Err("empty skill file".to_string());
    };
    if first.trim() != "---" {
        return Err("missing front matter start".to_string());
    }

    let mut name: Option<String> = None;
    let mut version: Option<String> = None;
    let mut description: Option<String> = None;
    let mut author: Option<String> = None;
    let mut tools: Vec<String> = Vec::new();
    let mut tool_groups: Vec<String> = Vec::new();
    let mut delegation: Option<String> = None;
    let mut model_invocable = true;
    let mut mcp_servers: Vec<String> = Vec::new();
    let mut excludes: Vec<String> = Vec::new();
    let mut disable_builtin_tools = false;
    let mut disable_mcp_tools = false;
    let mut system_prompt: Option<String> = None;
    let mut priority: i32 = 0;
    let mut parent: Option<String> = None;

    let mut body = String::new();
    let mut in_front_matter = true;
    let mut pending_list_key: Option<String> = None;

    for line in lines {
        if in_front_matter {
            if line.trim() == "---" {
                in_front_matter = false;
                pending_list_key = None;
                continue;
            }

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Some(key) = pending_list_key.as_deref()
                && trimmed.starts_with('-')
            {
                let v = trimmed.trim_start_matches('-').trim();
                let v = v.trim_matches('"').trim_matches('\'').to_string();
                if v.is_empty() {
                    continue;
                }
                match key {
                    "tools" => tools.push(v),
                    "tool_groups" => tool_groups.push(v),
                    "mcp_servers" => mcp_servers.push(v),
                    "excludes" => excludes.push(v),
                    _ => {}
                }
                continue;
            }

            pending_list_key = None;

            let Some((k, v)) = trimmed.split_once(':') else {
                continue;
            };
            let key = k.trim();
            let value = v.trim();

            if value.is_empty() {
                pending_list_key = Some(key.to_string());
                continue;
            }

            let unquoted = value.trim_matches('"').trim_matches('\'');
            match key {
                "name" => name = Some(unquoted.to_string()),
                "version" => version = Some(unquoted.to_string()),
                "description" => description = Some(unquoted.to_string()),
                "author" => author = Some(unquoted.to_string()),
                "disable_builtin_tools" => {
                    disable_builtin_tools = parse_bool_value(unquoted).unwrap_or(false)
                }
                "disable_mcp_tools" => {
                    disable_mcp_tools = parse_bool_value(unquoted).unwrap_or(false)
                }
                "system_prompt" => system_prompt = Some(unquoted.to_string()),
                "priority" => {
                    priority = unquoted.parse::<i32>().unwrap_or(0);
                }
                "tools" => tools = parse_list_value(unquoted),
                "tool_groups" => tool_groups = parse_list_value(unquoted),
                "delegation" => {
                    delegation = Some(unquoted.to_string()).filter(|s| !s.trim().is_empty())
                }
                "model_invocable" => model_invocable = parse_bool_value(unquoted).unwrap_or(true),
                "mcp_servers" => mcp_servers = parse_list_value(unquoted),
                "excludes" => excludes = parse_list_value(unquoted),
                "parent" => parent = Some(unquoted.to_string()).filter(|s| !s.trim().is_empty()),
                _ => {}
            }
        } else {
            body.push_str(line);
            body.push('\n');
        }
    }

    if in_front_matter {
        return Err("missing front matter end".to_string());
    }

    let Some(name) = name else {
        return Err("missing name".to_string());
    };

    // Unknown `tools:` entries are silently dropped later when the per-turn tool
    // set is built (`get_tool_definitions_by_names` skips names missing from the
    // registry), which would hide a typo in a `.skill` manifest forever. Warn at
    // load time instead.
    if let Some(unknown) = super::tools::manifest_unknown_tool_names_warning(&tools) {
        eprintln!(
            "[skills] skill \"{}\": `tools` lists unknown tool(s): {} \
             (must be a registered builtin name or an mcp_* server tool)",
            name, unknown
        );
    }

    Ok(SkillManifest {
        name,
        version: version.unwrap_or_else(default_skill_version),
        description: description.unwrap_or_default(),
        author: author.filter(|s| !s.trim().is_empty()),
        tools,
        tool_groups,
        delegation,
        model_invocable,
        mcp_servers,
        disable_builtin_tools,
        disable_mcp_tools,
        prompt: body.trim().to_string(),
        system_prompt: system_prompt.filter(|s| !s.trim().is_empty()),
        priority,
        excludes,
        parent: parent.filter(|s| !s.trim().is_empty()),
        source_path: None,
        resource_path: None,
    })
}

fn parse_skill_front_matter_with_path(content: &str, path: &Path) -> Result<SkillManifest, String> {
    let mut skill = parse_skill_front_matter(content)?;
    skill.source_path = Some(path.display().to_string());
    Ok(skill)
}

fn parse_skill_package_manifest(
    manifest_path: &Path,
    resource_root: &Path,
    source_label: Option<String>,
) -> Result<SkillManifest, String> {
    let content = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed to read skill package manifest: {e}"))?;
    let mut skill = parse_skill_front_matter(&content)?;
    skill.source_path = Some(source_label.unwrap_or_else(|| manifest_path.display().to_string()));
    skill.resource_path = Some(resource_root.display().to_string());
    Ok(skill)
}

fn ensure_seeded_skills_dir(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed to create skills dir: {e}"))?;
    Ok(())
}

fn load_external_skills() -> Vec<SkillManifest> {
    discover_external_skill_dirs()
        .into_iter()
        .flat_map(|dir| load_skills_from_package_dir(&dir))
        .collect()
}

fn discover_external_skill_dirs() -> Vec<PathBuf> {
    discover_matching_dirs(external_skill_glob_patterns().iter().copied())
}

fn discover_external_skill_roots() -> Vec<PathBuf> {
    discover_matching_dirs(
        external_skill_watch_glob_patterns()
            .iter()
            .filter_map(|pattern| pattern.strip_suffix("/*")),
    )
}

fn discover_matching_dirs<'a>(patterns: impl IntoIterator<Item = &'a str>) -> Vec<PathBuf> {
    let mut dirs = BTreeSet::new();
    for pattern in patterns {
        let expanded = expanduser(pattern);
        if !expanded.chars().any(|ch| matches!(ch, '*' | '?' | '[')) {
            let path = PathBuf::from(expanded.as_ref());
            if path.is_dir() {
                dirs.insert(path);
            }
            continue;
        }
        let Ok(paths) = rust_tools::terminalw::glob_paths(&expanded, ".") else {
            continue;
        };
        for entry in &paths {
            let p = PathBuf::from(entry);
            if p.is_dir() {
                dirs.insert(p);
            }
        }
    }
    dirs.into_iter().collect()
}

fn external_skill_glob_patterns() -> &'static [&'static str] {
    &[
        "~/.trae-cn/builtin_skills/*",
        "~/.trae-cn/skills/*",
        "~/.trae-cn/builtin/**/skills/*",
        "~/.trae-cn/extensions/*/skills/*",
    ]
}

fn external_skill_watch_glob_patterns() -> &'static [&'static str] {
    &[
        // builtin_skills 仍参与加载，但不监听。Linux notify 会把本进程扫描目录产生的
        // Access/Open 事件回报给 watcher，递归监听该大目录会导致热加载自激循环。
        "~/.trae-cn/skills/*",
        "~/.trae-cn/builtin/**/skills/*",
        "~/.trae-cn/extensions/*/skills/*",
    ]
}

fn load_skills_from_dir(dir: &Path) -> Vec<SkillManifest> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return out;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if is_ignored_package_entry_name(name) {
            continue;
        }

        if path.is_dir() {
            out.extend(load_skills_from_package_dir(&path));
            continue;
        }

        if !path.is_file() {
            continue;
        }

        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
        {
            out.extend(load_skills_from_zip_package(&path, dir));
            continue;
        }

        if let Some(skill) = load_skill_from_file(&path) {
            out.push(skill);
        }
    }
    out
}

fn load_skill_from_file(path: &Path) -> Option<SkillManifest> {
    let content = fs::read_to_string(path).ok()?;
    if !looks_like_front_matter_skill(&content) {
        return None;
    }
    parse_skill_front_matter_with_path(&content, path).ok()
}

fn load_skills_from_package_dir(dir: &Path) -> Vec<SkillManifest> {
    collect_skill_packages(dir)
        .into_iter()
        .filter_map(|(resource_root, manifest_path)| {
            let mut skill =
                parse_skill_package_manifest(&manifest_path, &resource_root, None).ok()?;
            if skill.parent.is_none() {
                if let Some(inferred) = infer_parent_from_filesystem(&resource_root) {
                    skill.parent = Some(inferred);
                }
            }
            if skill.parent.as_deref() == Some(skill.name.as_str()) {
                skill.parent = None;
            }
            Some(skill)
        })
        .collect()
}

fn load_skills_from_zip_package(zip_path: &Path, skills_dir: &Path) -> Vec<SkillManifest> {
    let Ok(extract_root) = extracted_zip_package_root(zip_path, skills_dir) else {
        return Vec::new();
    };
    collect_skill_packages(&extract_root)
        .into_iter()
        .filter_map(|(resource_root, manifest_path)| {
            let relative_manifest = manifest_path
                .strip_prefix(&extract_root)
                .unwrap_or(manifest_path.as_path());
            let source_label = format!("{}!{}", zip_path.display(), relative_manifest.display());
            let mut skill =
                parse_skill_package_manifest(&manifest_path, &resource_root, Some(source_label))
                    .ok()?;
            if skill.parent.is_none() {
                if let Some(inferred) = infer_parent_from_filesystem(&resource_root) {
                    skill.parent = Some(inferred);
                }
            }
            if skill.parent.as_deref() == Some(skill.name.as_str()) {
                skill.parent = None;
            }
            Some(skill)
        })
        .collect()
}

fn is_ignored_package_entry_name(name: &str) -> bool {
    name.starts_with('.') || name == "__MACOSX"
}

/// Bound collection traversal so deeply nested directory or ZIP layouts cannot
/// trigger unbounded recursion.
const MAX_SKILL_PACKAGE_DEPTH: usize = 4;

/// Child-skill container directory names. Only the `subskills` allowlist is
/// used, avoiding collisions with the collection layout `skills/<pkg>`.
const SUBSKILL_CONTAINER_DIRS: &[&str] = &["subskills"];

/// Infer a child package's parent from the manifest in `parent/subskills/child`.
/// Missing or invalid parent manifests return `None`; directory names are not
/// used as a fallback because they may differ from the declared skill name.
fn infer_parent_from_filesystem(resource_root: &Path) -> Option<String> {
    let container = resource_root.parent()?;
    let container_name = container.file_name()?.to_str()?;
    if !SUBSKILL_CONTAINER_DIRS
        .iter()
        .any(|c| c.eq_ignore_ascii_case(container_name))
    {
        return None;
    }
    let parent_root = container.parent()?;
    // 仅当 parent_root 自身是合法 package 时才视为父，否则不推断（避免把集合根当父）。
    let manifest = find_skill_manifest_in_package_dir(parent_root)?;
    let content = fs::read_to_string(&manifest).ok()?;
    let parsed = parse_skill_front_matter(&content).ok()?;
    let name = parsed.name.trim().to_string();
    if name.is_empty() { None } else { Some(name) }
}

/// 收集 `parent_root` 下所有子 skill 包（仅扫描 `SUBSKILL_CONTAINER_DIRS` 的直接子目录）。
fn collect_subskills_for_parent(parent_root: &Path) -> Vec<(PathBuf, PathBuf)> {
    // 二次确认：仅当 parent_root 自身是 package 时才扫描子 skill，避免集合根被误判。
    if find_skill_manifest_in_package_dir(parent_root).is_none() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for container in SUBSKILL_CONTAINER_DIRS {
        let container_path = parent_root.join(container);
        if !container_path.is_dir() {
            continue;
        }
        let Ok(rd) = fs::read_dir(&container_path) else {
            continue;
        };
        let mut children = rd
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                if !path.is_dir() {
                    return None;
                }
                let name = path.file_name()?.to_str()?;
                if is_ignored_package_entry_name(name) {
                    return None;
                }
                Some(path)
            })
            .collect::<Vec<_>>();
        rust_tools::sortw::stable_sort_by(&mut children, |a, b| a.cmp(b));
        for child in children {
            if let Some(manifest) = find_skill_manifest_in_package_dir(&child) {
                // Collect by path; `load_all_skills` deduplicates manifests by name.
                out.push((child, manifest));
            }
        }
    }
    out
}

/// Collect `(resource_root, manifest_path)` pairs from a package or collection.
/// A package contributes itself and direct packages under `subskills`; other
/// resource directories are not searched. Collections are searched up to
/// `MAX_SKILL_PACKAGE_DEPTH`, stopping at each package before adding its direct
/// subskills. Directory and extracted ZIP collections use the same path.
fn collect_skill_packages(root: &Path) -> Vec<(PathBuf, PathBuf)> {
    if let Some(manifest) = find_skill_manifest_in_package_dir(root) {
        let mut out = vec![(root.to_path_buf(), manifest)];
        out.extend(collect_subskills_for_parent(root));
        rust_tools::sortw::stable_sort_by(&mut out, |a, b| a.0.cmp(&b.0));
        return out;
    }
    let mut out = Vec::new();
    collect_skill_packages_recursive(root, MAX_SKILL_PACKAGE_DEPTH, &mut out);
    let parents = out.clone();
    for (parent_root, _) in parents {
        out.extend(collect_subskills_for_parent(&parent_root));
    }
    rust_tools::sortw::stable_sort_by(&mut out, |a, b| a.0.cmp(&b.0));
    out
}

fn collect_skill_packages_recursive(
    dir: &Path,
    depth_budget: usize,
    out: &mut Vec<(PathBuf, PathBuf)>,
) {
    if depth_budget == 0 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut children = rd
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_dir() {
                return None;
            }
            let name = path.file_name()?.to_str()?;
            if is_ignored_package_entry_name(name) {
                return None;
            }
            Some(path)
        })
        .collect::<Vec<_>>();
    rust_tools::sortw::stable_sort_by(&mut children, |a, b| a.cmp(b));
    for child in children {
        if let Some(manifest) = find_skill_manifest_in_package_dir(&child) {
            // child 本身是一个包：收集并停止深入（包内是资源，不再当 skill 扫）。
            out.push((child, manifest));
        } else {
            collect_skill_packages_recursive(&child, depth_budget - 1, out);
        }
    }
}

fn find_skill_manifest_in_package_dir(dir: &Path) -> Option<PathBuf> {
    let mut files = fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            let name = path.file_name()?.to_str()?;
            if is_ignored_package_entry_name(name) {
                return None;
            }
            Some(path)
        })
        .collect::<Vec<_>>();
    rust_tools::sortw::stable_sort_by(&mut files, |a, b| a.cmp(b));

    if let Some(path) = files.iter().find(|path| {
        path.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("SKILL.md"))
    }) {
        return Some(path.clone());
    }

    let package_file = dir
        .file_name()
        .and_then(|s| s.to_str())
        .map(|name| format!("{name}.skill"));
    if let Some(package_file) = package_file
        && let Some(path) = files.iter().find(|path| {
            path.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case(&package_file))
        })
    {
        return Some(path.clone());
    }

    files.into_iter().find(|path| {
        path.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("skill"))
    })
}

fn extracted_zip_package_root(zip_path: &Path, skills_dir: &Path) -> Result<PathBuf, String> {
    let stem = zip_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("skill");
    let digest = file_sha256_hex(zip_path)?;
    let short_digest = digest.chars().take(16).collect::<String>();
    let cache_parent = skills_dir.join(".cache").join("skill-packages");
    let extract_root = cache_parent.join(format!("{stem}-{short_digest}"));
    if extract_root.is_dir() {
        return Ok(extract_root);
    }

    fs::create_dir_all(&cache_parent)
        .map_err(|e| format!("failed to create skill package cache dir: {e}"))?;
    let temp_root = cache_parent.join(format!(".tmp-{stem}-{short_digest}-{}", std::process::id()));
    if temp_root.exists() {
        let _ = fs::remove_dir_all(&temp_root);
    }
    fs::create_dir_all(&temp_root)
        .map_err(|e| format!("failed to create skill package temp dir: {e}"))?;

    let result = extract_zip_to_dir(zip_path, &temp_root).and_then(|()| {
        if extract_root.exists() {
            let _ = fs::remove_dir_all(&temp_root);
            return Ok(extract_root.clone());
        }
        fs::rename(&temp_root, &extract_root)
            .map_err(|e| format!("failed to publish extracted skill package: {e}"))?;
        Ok(extract_root.clone())
    });

    if result.is_err() {
        let _ = fs::remove_dir_all(&temp_root);
    }
    result
}

fn file_sha256_hex(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read skill zip: {e}"))?;
    Ok(sha256_hex(&bytes))
}

fn extract_zip_to_dir(zip_path: &Path, target_dir: &Path) -> Result<(), String> {
    let file = fs::File::open(zip_path).map_err(|e| format!("failed to open skill zip: {e}"))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("failed to read skill zip: {e}"))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("failed to read skill zip entry: {e}"))?;
        let Some(enclosed_path) = entry.enclosed_name() else {
            continue;
        };
        let out_path = target_dir.join(enclosed_path);
        if entry.is_dir() {
            fs::create_dir_all(&out_path)
                .map_err(|e| format!("failed to create skill package dir: {e}"))?;
            continue;
        }

        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create skill package parent dir: {e}"))?;
        }
        let mut out_file = fs::File::create(&out_path)
            .map_err(|e| format!("failed to create skill package file: {e}"))?;
        std::io::copy(&mut entry, &mut out_file)
            .map_err(|e| format!("failed to extract skill package file: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "skills_tests.rs"]
mod tests;
