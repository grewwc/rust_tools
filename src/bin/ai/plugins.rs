// =============================================================================
// AIOS Plugins - installable component bundles
// =============================================================================
// A plugin is a distribution unit, not a second runtime. It owns a manifest and
// conventional component directories; the existing skill, agent, command, and
// MCP registries consume those directories in place. Loaders only need a root,
// so enabling, disabling, updating, or removing a plugin is a filesystem
// operation rather than a copy into user-owned directories.

use std::cmp::Ordering;
use std::fs;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::ai::config_schema::AiConfig;
use crate::commonw::{configw, utils::expanduser};

const DEFAULT_PLUGINS_DIR: &str = "~/.config/rust_tools/plugins";
const DISABLED_MARKER: &str = ".disabled";
/// Install provenance stored beside a plugin's payload. `update` re-fetches
/// from this source, so it must survive the copy that installs the plugin.
const INSTALL_METADATA: &str = ".rust_tools-install.json";
const INSTALL_SKIP_DIRS: &[&str] = &[".git", "node_modules", "target", ".cache"];
/// Upper bound on `git clone` during install so an unreachable host cannot
/// hold the session indefinitely.
const GIT_CLONE_TIMEOUT: Duration = Duration::from_secs(120);

fn default_true() -> bool {
    true
}

pub(super) fn plugins_dir() -> PathBuf {
    let cfg = configw::get_all_config();
    let raw = cfg.get_opt(AiConfig::PLUGINS_DIR).unwrap_or_default();
    let raw = if raw.trim().is_empty() {
        DEFAULT_PLUGINS_DIR.to_string()
    } else {
        raw
    };
    PathBuf::from(expanduser(raw.trim()).as_ref())
}

pub(super) fn ensure_plugins_dir() -> io::Result<PathBuf> {
    let dir = plugins_dir();
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[derive(Debug, Clone, Deserialize, Default)]
struct PluginManifest {
    #[serde(default)]
    name: String,
    #[serde(default)]
    version: String,
    #[serde(default)]
    description: String,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    components: PluginComponents,
    // Claude plugin manifests declare component paths at the top level. Both
    // shapes resolve through the same fields so one manifest format is enough.
    #[serde(default)]
    skills: Option<PathSpec>,
    #[serde(default)]
    agents: Option<PathSpec>,
    #[serde(default)]
    commands: Option<PathSpec>,
    #[serde(default, alias = "mcp", alias = "mcpServers")]
    mcp_servers: Option<PathSpec>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct PluginComponents {
    #[serde(default)]
    skills: Option<PathSpec>,
    #[serde(default)]
    agents: Option<PathSpec>,
    #[serde(default)]
    commands: Option<PathSpec>,
    #[serde(default, alias = "mcp", alias = "mcpServers")]
    mcp_servers: Option<PathSpec>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum PathSpec {
    One(String),
    Many(Vec<String>),
}

impl PathSpec {
    fn paths(&self) -> Vec<&str> {
        match self {
            Self::One(path) => vec![path.as_str()],
            Self::Many(paths) => paths.iter().map(String::as_str).collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct InstalledPlugin {
    pub name: String,
    pub version: String,
    pub description: String,
    pub root: PathBuf,
    /// First existing path of each component. A manifest may list several
    /// paths for one component, and the `_roots` / `_files` fields hold every
    /// existing one; the singular fields always mirror their first element.
    pub skills_root: Option<PathBuf>,
    pub skills_roots: Vec<PathBuf>,
    pub agents_root: Option<PathBuf>,
    pub agents_roots: Vec<PathBuf>,
    pub commands_root: Option<PathBuf>,
    pub commands_roots: Vec<PathBuf>,
    pub mcp_file: Option<PathBuf>,
    pub mcp_files: Vec<PathBuf>,
    pub enabled: bool,
}

impl InstalledPlugin {
    pub(super) fn component_summary(&self) -> String {
        let mut parts = Vec::new();
        for (label, paths) in [
            ("skills", &self.skills_roots),
            ("agents", &self.agents_roots),
            ("commands", &self.commands_roots),
            ("mcp", &self.mcp_files),
        ] {
            parts.extend(
                paths
                    .iter()
                    .map(|path| format!("{label}={}", path.display())),
            );
        }
        if parts.is_empty() {
            "no components".to_string()
        } else {
            parts.join(", ")
        }
    }
}

pub(super) fn installed_plugins() -> Vec<InstalledPlugin> {
    installed_plugins_in(&plugins_dir())
}

fn installed_plugins_in(root: &Path) -> Vec<InstalledPlugin> {
    let Ok(entries) = fs::read_dir(&root) else {
        return Vec::new();
    };

    let mut plugins = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let fallback_name = entry.file_name().to_string_lossy().to_string();
        if fallback_name.starts_with('.') {
            continue;
        }
        match load_plugin_dir(&path, &fallback_name) {
            Ok(Some(plugin)) => plugins.push(plugin),
            Ok(None) => {}
            Err(error) => eprintln!("[plugins] skip {}: {error}", path.display()),
        }
    }
    plugins.sort_by(|a, b| a.name.cmp(&b.name));
    plugins
}

pub(super) fn enabled_plugins() -> Vec<InstalledPlugin> {
    installed_plugins()
        .into_iter()
        .filter(|plugin| plugin.enabled)
        .collect()
}

fn load_plugin_dir(root: &Path, fallback_name: &str) -> Result<Option<InstalledPlugin>, String> {
    let manifest = read_manifest(root)?;

    let name = manifest
        .as_ref()
        .map(|manifest| manifest.name.trim())
        .filter(|name| !name.is_empty())
        .unwrap_or(fallback_name)
        .to_string();
    let version = manifest
        .as_ref()
        .map(|manifest| manifest.version.trim())
        .filter(|version| !version.is_empty())
        .unwrap_or("0.0.0")
        .to_string();
    let description = manifest
        .as_ref()
        .map(|manifest| manifest.description.trim().to_string())
        .unwrap_or_default();

    let skills_roots = resolve_components(
        root,
        manifest.as_ref().and_then(|manifest| {
            manifest
                .components
                .skills
                .as_ref()
                .or(manifest.skills.as_ref())
        }),
        Some("skills"),
    );
    let skills_roots = if skills_roots.is_empty() && looks_like_skill_collection(root) {
        vec![root.to_path_buf()]
    } else {
        skills_roots
    };
    let agents_roots = resolve_components(
        root,
        manifest.as_ref().and_then(|manifest| {
            manifest
                .components
                .agents
                .as_ref()
                .or(manifest.agents.as_ref())
        }),
        Some("agents"),
    );
    let commands_roots = resolve_components(
        root,
        manifest.as_ref().and_then(|manifest| {
            manifest
                .components
                .commands
                .as_ref()
                .or(manifest.commands.as_ref())
        }),
        Some("commands"),
    );
    let mut mcp_files = resolve_components(
        root,
        manifest.as_ref().and_then(|manifest| {
            manifest
                .components
                .mcp_servers
                .as_ref()
                .or(manifest.mcp_servers.as_ref())
        }),
        None,
    );
    if mcp_files.is_empty() {
        mcp_files.extend(
            [".mcp.json", "mcp.json"]
                .into_iter()
                .map(|name| root.join(name))
                .find(|path| path.is_file()),
        );
    }

    if manifest.is_none()
        && skills_roots.is_empty()
        && agents_roots.is_empty()
        && commands_roots.is_empty()
        && mcp_files.is_empty()
    {
        return Ok(None);
    }

    let enabled = manifest.as_ref().is_none_or(|manifest| manifest.enabled)
        && !root.join(DISABLED_MARKER).exists();

    Ok(Some(InstalledPlugin {
        name,
        version,
        description,
        root: root.to_path_buf(),
        skills_root: skills_roots.first().cloned(),
        skills_roots,
        agents_root: agents_roots.first().cloned(),
        agents_roots,
        commands_root: commands_roots.first().cloned(),
        commands_roots,
        mcp_file: mcp_files.first().cloned(),
        mcp_files,
        enabled,
    }))
}

fn read_manifest(root: &Path) -> Result<Option<PluginManifest>, String> {
    for relative in [
        "rust_tools.plugin.json",
        "plugin.json",
        ".claude-plugin/plugin.json",
    ] {
        let path = root.join(relative);
        if !path.is_file() {
            continue;
        }
        let content = fs::read_to_string(&path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        let manifest = serde_json::from_str(&content)
            .map_err(|error| format!("invalid {}: {error}", path.display()))?;
        return Ok(Some(manifest));
    }
    Ok(None)
}

/// Every manifest-listed path of one component that exists under the plugin
/// root, in manifest order and without duplicates. A component may name
/// several directories and each is a real root, so none may be dropped.
fn resolve_components(root: &Path, spec: Option<&PathSpec>, default: Option<&str>) -> Vec<PathBuf> {
    let candidates: Vec<String> = match spec {
        Some(spec) => spec.paths().into_iter().map(str::to_string).collect(),
        None => default.into_iter().map(str::to_string).collect(),
    };
    let mut paths = Vec::new();
    for candidate in candidates {
        let Some(path) = safe_join(root, &candidate) else {
            eprintln!(
                "[plugins] ignore component path outside plugin root: {candidate} ({})",
                root.display()
            );
            continue;
        };
        if path.exists() && !paths.contains(&path) {
            paths.push(path);
        }
    }
    paths
}

fn safe_join(root: &Path, relative: &str) -> Option<PathBuf> {
    let path = Path::new(relative);
    if path.is_absolute() {
        return None;
    }
    let mut result = root.to_path_buf();
    for component in path.components() {
        match component {
            Component::Normal(part) => result.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(result)
}

/// A marketplace `source` may point directly at a collection of skill packages
/// (for example `./skills`), so the plugin root itself can be the resource root
/// even when it has no `skills/` child.
fn looks_like_skill_collection(root: &Path) -> bool {
    if root.join("SKILL.md").is_file() {
        return true;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_dir()
            && !entry.file_name().to_string_lossy().starts_with('.')
            && path.join("SKILL.md").is_file()
    })
}

pub(super) fn plugin_skill_roots() -> Vec<(String, PathBuf)> {
    let mut roots = Vec::new();
    for plugin in enabled_plugins() {
        let InstalledPlugin {
            name, skills_roots, ..
        } = plugin;
        roots.extend(skills_roots.into_iter().map(|root| (name.clone(), root)));
    }
    roots
}

pub(super) fn plugin_agent_roots() -> Vec<(String, PathBuf)> {
    let mut roots = Vec::new();
    for plugin in enabled_plugins() {
        let InstalledPlugin {
            name, agents_roots, ..
        } = plugin;
        roots.extend(agents_roots.into_iter().map(|root| (name.clone(), root)));
    }
    roots
}

pub(super) fn plugin_mcp_files() -> Vec<(String, PathBuf)> {
    let mut files = Vec::new();
    for plugin in enabled_plugins() {
        let InstalledPlugin {
            name, mcp_files, ..
        } = plugin;
        files.extend(mcp_files.into_iter().map(|path| (name.clone(), path)));
    }
    files
}

#[derive(Debug, Clone)]
pub(super) struct PluginCommand {
    pub plugin: String,
    pub name: String,
    pub description: String,
    pub body: String,
    pub root: PathBuf,
}

impl PluginCommand {
    pub(super) fn invocation(&self) -> String {
        format!("{}:{}", self.plugin, self.name)
    }

    pub(super) fn render(&self, arguments: &str) -> String {
        let root = self.root.to_string_lossy();
        self.body
            .replace("$ARGUMENTS", arguments)
            .replace("${CLAUDE_PLUGIN_ROOT}", &root)
            .replace("$CLAUDE_PLUGIN_ROOT", &root)
            .replace("${CLAUDE_SKILL_DIR}", &root)
            .replace("$CLAUDE_SKILL_DIR", &root)
    }
}

pub(super) fn plugin_commands() -> Vec<PluginCommand> {
    let mut commands = Vec::new();
    for plugin in installed_plugins()
        .into_iter()
        .filter(|plugin| plugin.enabled)
    {
        for root in &plugin.commands_roots {
            commands.extend(load_commands_from_dir(&plugin, root));
        }
    }
    commands.sort_by(|a, b| a.plugin.cmp(&b.plugin).then(a.name.cmp(&b.name)));
    commands
}

fn load_commands_from_dir(plugin: &InstalledPlugin, root: &Path) -> Vec<PluginCommand> {
    let mut commands = Vec::new();
    let Ok(entries) = fs::read_dir(root) else {
        return commands;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file()
            || path.extension().and_then(|ext| ext.to_str()) != Some("md")
            || entry.file_name().to_string_lossy().starts_with('.')
        {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(front_matter) = crate::ai::front_matter::parse(&content) else {
            eprintln!(
                "[plugins] skip command without valid front matter: {}",
                path.display()
            );
            continue;
        };
        let name = front_matter
            .scalar("name")
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_string)
            .or_else(|| {
                path.file_stem()
                    .and_then(|stem| stem.to_str())
                    .map(str::to_string)
            })
            .unwrap_or_default();
        if name.is_empty() {
            continue;
        }
        commands.push(PluginCommand {
            plugin: plugin.name.clone(),
            name,
            description: front_matter
                .scalar("description")
                .unwrap_or_default()
                .trim()
                .to_string(),
            body: front_matter.body.trim().to_string(),
            root: plugin.root.clone(),
        });
    }
    commands
}

pub(super) fn find_command(name: &str) -> Option<PluginCommand> {
    let commands = plugin_commands();
    if let Some((plugin, command)) = name.split_once(':') {
        return commands
            .into_iter()
            .find(|candidate| candidate.plugin == plugin && candidate.name == command);
    }
    let mut matches = commands
        .into_iter()
        .filter(|candidate| candidate.name == name);
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

/// Installs a plugin from a local directory, a git URL, or a marketplace
/// directory. The component directories are copied into the plugin store and
/// then loaded in place by the normal registries.
pub(super) fn install(source: &str, requested_plugin: Option<&str>) -> Result<String, String> {
    install_into(&plugins_dir(), source, requested_plugin)
}

/// Installs into an explicit plugin store root. `source` is recorded verbatim
/// in the install metadata so `update` can re-fetch from the same origin.
fn install_into(
    root: &Path,
    source: &str,
    requested_plugin: Option<&str>,
) -> Result<String, String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("missing plugin source".to_string());
    }

    let (source_path, cloned) = if is_git_source(source) {
        (clone_to_temp(source)?, true)
    } else {
        let expanded = expanduser(source).to_string();
        (PathBuf::from(expanded), false)
    };

    let result = install_from_path(root, &source_path, requested_plugin, source);

    if cloned {
        let _ = fs::remove_dir_all(&source_path);
    }
    result
}

fn install_from_path(
    root: &Path,
    source_path: &Path,
    requested_plugin: Option<&str>,
    source_label: &str,
) -> Result<String, String> {
    if !source_path.exists() {
        return Err(format!(
            "plugin source not found: {}",
            source_path.display()
        ));
    }
    let (name, payload) = resolve_install_source(source_path, requested_plugin)?;
    validate_plugin_name(&name)?;

    fs::create_dir_all(root).map_err(|error| format!("create plugin dir: {error}"))?;
    let destination = root.join(&name);
    if destination.exists() {
        return Err(format!(
            "plugin `{name}` is already installed at {}; remove it first",
            destination.display()
        ));
    }

    let staging = root.join(format!(".install-{name}-{}", std::process::id()));
    if staging.exists() {
        fs::remove_dir_all(&staging)
            .map_err(|error| format!("remove stale staging dir {}: {error}", staging.display()))?;
    }

    copy_dir_recursive(&payload, &staging).map_err(|error| {
        format!(
            "copy plugin payload from {} to {}: {error}",
            payload.display(),
            staging.display()
        )
    })?;

    let metadata = InstallMetadata {
        source: source_label.to_string(),
        plugin: name.clone(),
        version: source_plugin_version(source_path, &name, &payload),
    };
    if let Err(error) = write_install_metadata(&staging, &metadata) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }

    if let Err(error) = fs::rename(&staging, &destination) {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!(
            "publish plugin to {}: {error}",
            destination.display()
        ));
    }

    Ok(format!(
        "Installed plugin `{name}` at {}. Skills and agents reload automatically; restart the session to load plugin MCP servers.",
        destination.display()
    ))
}

fn resolve_install_source(
    source_path: &Path,
    requested_plugin: Option<&str>,
) -> Result<(String, PathBuf), String> {
    let marketplace_path = source_path.join(".claude-plugin/marketplace.json");
    if marketplace_path.is_file() {
        let content = fs::read_to_string(&marketplace_path)
            .map_err(|error| format!("read {}: {error}", marketplace_path.display()))?;
        let marketplace: Marketplace = serde_json::from_str(&content)
            .map_err(|error| format!("invalid {}: {error}", marketplace_path.display()))?;
        let plugin = match requested_plugin {
            Some(name) => marketplace
                .plugins
                .into_iter()
                .find(|plugin| plugin.name == name)
                .ok_or_else(|| format!("marketplace has no plugin named `{name}`"))?,
            None if marketplace.plugins.len() == 1 => marketplace
                .plugins
                .into_iter()
                .next()
                .expect("length checked"),
            None => {
                let names = marketplace
                    .plugins
                    .iter()
                    .map(|plugin| plugin.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(format!(
                    "marketplace contains multiple plugins ({names}); pass one as the second argument"
                ));
            }
        };
        let base = marketplace_path
            .parent()
            .and_then(Path::parent)
            .unwrap_or(source_path);
        let payload = match &plugin.source {
            MarketplaceSource::Path(path) => {
                let payload = safe_join(base, path)
                    .ok_or_else(|| format!("marketplace source escapes the repository: {path}"))?;
                if !payload.exists() {
                    return Err(format!(
                        "marketplace source does not exist: {}",
                        payload.display()
                    ));
                }
                // `safe_join` rejects `..` components only; a symlink inside the
                // repository can still lead outside it, so compare canonical paths.
                let canonical_base = base.canonicalize().map_err(|error| {
                    format!("resolve marketplace repository {}: {error}", base.display())
                })?;
                let canonical_payload = payload.canonicalize().map_err(|error| {
                    format!("resolve marketplace source {}: {error}", payload.display())
                })?;
                if !canonical_payload.starts_with(&canonical_base) {
                    return Err(format!("marketplace source escapes the repository: {path}"));
                }
                payload
            }
            MarketplaceSource::Object(_) => {
                return Err(
                    "object marketplace sources are not supported; install the plugin repository URL directly"
                        .to_string(),
                );
            }
        };
        return Ok((plugin.name, payload));
    }

    let manifest = read_manifest(source_path)?;
    let name = manifest
        .as_ref()
        .map(|manifest| manifest.name.trim())
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .or_else(|| {
            source_path
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string)
        })
        .ok_or_else(|| "cannot determine plugin name; add a plugin manifest".to_string())?;
    Ok((name, source_path.to_path_buf()))
}

fn validate_plugin_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || !name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.'))
    {
        return Err(format!("invalid plugin name `{name}`"));
    }
    Ok(())
}

fn is_git_source(source: &str) -> bool {
    source.starts_with("http://")
        || source.starts_with("https://")
        || source.starts_with("git://")
        || source.starts_with("git@")
        || source.ends_with(".git")
}

fn clone_to_temp(source: &str) -> Result<PathBuf, String> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    let destination =
        std::env::temp_dir().join(format!("rust_tools-plugin-{}-{nonce}", std::process::id()));
    clone_into(&destination, source, GIT_CLONE_TIMEOUT).map(|()| destination)
}

/// Clones `source` into `destination`. Any failure removes `destination` so a
/// partial checkout never outlives the attempt.
fn clone_into(destination: &Path, source: &str, timeout: Duration) -> Result<(), String> {
    let mut command = Command::new("git");
    command
        .args(["clone", "--depth", "1", "--"])
        .arg(source)
        .arg(destination)
        // The session has no TTY for git, so a credential prompt could only
        // hang; fail instead and let the error reach the user.
        .env("GIT_TERMINAL_PROMPT", "0");
    let result = run_bounded(&mut command, timeout);
    if result.is_err() {
        let _ = fs::remove_dir_all(destination);
    }
    result
}

/// Runs `command` with no inherited stdio, in its own process group, and under
/// a hard deadline. Stderr is drained on a helper thread so a chatty child
/// cannot block on a full pipe, and is appended to the error on failure.
fn run_bounded(command: &mut Command, timeout: Duration) -> Result<(), String> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        // Own group so the timeout kills helpers (ssh, credential helpers)
        // together with the command instead of leaving them behind.
        .process_group(0);
    let mut child =
        crate::fork_guard::spawn(command).map_err(|error| format!("run git clone: {error}"))?;
    let stderr = child
        .stderr
        .take()
        .map(|mut pipe| std::thread::spawn(move || read_all(&mut pipe)));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Ok(None) => break Err(format!("timed out after {} seconds", timeout.as_secs())),
            Err(error) => break Err(error.to_string()),
        }
    };
    // A failed command may leave helpers (ssh, credential helpers) behind
    // holding stderr open, so the group is killed on every non-success
    // outcome, not only on timeout; otherwise the drain join below could
    // outlive the deadline.
    if !matches!(&status, Ok(status) if status.success()) {
        // SAFETY: the child was started as its own process group leader, so
        // the negative pid addresses exactly that group.
        unsafe { libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL) };
        let _ = child.wait();
    }
    // The pipe reaches EOF once the child and its helpers are gone, so this
    // join cannot outlive the deadline.
    let stderr = stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr = String::from_utf8_lossy(&stderr);
    let stderr = stderr.trim();
    match status {
        Ok(status) if status.success() => Ok(()),
        Ok(_) => Err(clone_failure("git clone failed", stderr)),
        Err(message) => Err(clone_failure(&format!("git clone {message}"), stderr)),
    }
}

fn clone_failure(message: &str, stderr: &str) -> String {
    if stderr.is_empty() {
        message.to_string()
    } else {
        format!("{message}: {stderr}")
    }
}

fn read_all(reader: &mut impl io::Read) -> Vec<u8> {
    let mut buffer = Vec::new();
    let _ = reader.read_to_end(&mut buffer);
    buffer
}

fn copy_dir_recursive(source: &Path, destination: &Path) -> io::Result<()> {
    // Both sides of the containment check must be canonical: the payload may
    // be reached through a symlink (macOS `/tmp`, a marketplace link), and a
    // canonical target compared against a non-canonical root would misclassify
    // internal links as escapes.
    let source_root = source.canonicalize()?;
    let mut ancestors = Vec::new();
    copy_dir_inner(source, destination, &source_root, &mut ancestors)
}

/// Copies one directory. `ancestors` is the chain of canonical directories
/// currently being copied, from the payload root down to `source`; a symlink
/// is a cycle exactly when its target is on that chain. Comparing against the
/// chain rather than a global "already copied" set keeps the result independent
/// of directory iteration order when a link points at a sibling that was
/// copied earlier.
fn copy_dir_inner(
    source: &Path,
    destination: &Path,
    source_root: &Path,
    ancestors: &mut Vec<PathBuf>,
) -> io::Result<()> {
    ancestors.push(source.canonicalize()?);
    let result = copy_entries(source, destination, source_root, ancestors);
    ancestors.pop();
    result
}

fn copy_entries(
    source: &Path,
    destination: &Path,
    source_root: &Path,
    ancestors: &mut Vec<PathBuf>,
) -> io::Result<()> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_text = name.to_string_lossy();
        if INSTALL_SKIP_DIRS.contains(&name_text.as_ref()) {
            continue;
        }
        let file_type = entry.file_type()?;
        let target = destination.join(&name);
        if file_type.is_symlink() {
            copy_symlink(&entry.path(), &target, source_root, ancestors)?;
        } else if file_type.is_dir() {
            copy_dir_inner(&entry.path(), &target, source_root, ancestors)?;
        } else if file_type.is_file() {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// Materializes a symlink as a copy of what it points at, so the installed
/// plugin stays self-contained instead of linking back into a clone that is
/// deleted after install. Only targets inside the payload are followed: a
/// plugin linking at `~/.ssh` must not pull those files into the store.
fn copy_symlink(
    link: &Path,
    target: &Path,
    source_root: &Path,
    ancestors: &mut Vec<PathBuf>,
) -> io::Result<()> {
    let resolved = match link.canonicalize() {
        Ok(resolved) => resolved,
        Err(error) => {
            eprintln!(
                "[plugins] skip dangling symlink {}: {error}",
                link.display()
            );
            return Ok(());
        }
    };
    if !resolved.starts_with(source_root) {
        eprintln!(
            "[plugins] skip symlink pointing outside the plugin: {} -> {}",
            link.display(),
            resolved.display()
        );
        return Ok(());
    }
    if resolved.is_file() {
        return fs::copy(&resolved, target).map(|_| ());
    }
    if resolved.is_dir() {
        if ancestors.contains(&resolved) {
            eprintln!(
                "[plugins] skip symlink cycle: {} -> {}",
                link.display(),
                resolved.display()
            );
            return Ok(());
        }
        return copy_dir_inner(&resolved, target, source_root, ancestors);
    }
    eprintln!(
        "[plugins] skip symlink to an unsupported file type: {}",
        link.display()
    );
    Ok(())
}

pub(super) fn remove(name: &str) -> Result<String, String> {
    let directory = existing_plugin_dir(name)?;
    fs::remove_dir_all(&directory)
        .map_err(|error| format!("remove {}: {error}", directory.display()))?;
    Ok(format!("Removed plugin `{name}`."))
}

pub(super) fn set_enabled(name: &str, enabled: bool) -> Result<String, String> {
    let directory = existing_plugin_dir(name)?;
    let marker = directory.join(DISABLED_MARKER);
    if enabled {
        if marker.exists() {
            fs::remove_file(&marker).map_err(|error| format!("enable plugin `{name}`: {error}"))?;
        }
        Ok(format!("Enabled plugin `{name}`."))
    } else {
        fs::write(&marker, b"disabled\n")
            .map_err(|error| format!("disable plugin `{name}`: {error}"))?;
        Ok(format!("Disabled plugin `{name}`."))
    }
}

fn existing_plugin_dir(name: &str) -> Result<PathBuf, String> {
    validate_plugin_name(name)?;
    let directory = plugins_dir().join(name);
    if !directory.is_dir() {
        return Err(format!("plugin `{name}` is not installed"));
    }
    Ok(directory)
}

/// Install provenance persisted with the plugin payload. `version` is what the
/// source advertised at install time: payload manifests can be absent (a
/// marketplace may point at a bare skill collection), so the recorded value is
/// the only stable baseline for later update checks.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct InstallMetadata {
    #[serde(default)]
    source: String,
    #[serde(default)]
    plugin: String,
    #[serde(default)]
    version: String,
}

fn read_install_metadata(root: &Path) -> Option<InstallMetadata> {
    let content = fs::read_to_string(root.join(INSTALL_METADATA)).ok()?;
    serde_json::from_str(&content).ok()
}

fn write_install_metadata(root: &Path, metadata: &InstallMetadata) -> Result<(), String> {
    let path = root.join(INSTALL_METADATA);
    let content = serde_json::to_string_pretty(metadata)
        .map_err(|error| format!("serialize install metadata: {error}"))?;
    fs::write(&path, content).map_err(|error| format!("write {}: {error}", path.display()))
}

/// Version advertised by the install source for `name`. A marketplace entry is
/// authoritative when present; otherwise the payload manifest is read. Both
/// may be absent, in which case `0.0.0` keeps the comparison well-defined.
fn source_plugin_version(source_path: &Path, name: &str, payload: &Path) -> String {
    let marketplace_version = fs::read_to_string(source_path.join(".claude-plugin/marketplace.json"))
        .ok()
        .and_then(|content| serde_json::from_str::<Marketplace>(&content).ok())
        .and_then(|marketplace| {
            marketplace
                .plugins
                .into_iter()
                .find(|plugin| plugin.name == name)
                .map(|plugin| plugin.version)
        })
        .map(|version| version.trim().to_string())
        .filter(|version| !version.is_empty());
    marketplace_version.unwrap_or_else(|| {
        read_manifest(payload)
            .ok()
            .flatten()
            .map(|manifest| manifest.version.trim().to_string())
            .filter(|version| !version.is_empty())
            .unwrap_or_else(|| "0.0.0".to_string())
    })
}

/// Numeric-aware dotted comparison: `0.10.0` is newer than `0.9.0`, and a
/// missing segment sorts before a present one.
fn compare_versions(left: &str, right: &str) -> Ordering {
    let mut left = left.split('.');
    let mut right = right.split('.');
    loop {
        match (left.next(), right.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(left), Some(right)) => {
                let ordering = match (left.parse::<u64>(), right.parse::<u64>()) {
                    (Ok(left), Ok(right)) => left.cmp(&right),
                    _ => left.cmp(right),
                };
                if ordering != Ordering::Equal {
                    return ordering;
                }
            }
        }
    }
}

/// Updates one installed plugin from its recorded install source. Only a
/// strictly newer source version replaces the copy, and the enabled/disabled
/// state survives the swap.
pub(super) fn update(name: &str) -> Result<String, String> {
    update_into(&plugins_dir(), name)
}

fn update_into(root: &Path, name: &str) -> Result<String, String> {
    validate_plugin_name(name)?;
    let destination = root.join(name);
    if !destination.is_dir() {
        return Err(format!("plugin `{name}` is not installed"));
    }
    let metadata = read_install_metadata(&destination)
        .filter(|metadata| !metadata.source.trim().is_empty())
        .ok_or_else(|| {
            format!(
                "plugin `{name}` has no recorded install source; reinstall it with /plugin install <source>"
            )
        })?;
    let installed = load_plugin_dir(&destination, name)?
        .ok_or_else(|| format!("plugin `{name}` at {} is not loadable", destination.display()))?;

    let (source_path, cloned) = if is_git_source(&metadata.source) {
        (clone_to_temp(&metadata.source)?, true)
    } else {
        (
            PathBuf::from(expanduser(&metadata.source).to_string()),
            false,
        )
    };
    let result = update_from_path(root, name, &installed, &metadata, &source_path);
    if cloned {
        let _ = fs::remove_dir_all(&source_path);
    }
    result
}

fn update_from_path(
    root: &Path,
    name: &str,
    installed: &InstalledPlugin,
    metadata: &InstallMetadata,
    source_path: &Path,
) -> Result<String, String> {
    if !source_path.exists() {
        return Err(format!(
            "plugin source not found: {} (recorded from {})",
            source_path.display(),
            metadata.source
        ));
    }
    let requested = (!metadata.plugin.is_empty()).then_some(metadata.plugin.as_str());
    let (resolved_name, payload) = resolve_install_source(source_path, requested)?;
    if resolved_name != name {
        return Err(format!(
            "source `{}` now provides plugin `{resolved_name}`, not `{name}`",
            metadata.source
        ));
    }

    let source_version = source_plugin_version(source_path, &resolved_name, &payload);
    let installed_version = if metadata.version.trim().is_empty() {
        installed.version.clone()
    } else {
        metadata.version.clone()
    };
    match compare_versions(&source_version, &installed_version) {
        Ordering::Greater => {}
        Ordering::Equal => {
            return Ok(format!(
                "Plugin `{name}` is up to date ({installed_version})."
            ))
        }
        Ordering::Less => {
            return Ok(format!(
                "Plugin `{name}` is up to date ({installed_version}; source has {source_version})."
            ))
        }
    }

    let destination = root.join(name);
    let staging = root.join(format!(".update-{name}-{}", std::process::id()));
    if staging.exists() {
        fs::remove_dir_all(&staging)
            .map_err(|error| format!("remove stale staging dir {}: {error}", staging.display()))?;
    }
    copy_dir_recursive(&payload, &staging).map_err(|error| {
        format!(
            "copy plugin payload from {} to {}: {error}",
            payload.display(),
            staging.display()
        )
    })?;
    let metadata = InstallMetadata {
        source: metadata.source.clone(),
        plugin: resolved_name,
        version: source_version.clone(),
    };
    if let Err(error) = write_install_metadata(&staging, &metadata) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }

    let backup = root.join(format!(".backup-{name}-{}", std::process::id()));
    if backup.exists() {
        fs::remove_dir_all(&backup)
            .map_err(|error| format!("remove stale backup dir {}: {error}", backup.display()))?;
    }
    fs::rename(&destination, &backup).map_err(|error| {
        let _ = fs::remove_dir_all(&staging);
        format!("stage plugin {} for update: {error}", destination.display())
    })?;
    if let Err(error) = fs::rename(&staging, &destination) {
        let _ = fs::rename(&backup, &destination);
        let _ = fs::remove_dir_all(&staging);
        return Err(format!(
            "publish plugin to {}: {error}",
            destination.display()
        ));
    }
    if !installed.enabled {
        let _ = fs::write(destination.join(DISABLED_MARKER), b"disabled\n");
    }
    let _ = fs::remove_dir_all(&backup);
    Ok(format!(
        "Updated plugin `{name}` {installed_version} -> {source_version}."
    ))
}

/// Updates every installed plugin and returns one result per plugin, in name
/// order. Failures stay per-plugin so one broken source does not stop the rest.
pub(super) fn update_all() -> Vec<(String, Result<String, String>)> {
    update_all_into(&plugins_dir())
}

fn update_all_into(root: &Path) -> Vec<(String, Result<String, String>)> {
    installed_plugins_in(root)
        .into_iter()
        .map(|plugin| {
            let result = update_into(root, &plugin.name);
            (plugin.name, result)
        })
        .collect()
}

#[derive(Debug, Deserialize)]
struct Marketplace {
    #[serde(default)]
    plugins: Vec<MarketplaceEntry>,
}

#[derive(Debug, Deserialize)]
struct MarketplaceEntry {
    #[serde(default)]
    name: String,
    #[serde(default)]
    version: String,
    source: MarketplaceSource,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MarketplaceSource {
    Path(String),
    Object(serde_json::Value),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or_default();
        std::env::temp_dir().join(format!("rust_tools-plugin-test-{name}-{nonce}"))
    }

    #[test]
    fn loads_conventional_components_and_manifest_name() {
        let root = temp_dir("conventional");
        fs::create_dir_all(root.join("skills/demo")).unwrap();
        fs::create_dir_all(root.join("agents")).unwrap();
        fs::write(
            root.join("skills/demo/SKILL.md"),
            "---\nname: demo\n---\nbody\n",
        )
        .unwrap();
        fs::write(
            root.join("plugin.json"),
            r#"{"name":"demo-plugin","version":"1.2.3","description":"demo"}"#,
        )
        .unwrap();

        let plugin = load_plugin_dir(&root, "fallback").unwrap().unwrap();
        assert_eq!(plugin.name, "demo-plugin");
        assert_eq!(plugin.version, "1.2.3");
        assert_eq!(plugin.skills_root, Some(root.join("skills")));
        assert_eq!(plugin.agents_root, Some(root.join("agents")));
        assert!(plugin.enabled);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_component_paths_outside_plugin_root() {
        assert!(safe_join(Path::new("/tmp/plugin"), "../escape").is_none());
        assert!(safe_join(Path::new("/tmp/plugin"), "/absolute").is_none());
        assert_eq!(
            safe_join(Path::new("/tmp/plugin"), "skills"),
            Some(PathBuf::from("/tmp/plugin/skills"))
        );
    }

    #[test]
    fn disabled_marker_wins_over_manifest() {
        let root = temp_dir("disabled");
        fs::create_dir_all(root.join("skills/demo")).unwrap();
        fs::write(root.join("skills/demo/SKILL.md"), "---\nname: demo\n---\n").unwrap();
        fs::write(root.join(".disabled"), "disabled\n").unwrap();

        let plugin = load_plugin_dir(&root, "demo").unwrap().unwrap();
        assert!(!plugin.enabled);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn marketplace_skill_collection_root_is_loaded() {
        let root = temp_dir("collection");
        fs::create_dir_all(root.join("answer-me-with-html")).unwrap();
        fs::write(
            root.join("answer-me-with-html/SKILL.md"),
            "---\nname: answer-me-with-html\n---\n",
        )
        .unwrap();

        let plugin = load_plugin_dir(&root, "answer-me-with-html")
            .unwrap()
            .unwrap();
        assert_eq!(plugin.skills_root, Some(root.clone()));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn marketplace_source_resolves_relative_to_repository() {
        let root = temp_dir("marketplace");
        fs::create_dir_all(root.join(".claude-plugin")).unwrap();
        fs::create_dir_all(root.join("skills/demo")).unwrap();
        fs::write(root.join("skills/demo/SKILL.md"), "---\nname: demo\n---\n").unwrap();
        fs::write(
            root.join(".claude-plugin/marketplace.json"),
            r#"{"plugins":[{"name":"demo","source":"./skills"}]}"#,
        )
        .unwrap();

        let (name, payload) = resolve_install_source(&root, None).unwrap();
        assert_eq!(name, "demo");
        assert_eq!(payload, root.join("skills"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn command_render_substitutes_arguments_and_root() {
        let command = PluginCommand {
            plugin: "demo".to_string(),
            name: "run".to_string(),
            description: String::new(),
            body: "root=${CLAUDE_PLUGIN_ROOT} args=$ARGUMENTS".to_string(),
            root: PathBuf::from("/tmp/demo"),
        };
        assert_eq!(
            command.render("hello world"),
            "root=/tmp/demo args=hello world"
        );
    }

    #[test]
    fn manifest_with_multiple_paths_loads_every_existing_root() {
        let root = temp_dir("multi");
        for dir in ["a/one", "b/two", "agents", "cmd-1", "cmd-2"] {
            fs::create_dir_all(root.join(dir)).unwrap();
        }
        for (dir, name) in [("a/one", "one"), ("b/two", "two")] {
            fs::write(
                root.join(dir).join("SKILL.md"),
                format!("---\nname: {name}\n---\n"),
            )
            .unwrap();
        }
        fs::write(
            root.join("agents/reviewer.agent"),
            "---\nname: reviewer\ndescription: reviewer\n---\n",
        )
        .unwrap();
        fs::write(root.join("cmd-1/run.md"), "---\nname: run\n---\nbody\n").unwrap();
        fs::write(root.join("cmd-2/other.md"), "---\nname: other\n---\nbody\n").unwrap();
        fs::write(root.join("mcp-1.json"), "{}").unwrap();
        fs::write(root.join("mcp-2.json"), "{}").unwrap();
        // A missing path and a duplicate are dropped; an escaping path is
        // rejected by `safe_join` without affecting the remaining entries.
        fs::write(
            root.join("plugin.json"),
            r#"{"name":"multi","skills":["./a","./b","./missing","./a"],"commands":["cmd-1","../escape","cmd-2"],"mcpServers":["mcp-1.json","mcp-2.json"]}"#,
        )
        .unwrap();

        let plugin = load_plugin_dir(&root, "multi").unwrap().unwrap();
        assert_eq!(plugin.skills_roots, vec![root.join("a"), root.join("b")]);
        assert_eq!(plugin.skills_root, Some(root.join("a")));
        assert_eq!(plugin.agents_roots, vec![root.join("agents")]);
        assert_eq!(plugin.agents_root, Some(root.join("agents")));
        assert_eq!(
            plugin.commands_roots,
            vec![root.join("cmd-1"), root.join("cmd-2")]
        );
        assert_eq!(plugin.commands_root, Some(root.join("cmd-1")));
        assert_eq!(
            plugin.mcp_files,
            vec![root.join("mcp-1.json"), root.join("mcp-2.json")]
        );
        assert_eq!(plugin.mcp_file, Some(root.join("mcp-1.json")));
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn install_copy_preserves_internal_symlinks_and_skips_escaping_ones() {
        use std::os::unix::fs::symlink;
        let source = temp_dir("symlink-source");
        let outside = temp_dir("symlink-outside");
        let destination = temp_dir("symlink-destination");
        for dir in ["skills/demo", "shared", "loop"] {
            fs::create_dir_all(source.join(dir)).unwrap();
        }
        fs::create_dir_all(&outside).unwrap();
        fs::write(
            source.join("skills/demo/SKILL.md"),
            "---\nname: demo\n---\n",
        )
        .unwrap();
        fs::write(source.join("shared/guide.md"), "guide").unwrap();
        fs::write(outside.join("secret.txt"), "secret").unwrap();
        // Links to a file and to a sibling directory inside the payload are
        // materialized as copies.
        symlink("../../shared/guide.md", source.join("skills/demo/guide.md")).unwrap();
        symlink("../shared", source.join("skills/linked")).unwrap();
        // A link back to an ancestor is a cycle and must not recurse.
        symlink("..", source.join("loop/back")).unwrap();
        // Links that leave the payload or point at nothing are skipped.
        symlink(outside.join("secret.txt"), source.join("skills/secret.txt")).unwrap();
        symlink("missing.md", source.join("skills/dangling.md")).unwrap();

        copy_dir_recursive(&source, &destination).unwrap();

        assert_eq!(
            fs::read_to_string(destination.join("skills/demo/guide.md")).unwrap(),
            "guide"
        );
        assert_eq!(
            fs::read_to_string(destination.join("skills/linked/guide.md")).unwrap(),
            "guide"
        );
        assert!(!destination.join("skills/secret.txt").exists());
        assert!(!destination.join("skills/dangling.md").exists());
        assert!(!destination.join("loop/back").exists());
        for dir in [source, outside, destination] {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn run_bounded_times_out_and_kills_the_child() {
        let started = Instant::now();
        let mut command = Command::new("/bin/sleep");
        command.arg("30");
        let error = run_bounded(&mut command, Duration::from_millis(200)).unwrap_err();
        assert!(error.contains("timed out"), "unexpected error: {error}");
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn run_bounded_reports_stderr_on_failure() {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "echo boom >&2; exit 3"]);
        let error = run_bounded(&mut command, Duration::from_secs(10)).unwrap_err();
        assert!(error.contains("boom"), "unexpected error: {error}");
    }

    #[test]
    fn clone_into_removes_destination_on_failure() {
        let missing = temp_dir("clone-missing-source");
        let destination = temp_dir("clone-destination");
        fs::create_dir_all(&destination).unwrap();
        fs::write(destination.join("partial"), "partial").unwrap();

        let error = clone_into(
            &destination,
            &missing.display().to_string(),
            Duration::from_secs(30),
        )
        .unwrap_err();

        assert!(!error.is_empty());
        assert!(!destination.exists());
    }

    #[test]
    fn run_bounded_does_not_wait_for_helpers_left_behind_after_failure() {
        // The background `sleep` inherits stderr and outlives the failing
        // shell, so the drain thread only sees EOF once the whole group is gone.
        let started = Instant::now();
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "sleep 30 & echo boom >&2; exit 3"]);
        let error = run_bounded(&mut command, Duration::from_secs(10)).unwrap_err();
        assert!(error.contains("boom"), "unexpected error: {error}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "waited {:?} on a helper that outlived the failed command",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn marketplace_source_symlink_escaping_the_repository_is_rejected() {
        use std::os::unix::fs::symlink;
        let repo = temp_dir("marketplace-escape");
        let outside = temp_dir("marketplace-outside");
        fs::create_dir_all(repo.join(".claude-plugin")).unwrap();
        fs::create_dir_all(repo.join("real/skills/demo")).unwrap();
        fs::create_dir_all(outside.join("skills/demo")).unwrap();
        fs::write(
            repo.join("real/skills/demo/SKILL.md"),
            "---\nname: inside\n---\n",
        )
        .unwrap();
        fs::write(
            outside.join("skills/demo/SKILL.md"),
            "---\nname: outside\n---\n",
        )
        .unwrap();
        symlink(&outside, repo.join("escape")).unwrap();
        symlink("real", repo.join("alias")).unwrap();
        fs::write(
            repo.join(".claude-plugin/marketplace.json"),
            r#"{"plugins":[{"name":"evil","source":"./escape"},{"name":"ok","source":"./alias"}]}"#,
        )
        .unwrap();

        let error = resolve_install_source(&repo, Some("evil")).unwrap_err();
        assert!(
            error.contains("escapes the repository"),
            "unexpected error: {error}"
        );
        // A link that stays inside the repository is still a valid source.
        let (name, payload) = resolve_install_source(&repo, Some("ok")).unwrap();
        assert_eq!(name, "ok");
        assert_eq!(payload, repo.join("alias"));

        let _ = fs::remove_dir_all(repo);
        let _ = fs::remove_dir_all(outside);
    }

    fn write_plugin_source(dir: &Path, name: &str, version: &str, body: &str) {
        fs::create_dir_all(dir.join("skills/demo")).unwrap();
        fs::write(
            dir.join("skills/demo/SKILL.md"),
            format!("---\nname: demo\n---\n{body}\n"),
        )
        .unwrap();
        fs::write(
            dir.join("plugin.json"),
            format!(r#"{{"name":"{name}","version":"{version}"}}"#),
        )
        .unwrap();
    }

    #[test]
    fn install_records_source_and_update_reinstalls_a_newer_version() {
        let root = temp_dir("update-root");
        let source = temp_dir("update-source");
        write_plugin_source(&source, "demo", "1.0.0", "first");

        install_into(&root, &source.display().to_string(), None).unwrap();
        let installed = root.join("demo");
        let metadata = read_install_metadata(&installed).expect("install metadata");
        assert_eq!(metadata.plugin, "demo");
        assert_eq!(metadata.version, "1.0.0");

        let unchanged = update_into(&root, "demo").unwrap();
        assert!(unchanged.contains("up to date"), "{unchanged}");
        assert!(
            fs::read_to_string(installed.join("skills/demo/SKILL.md"))
                .unwrap()
                .contains("first")
        );

        write_plugin_source(&source, "demo", "1.1.0", "second");
        assert_eq!(
            update_into(&root, "demo").unwrap(),
            "Updated plugin `demo` 1.0.0 -> 1.1.0."
        );
        assert!(
            fs::read_to_string(installed.join("skills/demo/SKILL.md"))
                .unwrap()
                .contains("second")
        );
        assert_eq!(read_install_metadata(&installed).unwrap().version, "1.1.0");

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(source);
    }

    #[test]
    fn update_preserves_the_disabled_marker() {
        let root = temp_dir("update-disabled-root");
        let source = temp_dir("update-disabled-source");
        write_plugin_source(&source, "demo", "1.0.0", "first");
        install_into(&root, &source.display().to_string(), None).unwrap();
        fs::write(root.join("demo").join(DISABLED_MARKER), b"disabled\n").unwrap();

        write_plugin_source(&source, "demo", "2.0.0", "second");
        update_into(&root, "demo").unwrap();
        assert!(root.join("demo").join(DISABLED_MARKER).is_file());
        assert!(!load_plugin_dir(&root.join("demo"), "demo").unwrap().unwrap().enabled);

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(source);
    }

    #[test]
    fn update_without_recorded_source_asks_for_reinstall() {
        let root = temp_dir("update-no-source");
        fs::create_dir_all(root.join("legacy/skills/demo")).unwrap();
        fs::write(
            root.join("legacy/plugin.json"),
            r#"{"name":"legacy","version":"1.0.0"}"#,
        )
        .unwrap();

        let error = update_into(&root, "legacy").unwrap_err();
        assert!(error.contains("no recorded install source"), "{error}");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn update_all_updates_each_plugin_and_keeps_failures_per_plugin() {
        let root = temp_dir("update-all-root");
        let alpha = temp_dir("update-all-alpha");
        let beta = temp_dir("update-all-beta");
        write_plugin_source(&alpha, "alpha", "1.0.0", "alpha-v1");
        write_plugin_source(&beta, "beta", "1.0.0", "beta-v1");
        install_into(&root, &alpha.display().to_string(), None).unwrap();
        install_into(&root, &beta.display().to_string(), None).unwrap();
        fs::create_dir_all(root.join("legacy/skills/demo")).unwrap();
        fs::write(
            root.join("legacy/plugin.json"),
            r#"{"name":"legacy","version":"1.0.0"}"#,
        )
        .unwrap();

        write_plugin_source(&alpha, "alpha", "1.2.0", "alpha-v2");
        let results = update_all_into(&root);
        let names: Vec<&str> = results.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["alpha", "beta", "legacy"]);
        assert_eq!(
            results[0].1.as_ref().unwrap(),
            "Updated plugin `alpha` 1.0.0 -> 1.2.0."
        );
        assert!(results[1].1.as_ref().unwrap().contains("up to date"));
        assert!(
            results[2]
                .1
                .as_ref()
                .unwrap_err()
                .contains("no recorded install source")
        );

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(alpha);
        let _ = fs::remove_dir_all(beta);
    }

    #[test]
    fn update_re_resolves_the_recorded_marketplace_entry() {
        let root = temp_dir("update-marketplace-root");
        let source = temp_dir("update-marketplace-source");
        fs::create_dir_all(source.join(".claude-plugin")).unwrap();
        fs::create_dir_all(source.join("skills/demo")).unwrap();
        fs::write(
            source.join("skills/demo/SKILL.md"),
            "---\nname: demo\n---\nv1\n",
        )
        .unwrap();
        fs::write(
            source.join(".claude-plugin/marketplace.json"),
            r#"{"plugins":[{"name":"demo","source":"./skills","version":"1.0.0"}]}"#,
        )
        .unwrap();

        install_into(&root, &source.display().to_string(), None).unwrap();
        fs::write(
            source.join(".claude-plugin/marketplace.json"),
            r#"{"plugins":[{"name":"demo","source":"./skills","version":"1.5.0"}]}"#,
        )
        .unwrap();
        assert_eq!(
            update_into(&root, "demo").unwrap(),
            "Updated plugin `demo` 1.0.0 -> 1.5.0."
        );

        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(source);
    }

    #[test]
    fn version_comparison_is_numeric_per_segment() {
        assert_eq!(compare_versions("0.10.0", "0.9.0"), Ordering::Greater);
        assert_eq!(compare_versions("1.0.0", "1.0.0"), Ordering::Equal);
        assert_eq!(compare_versions("1.0", "1.0.1"), Ordering::Less);
        assert_eq!(compare_versions("2.0.0", "10.0.0"), Ordering::Less);
    }

    #[test]
    fn source_version_prefers_the_marketplace_entry() {
        let root = temp_dir("marketplace-version");
        fs::create_dir_all(root.join(".claude-plugin")).unwrap();
        fs::create_dir_all(root.join("skills/demo")).unwrap();
        fs::write(root.join("skills/demo/SKILL.md"), "---\nname: demo\n---\n").unwrap();
        fs::write(
            root.join(".claude-plugin/marketplace.json"),
            r#"{"plugins":[{"name":"demo","source":"./skills","version":"3.2.1"}]}"#,
        )
        .unwrap();

        let (name, payload) = resolve_install_source(&root, None).unwrap();
        assert_eq!(source_plugin_version(&root, &name, &payload), "3.2.1");

        let _ = fs::remove_dir_all(root);
    }
}
