//! Slash-command catalog for the WebUI composer.
//!
//! The web client and the terminal client accept different command sets: the
//! terminal keeps `/history`, `/resume`, and `/bg` local, while the WebUI
//! forwards server-owned commands and handles `/cd`, `/git`, `/plugin`, and the
//! transfer commands in the page itself. Keeping the catalog here gives the
//! composer one source of truth for names, argument hints, and descriptions
//! instead of embedding a second list in `app.html`.

use std::sync::LazyLock;

use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};

use crate::ai::driver::{
    commands::{plugin_arguments, plugin_command_output},
    proxy::proxy_usage,
};
use crate::ai::tools::task_tools::backends::{SUBAGENT_MODEL_USAGE, backend_registry};

/// One command offered by the WebUI composer completion menu.
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct ServeCommand {
    /// Command word without the leading `/` or `:`.
    pub name: &'static str,
    /// Argument hint appended after the name, without a leading space.
    pub usage: &'static str,
    /// One-line description shown beside the command.
    pub description: &'static str,
    /// Display grouping; the client keeps catalog order inside each group.
    pub group: &'static str,
}

/// Usage of `/plugin`. The web client parses the first bracket group into
/// subcommand literals and treats `[name]` as a metavar, so only the
/// subcommands are offered; installed names come from `GET /plugins`. Keep the
/// group aligned with `plugin_subcommands` in `prompt/completion.rs` plus the
/// `uninstall` alias the handler accepts.
const PLUGIN_USAGE: &str =
    "[list|install|remove|uninstall|enable|disable|info|update|commands|help] [name]";

/// Installed plugin names for the WebUI `/plugin remove|enable|disable|info`
/// completion. `POST /plugins` executes the command itself; this only feeds the
/// composer, so an unreadable plugins directory yields an empty list.
#[derive(Debug, Serialize)]
pub(crate) struct ServePlugins {
    plugins: Vec<String>,
}

/// Cap for a `/plugin` command line. Sources are paths or URLs; unbounded
/// input is not.
const MAX_PLUGIN_COMMAND_CHARS: usize = 4096;

/// Request body for `POST /plugins`: the full `/plugin` (either prefix)
/// command line as typed.
#[derive(Debug, Deserialize)]
pub(crate) struct PluginCommandRequest {
    command: String,
}

/// Response for `POST /plugins`: the lines the terminal prints, split by sink.
/// A failure reported by a subcommand arrives as `stderr` with status 200,
/// mirroring `POST /sessions/{id}/cd`; only a malformed request is a 4xx.
#[derive(Debug, Serialize)]
pub(crate) struct PluginCommandResponse {
    stdout: String,
    stderr: String,
}

/// Commands the WebUI can run end-to-end, in menu order.
///
/// `/model`, `/effort`, and `/theme` are intentionally absent: the page owns
/// those settings through its pickers, so suggesting a command that only
/// affects one throw-away turn child would be misleading. Terminal-only
/// commands (`/history`, `/resume`, `/bg`, `/close`, ...) stay absent for the
/// same reason.
pub(crate) const SERVE_COMMANDS: &[ServeCommand] = &[
    ServeCommand {
        name: "audit",
        usage: "[-f|--fast] [--deep] [instruction]",
        description: "Run the audit subagent, then verify and fix findings",
        group: "analysis",
    },
    ServeCommand {
        name: "task",
        usage: "[N] <goal> | status",
        description: "Run a multi-worker task room on the server",
        group: "analysis",
    },
    ServeCommand {
        name: "discuss",
        usage: "[N] <topic> | status",
        description: "Run a multi-member discussion on the server",
        group: "analysis",
    },
    ServeCommand {
        name: "goal",
        usage: "[target]",
        description: "Keep working until the goal is complete",
        group: "analysis",
    },
    ServeCommand {
        name: "changes",
        usage: "[--stat|--json|--patch|--open]",
        description: "Show files changed in this session",
        group: "analysis",
    },
    ServeCommand {
        name: "diff",
        usage: "[--stat|--json|--patch]",
        description: "Show the session diff",
        group: "analysis",
    },
    ServeCommand {
        name: "memo",
        usage: "[text]",
        description: "Save the last conclusion or given text to knowledge",
        group: "analysis",
    },
    ServeCommand {
        name: "distill-session",
        usage: "[session-id|archive.zip] [--dry-run] [--limit N]",
        description: "Distill a session into knowledge",
        group: "analysis",
    },
    ServeCommand {
        name: "compact",
        usage: "",
        description: "Compact the session context without deleting history",
        group: "session",
    },
    ServeCommand {
        name: "title",
        usage: "[text]",
        description: "Set or show the session title",
        group: "session",
    },
    ServeCommand {
        name: "mark",
        usage: "[<id>|current|last] [message]",
        description: "Mark a session as important",
        group: "session",
    },
    ServeCommand {
        name: "unmark",
        usage: "[<id>|current|last|--]",
        description: "Remove an important mark",
        group: "session",
    },
    ServeCommand {
        name: "archive",
        usage: "[<id>|current|last]",
        description: "Toggle the session archive flag",
        group: "session",
    },
    ServeCommand {
        name: "use",
        usage: "",
        description: "Set the subagent backend and sticky agent-team",
        group: "session",
    },
    ServeCommand {
        name: "subagent",
        usage: "",
        description: "Set the subagent backend and model",
        group: "session",
    },
    ServeCommand {
        name: "proxy",
        usage: "",
        description: "Start or exit a direct connection to a subagent backend",
        group: "session",
    },
    ServeCommand {
        name: "reset",
        usage: "",
        description: "Restore the default backend and clear overrides",
        group: "session",
    },
    ServeCommand {
        name: "agent",
        usage: "[name]",
        description: "List or switch agents",
        group: "session",
    },
    ServeCommand {
        name: "skills",
        usage: "[list|current|use|pin|unpin|help] [name]...",
        description: "List skills or activate them for the next message",
        group: "session",
    },
    ServeCommand {
        name: "personas",
        usage: "[list|current|use <name>]",
        description: "Manage personas",
        group: "session",
    },
    ServeCommand {
        name: "plugin",
        usage: PLUGIN_USAGE,
        description: "List, install, or manage plugins",
        group: "session",
    },
    ServeCommand {
        name: "cd",
        usage: "[dir]",
        description: "Show or change the session working directory",
        group: "workspace",
    },
    ServeCommand {
        name: "pwd",
        usage: "",
        description: "Show the session working directory",
        group: "workspace",
    },
    ServeCommand {
        name: "dirs",
        usage: "[add|del <DIR>]",
        description: "List or edit writable directories",
        group: "workspace",
    },
    ServeCommand {
        name: "add-dir",
        usage: "<DIR>",
        description: "Add a writable directory to this session",
        group: "workspace",
    },
    ServeCommand {
        name: "git",
        usage: "[commit|checkout|branch|switch|tree|list|show|delete|clear|help]",
        description: "Operate on session checkpoints and branches",
        group: "workspace",
    },
    ServeCommand {
        name: "export",
        usage: "[id|current] [output.zip]",
        description: "Download a session as a ZIP archive",
        group: "transfer",
    },
    ServeCommand {
        name: "export-md",
        usage: "[file.md]",
        description: "Download the last conclusion as Markdown",
        group: "transfer",
    },
    ServeCommand {
        name: "import",
        usage: "<file.zip> [as=<id>]",
        description: "Import a session archive",
        group: "transfer",
    },
    ServeCommand {
        name: "help",
        usage: "[commands|shortcuts]",
        description: "Show interactive commands and shortcuts",
        group: "info",
    },
    ServeCommand {
        name: "usage",
        usage: "[models|sources|today|7d|30d|all|daily]",
        description: "Show token usage statistics",
        group: "info",
    },
    ServeCommand {
        name: "proc",
        usage: "[list|kill <id>]",
        description: "List or stop background subagent processes",
        group: "info",
    },
];

/// `GET /commands`: the WebUI command catalog.
pub(super) fn command_catalog() -> &'static [ServeCommand] {
    static BACKEND_USAGE: LazyLock<(String, String)> = LazyLock::new(|| {
        let names = backend_registry().use_names().join("|");
        let backend_pick = format!("({names}) {SUBAGENT_MODEL_USAGE}");
        (
            format!("[{backend_pick}]"),
            format!("[{backend_pick} | --model <id>]"),
        )
    });
    static PROXY_USAGE: LazyLock<String> = LazyLock::new(proxy_usage);
    static CATALOG: LazyLock<Vec<ServeCommand>> = LazyLock::new(|| {
        let (use_usage, subagent_usage) = &*BACKEND_USAGE;
        SERVE_COMMANDS
            .iter()
            .copied()
            .map(|mut command| {
                command.usage = match command.name {
                    "use" => use_usage.as_str(),
                    "subagent" => subagent_usage.as_str(),
                    "proxy" => PROXY_USAGE.as_str(),
                    _ => command.usage,
                };
                command
            })
            .collect()
    });
    &CATALOG
}

pub(crate) async fn list_commands(
    State(state): State<super::ServeState>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = super::check_auth(&state, &headers) {
        return e.into_response();
    }
    (StatusCode::OK, Json(command_catalog())).into_response()
}

/// `GET /plugins`: installed plugin names for the WebUI composer.
pub(crate) async fn list_plugins(
    State(state): State<super::ServeState>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = super::check_auth(&state, &headers) {
        return e.into_response();
    }
    // The manifest scan reads the plugins directory, so it stays off the
    // async reactor like `/subagent-models`.
    let plugins = tokio::task::spawn_blocking(|| {
        crate::ai::plugins::installed_plugins()
            .into_iter()
            .map(|plugin| plugin.name)
            .collect()
    })
    .await
    .unwrap_or_default();
    (StatusCode::OK, Json(ServePlugins { plugins })).into_response()
}

/// `POST /plugins`: run a `/plugin` management command in the daemon.
///
/// The plugin store lives on the server host. Forwarded as a turn, the child
/// would run the command against server state and exit with its output on a
/// pipe the page never shows, so the daemon executes it here and returns the
/// captured text. Install may clone a git repository, so the work stays off the
/// async reactor.
pub(crate) async fn post_plugin_command(
    State(state): State<super::ServeState>,
    headers: HeaderMap,
    Json(req): Json<PluginCommandRequest>,
) -> Response {
    if let Err(e) = super::check_auth(&state, &headers) {
        return e.into_response();
    }
    if req.command.len() > MAX_PLUGIN_COMMAND_CHARS {
        return super::bad_request("oversized plugin command".to_string()).into_response();
    }
    // The same parser the REPL dispatcher uses, so both clients accept exactly
    // the lines the terminal does (`/plugin`, either prefix).
    let Some(arguments) = plugin_arguments(&req.command).map(str::to_string) else {
        return super::bad_request("not a /plugin command".to_string()).into_response();
    };
    match tokio::task::spawn_blocking(move || plugin_command_output(&arguments)).await {
        Ok(output) => (
            StatusCode::OK,
            Json(PluginCommandResponse {
                stdout: output.stdout,
                stderr: output.stderr,
            }),
        )
            .into_response(),
        // A panic inside the blocking task must not surface as a bare 500 or
        // an empty body the page would render as a blank reply.
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("plugin command failed: {err}")})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn command_catalog_is_well_formed() {
        let mut names = HashSet::new();
        for command in SERVE_COMMANDS {
            assert!(!command.name.is_empty(), "command name must not be empty");
            assert!(
                !command.name.starts_with('/') && !command.name.starts_with(':'),
                "catalog names are stored without a prefix: {}",
                command.name
            );
            assert!(
                command
                    .name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'),
                "command names use lowercase words and dashes: {}",
                command.name
            );
            assert!(
                names.insert(command.name),
                "duplicate command name: {}",
                command.name
            );
            assert!(
                !command.description.is_empty(),
                "command {} needs a description",
                command.name
            );
            assert!(
                !command.group.is_empty(),
                "command {} needs a group",
                command.name
            );
        }
    }

    #[test]
    fn command_catalog_covers_web_composer_commands() {
        for name in [
            "audit",
            "task",
            "discuss",
            "goal",
            "cd",
            "git",
            "export",
            "export-md",
            "import",
            "dirs",
            "add-dir",
            "title",
            "skills",
            "proxy",
        ] {
            assert!(
                SERVE_COMMANDS.iter().any(|command| command.name == name),
                "missing web composer command: {name}"
            );
        }
    }

    #[test]
    fn command_catalog_serializes_for_the_web_client() {
        let value = serde_json::to_value(command_catalog()).expect("catalog serializes");
        let commands = value.as_array().expect("catalog is an array");
        let first = commands.first().expect("catalog is not empty");
        for key in ["name", "usage", "description", "group"] {
            assert!(first.get(key).is_some(), "missing catalog field: {key}");
        }
        for (name, usage, description) in [
            (
                "use",
                "[(traecli|kernel|codex) [model|--model <id>]]",
                "Set the subagent backend and sticky agent-team",
            ),
            (
                "subagent",
                "[(traecli|kernel|codex) [model|--model <id>] | --model <id>]",
                "Set the subagent backend and model",
            ),
            (
                "proxy",
                "[off|traecli|codex] [model]",
                "Start or exit a direct connection to a subagent backend",
            ),
        ] {
            let command = commands
                .iter()
                .find(|command| command["name"] == name)
                .unwrap();
            assert_eq!(
                *command,
                serde_json::json!({"name": name, "usage": usage, "description": description, "group": "session"})
            );
        }
    }

    #[test]
    fn command_catalog_offers_plugin_management_command() {
        let command = SERVE_COMMANDS
            .iter()
            .find(|command| command.name == "plugin")
            .expect("missing web composer command: plugin");
        assert_eq!(command.usage, PLUGIN_USAGE);
        assert_eq!(command.group, "session");
        assert!(
            !SERVE_COMMANDS
                .iter()
                .any(|command| command.name == "plugins"),
            "only /plugin is offered"
        );
        // The web client turns the first bracket group into subcommand
        // literals; every word the handler accepts must appear there.
        let group = PLUGIN_USAGE
            .split_once(']')
            .expect("usage opens with a bracket group")
            .0
            .trim_start_matches('[');
        assert_eq!(
            group.split('|').collect::<Vec<_>>(),
            [
                "list",
                "install",
                "remove",
                "uninstall",
                "enable",
                "disable",
                "info",
                "update",
                "commands",
                "help",
            ]
        );
        // The trailing metavar keeps the client from offering a literal after a
        // typed subcommand; installed names come from `GET /plugins` instead.
        assert!(PLUGIN_USAGE.ends_with(" [name]"), "{PLUGIN_USAGE}");
    }

    #[test]
    fn plugin_names_serialize_for_the_web_client() {
        let value = serde_json::to_value(ServePlugins {
            plugins: vec!["alpha".to_string(), "beta-plugin".to_string()],
        })
        .expect("plugin names serialize");
        assert_eq!(
            value,
            serde_json::json!({ "plugins": ["alpha", "beta-plugin"] })
        );
        let empty = serde_json::to_value(ServePlugins {
            plugins: Vec::new(),
        })
        .unwrap();
        assert_eq!(empty, serde_json::json!({ "plugins": [] }));
    }

    #[test]
    fn plugin_command_response_serializes_for_the_web_client() {
        let value = serde_json::to_value(PluginCommandResponse {
            stdout: "demo 1.0.0 [enabled]\n".to_string(),
            stderr: String::new(),
        })
        .expect("plugin response serializes");
        assert_eq!(
            value,
            serde_json::json!({ "stdout": "demo 1.0.0 [enabled]\n", "stderr": "" })
        );
    }

    #[test]
    fn plugin_command_request_parses_the_typed_line() {
        let request: PluginCommandRequest =
            serde_json::from_str(r#"{"command":"/plugin list"}"#).expect("request parses");
        assert_eq!(request.command, "/plugin list");
        // A missing or non-string command is a malformed body, never a default.
        assert!(serde_json::from_str::<PluginCommandRequest>(r#"{"command":1}"#).is_err());
        assert!(serde_json::from_str::<PluginCommandRequest>(r#"{}"#).is_err());
    }
}
