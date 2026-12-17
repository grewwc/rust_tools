//! Stdio MCP server exposing the read-only session inspection tools
//! (`session_list`, `session_read`, `session_search`) to external subagent
//! backends.
//!
//! External backends such as TraeCLI run as separate processes and do not
//! receive the in-process tool registry. Spawning `a` with
//! `--session-mcp-server <history-file>` starts this server bound to the parent
//! runtime's session store; the TraeCLI runner passes the same executable
//! through its `-c 'mcp_servers.<name>={...}'` config override. The tool
//! implementations are the ones the in-process agent uses
//! (`tools::session_tools`), so session-id validation, pagination, and the
//! read-only boundary stay identical.

use std::path::{Path, PathBuf};

use mcp_stdio::{JsonRpcErr, McpServer, text_content};
use serde_json::{Value, json};

use crate::ai::history::SessionStore;
use crate::ai::tools::session_tools::{
    execute_session_list_with_store, execute_session_read_with_store,
    execute_session_search_with_store,
};

/// Tool names exposed by this server, in `tools/list` order.
const SESSION_TOOL_NAMES: [&str; 3] = ["session_list", "session_read", "session_search"];

/// Config key under which backends register this server in their MCP config.
pub(in crate::ai) const SESSION_MCP_SERVER_NAME: &str = "a_session";

/// Backend-neutral launch descriptor for the session-tools MCP server.
///
/// External backends (TraeCLI today, future Codex/Claude/OpenCode CLIs)
/// translate this into their own MCP configuration instead of duplicating the
/// command/argument layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::ai) struct SessionMcpServerSpec {
    pub(in crate::ai) command: PathBuf,
    pub(in crate::ai) args: Vec<String>,
}

impl SessionMcpServerSpec {
    /// Build the descriptor for a parent session store file. Uses the live
    /// `a` executable so the child can re-enter the same build's
    /// `--session-mcp-server` entry point.
    pub(in crate::ai) fn for_history_file(history_file: &Path) -> Option<Self> {
        let command = crate::ai::exe_path::runtime_exe()
            .or_else(|_| std::env::current_exe())
            .ok()?;
        let history_file = absolute_history_file(history_file);
        Some(Self {
            command,
            args: vec![
                "--session-mcp-server".to_string(),
                history_file.to_string_lossy().into_owned(),
            ],
        })
    }
}

/// Resolve a possibly-relative store path against the parent process's
/// working directory. External backends launch the MCP server from the task
/// working directory (`-C <cwd>`), so a relative path would resolve against
/// the task directory instead of the parent's store.
pub(in crate::ai) fn absolute_history_file(history_file: &Path) -> PathBuf {
    if history_file.is_absolute() {
        return history_file.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(history_file))
        .unwrap_or_else(|_| history_file.to_path_buf())
}

struct SessionToolsServer {
    store: SessionStore,
}

impl McpServer for SessionToolsServer {
    fn initialize_result(&self) -> Value {
        json!({
            "protocolVersion": "2024-11-05",
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "a-session-tools",
                "version": env!("CARGO_PKG_VERSION"),
            }
        })
    }

    fn tools_list_result(&self) -> Value {
        let names: Vec<String> = SESSION_TOOL_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect();
        let tools: Vec<Value> = crate::ai::tools::get_tool_definitions_by_names(&names)
            .into_iter()
            .map(|definition| {
                json!({
                    "name": definition.function.name,
                    "description": definition.function.description,
                    "inputSchema": definition.function.parameters,
                })
            })
            .collect();
        json!({ "tools": tools })
    }

    async fn handle_tools_call(&mut self, params: Option<Value>) -> Result<Value, JsonRpcErr> {
        let params = params.ok_or_else(|| JsonRpcErr::new(-32602, "missing params", None))?;
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let result = match name {
            "session_list" => execute_session_list_with_store(&self.store, &args),
            "session_read" => execute_session_read_with_store(&self.store, &args),
            "session_search" => execute_session_search_with_store(&self.store, &args),
            _ => {
                return Err(JsonRpcErr::new(
                    -32601,
                    &format!("Unknown tool: {name}"),
                    None,
                ));
            }
        };
        Ok(match result {
            Ok(text) => text_content(text),
            Err(message) => json!({
                "isError": true,
                "content": [{ "type": "text", "text": message }],
            }),
        })
    }
}

/// Run the session-tools MCP server against `<history-file>` (the session
/// store base file the parent `a` runtime uses) until stdin closes.
pub(crate) fn run(history_file: &str) -> Result<(), Box<dyn std::error::Error>> {
    let store = SessionStore::new(Path::new(history_file));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(mcp_stdio::run(SessionToolsServer { store }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server(root: &Path) -> SessionToolsServer {
        SessionToolsServer {
            store: SessionStore::new(&root.join("history-file")),
        }
    }

    #[test]
    fn tools_list_exposes_the_session_tools() {
        let dir = std::env::temp_dir().join(format!(
            "a-session-mcp-list-{}",
            std::process::id()
        ));
        let listed = server(&dir).tools_list_result();
        let names: Vec<&str> = listed["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        assert_eq!(
            names,
            vec!["session_list", "session_read", "session_search"]
        );
        for tool in listed["tools"].as_array().expect("tools array") {
            assert!(tool["description"].as_str().is_some_and(|d| !d.is_empty()));
            assert_eq!(tool["inputSchema"]["type"], "object");
        }
    }

    #[tokio::test]
    async fn session_list_tool_call_runs_against_the_configured_store() {
        let dir = std::env::temp_dir().join(format!(
            "a-session-mcp-call-{}",
            std::process::id()
        ));
        let mut server = server(&dir);
        let result = match server
            .handle_tools_call(Some(json!({
                "name": "session_list",
                "arguments": { "limit": 5 }
            })))
            .await
        {
            Ok(result) => result,
            Err(error) => panic!("session_list failed: {}", error.message),
        };
        assert_eq!(result["content"][0]["type"], "text");
        assert_eq!(result["content"][0]["text"], "No sessions found.");
    }

    #[tokio::test]
    async fn unknown_tool_is_a_protocol_error() {
        let dir = std::env::temp_dir().join(format!(
            "a-session-mcp-unknown-{}",
            std::process::id()
        ));
        let mut server = server(&dir);
        let error = match server
            .handle_tools_call(Some(json!({ "name": "write_file" })))
            .await
        {
            Ok(_) => panic!("unknown tool must fail"),
            Err(error) => error,
        };
        assert_eq!(error.code, -32601);
    }

    #[test]
    fn launch_descriptor_targets_the_session_mcp_entry_point() {
        let history_file = Path::new("/tmp/session-store.sqlite");
        let spec = SessionMcpServerSpec::for_history_file(history_file)
            .expect("current executable is resolvable");
        assert_eq!(
            spec.args,
            vec![
                "--session-mcp-server".to_string(),
                "/tmp/session-store.sqlite".to_string()
            ]
        );
        assert!(spec.command.is_absolute());
    }

    #[test]
    fn relative_history_file_is_absolutized_against_the_parent_cwd() {
        let relative = Path::new("data/history.sqlite");
        let expected = std::env::current_dir()
            .expect("parent cwd")
            .join(relative);
        let spec = SessionMcpServerSpec::for_history_file(relative)
            .expect("current executable is resolvable");
        let arg = Path::new(spec.args.last().expect("history argument"));
        assert!(arg.is_absolute(), "{}", arg.display());
        assert_eq!(arg, expected);
    }
}
