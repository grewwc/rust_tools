use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicU64, Ordering},
};

use rust_tools::cw::SkipMap;
use serde_json::{Value, json};

use crate::ai::types::{FunctionDefinition, McpPrompt, McpResource, McpTool, ToolDefinition};

use super::connection::{McpServerConnection, RequestFailure};

/// Sends a JSON-RPC request to an MCP server connection. The transport owns
/// request/response correlation, so stdio and HTTP share this entry point.
/// The failure carries whether the request may have reached the server;
/// callers that only propagate the message can discard that detail.
pub(in crate::ai) fn send_request_to_conn(
    conn: &mut McpServerConnection,
    id: u64,
    method: &str,
    params: Option<Value>,
) -> Result<Value, RequestFailure> {
    conn.request(id, method, params)
}

/// Sends a JSON-RPC notification (no id, no response expected).
pub(in crate::ai) fn send_notification_to_conn(
    conn: &mut McpServerConnection,
    method: &str,
    params: Option<Value>,
) -> Result<(), String> {
    conn.notify(method, params)
}

/// Text content of a `tools/call` result: the first content block's text.
fn tool_call_content(result: &Value) -> String {
    result["content"]
        .as_array()
        .and_then(|arr| arr.first())
        .and_then(|c| c["text"].as_str())
        .unwrap_or("")
        .to_string()
}

/// Error for a tool call whose request may have reached the server but whose
/// result was lost. The call is never replayed automatically: a retry could
/// duplicate an external side effect (a sent message, a created ticket). The
/// message tells the model to verify the external state before retrying.
fn unknown_result_error(tool_name: &str, cause: &str) -> String {
    format!(
        "MCP tool call result unknown for '{tool_name}': {cause}. The request may have reached the server before the failure, so it was NOT retried automatically to avoid duplicating side effects; verify the external state before calling the tool again."
    )
}

pub(in crate::ai) type SharedMcpClient = Arc<std::sync::Mutex<McpClient>>;

type ServerId = String;

pub(in crate::ai) struct McpClient {
    pub(in crate::ai) servers: SkipMap<ServerId, Arc<Mutex<McpServerConnection>>>,
    next_id: AtomicU64,
    // Shared via Arc inside an RwLock: `routing_snapshot` is called by the
    // orchestrator every turn, and deep-cloning the whole tool/resource/prompt
    // cache is expensive (more so as tool schemas grow). Arc::clone is O(1),
    // and the cache is replaced wholesale, never modified in place. The RwLock
    // lets `rebuild_metadata_cache` replace caches through `&self` after a
    // tool-call restart without changing caller signatures.
    cached_tool_definitions: RwLock<Arc<Vec<ToolDefinition>>>,
    cached_resources: RwLock<Arc<Vec<(String, McpResource)>>>,
    cached_prompts: RwLock<Arc<Vec<(String, McpPrompt)>>>,
    cached_server_prefixes: RwLock<Arc<Vec<(String, String)>>>,
}

impl McpClient {
    pub(in crate::ai) fn new() -> Self {
        Self {
            servers: SkipMap::default(),
            next_id: AtomicU64::new(1),
            cached_tool_definitions: RwLock::new(Arc::new(Vec::new())),
            cached_resources: RwLock::new(Arc::new(Vec::new())),
            cached_prompts: RwLock::new(Arc::new(Vec::new())),
            cached_server_prefixes: RwLock::new(Arc::new(Vec::new())),
        }
    }

    /// Test-only client whose cached tool catalog is `tool_definitions`. No
    /// server connection exists behind it, so catalog consumers can be
    /// exercised without I/O.
    #[cfg(test)]
    pub(in crate::ai) fn with_cached_tool_definitions_for_test(
        tool_definitions: Vec<ToolDefinition>,
    ) -> Self {
        // `McpClient` implements `Drop`, so struct update syntax cannot be
        // used here; every field is listed explicitly instead.
        Self {
            servers: SkipMap::default(),
            next_id: AtomicU64::new(1),
            cached_tool_definitions: RwLock::new(Arc::new(tool_definitions)),
            cached_resources: RwLock::new(Arc::new(Vec::new())),
            cached_prompts: RwLock::new(Arc::new(Vec::new())),
            cached_server_prefixes: RwLock::new(Arc::new(Vec::new())),
        }
    }

    pub(in crate::ai) fn routing_snapshot(&self) -> Self {
        Self {
            servers: SkipMap::default(),
            next_id: AtomicU64::new(self.next_id.load(Ordering::Relaxed)),
            cached_tool_definitions: RwLock::new(Arc::clone(
                &*self
                    .cached_tool_definitions
                    .read()
                    .unwrap_or_else(|e| e.into_inner()),
            )),
            cached_resources: RwLock::new(Arc::clone(
                &*self
                    .cached_resources
                    .read()
                    .unwrap_or_else(|e| e.into_inner()),
            )),
            cached_prompts: RwLock::new(Arc::clone(
                &*self
                    .cached_prompts
                    .read()
                    .unwrap_or_else(|e| e.into_inner()),
            )),
            cached_server_prefixes: RwLock::new(Arc::clone(
                &*self
                    .cached_server_prefixes
                    .read()
                    .unwrap_or_else(|e| e.into_inner()),
            )),
        }
    }

    fn is_transport_error(err: &str) -> bool {
        let e = err.to_lowercase();
        e.contains("broken pipe")
            || e.contains("closed the stream unexpectedly")
            || e.contains("mcp response timeout")
            || e.contains("mcp http")
            || e.contains("mcp sse")
            || e.contains("failed waiting for mcp response")
            || e.contains("failed to read response")
            || e.contains("process exited with status")
            || e.contains("failed to get stdin")
            || e.contains("failed to get stdout")
            || e.contains("connection refused")
            || e.contains("error sending request")
    }

    fn is_protocol_desync_error(err: &str) -> bool {
        let e = err.to_lowercase();
        e.contains("mcp response id mismatch")
            || e.contains("failed to parse response")
            || e.contains("invalid json-rpc version")
    }

    fn is_user_interrupt_error(err: &str) -> bool {
        let e = err.to_lowercase();
        e.contains("canceled by user")
            || e.contains("cancelled by user")
            || e.contains("interrupted by user")
    }

    fn restart_connection(&self, conn: &mut McpServerConnection) -> Result<(), String> {
        conn.restart()?;

        self.initialize_server(conn)?;
        conn.tools = self.list_tools(conn)?;
        conn.resources = self.list_resources(conn)?;
        conn.prompts = self.list_prompts(conn)?;
        Ok(())
    }

    pub(in crate::ai) fn rebuild_metadata_cache(&self) {
        let mut tool_definitions = Vec::new();
        let mut resources = Vec::new();
        let mut prompts = Vec::new();
        let mut server_prefixes = Vec::with_capacity(self.servers.len());

        for (server_name, conn) in &self.servers {
            server_prefixes.push((server_name.clone(), format!("mcp_{server_name}_")));

            let Ok(conn) = conn.lock() else {
                continue;
            };

            tool_definitions.reserve(conn.tools.len());
            for tool in &conn.tools {
                tool_definitions.push(ToolDefinition {
                    tool_type: "function".to_string(),
                    function: FunctionDefinition {
                        name: format!("mcp_{}_{}", server_name, tool.name),
                        description: tool.description.clone().unwrap_or_default(),
                        parameters: tool.input_schema.clone(),
                    },
                });
            }

            resources.reserve(conn.resources.len());
            resources.extend(
                conn.resources
                    .iter()
                    .cloned()
                    .map(|resource| (server_name.clone(), resource)),
            );

            prompts.reserve(conn.prompts.len());
            prompts.extend(
                conn.prompts
                    .iter()
                    .cloned()
                    .map(|prompt| (server_name.clone(), prompt)),
            );
        }

        rust_tools::sortw::stable_sort_by(&mut server_prefixes, |a, b| b.1.len().cmp(&a.1.len()));
        *self
            .cached_tool_definitions
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(tool_definitions);
        *self
            .cached_resources
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(resources);
        *self
            .cached_prompts
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(prompts);
        *self
            .cached_server_prefixes
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(server_prefixes);
    }

    fn next_request_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn send_request(
        &self,
        conn: &mut McpServerConnection,
        method: &str,
        params: Option<Value>,
    ) -> Result<Value, String> {
        let id = self.next_request_id();
        send_request_to_conn(conn, id, method, params).map_err(|failure| failure.message)
    }

    fn initialize_server(&self, conn: &mut McpServerConnection) -> Result<(), String> {
        let params = json!({
            "protocolVersion": conn.protocol_version(),
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {}
            },
            "clientInfo": {
                "name": "rust-tools-ai",
                "version": "1.0.0"
            }
        });

        let id1 = self.next_request_id();
        send_request_to_conn(conn, id1, "initialize", Some(params))
            .map_err(|failure| failure.message)?;
        // notifications/initialized is a notification (no id, no response
        // expected); it must not be sent as a request.
        send_notification_to_conn(conn, "notifications/initialized", None)?;
        Ok(())
    }

    fn list_tools(&self, conn: &mut McpServerConnection) -> Result<Vec<McpTool>, String> {
        let result = match self.send_request(conn, "tools/list", None) {
            Ok(v) => v,
            Err(err) => {
                if super::is_method_not_found(&err) {
                    return Ok(Vec::new());
                }
                return Err(err);
            }
        };

        let tools = result["tools"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| serde_json::from_value(t.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();

        Ok(tools)
    }

    fn list_resources(&self, conn: &mut McpServerConnection) -> Result<Vec<McpResource>, String> {
        let result = match self.send_request(conn, "resources/list", None) {
            Ok(v) => v,
            Err(err) => {
                if super::is_method_not_found(&err) {
                    return Ok(Vec::new());
                }
                return Err(err);
            }
        };

        let resources = result["resources"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|r| serde_json::from_value(r.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();

        Ok(resources)
    }

    fn list_prompts(&self, conn: &mut McpServerConnection) -> Result<Vec<McpPrompt>, String> {
        let result = match self.send_request(conn, "prompts/list", None) {
            Ok(v) => v,
            Err(err) => {
                if super::is_method_not_found(&err) {
                    return Ok(Vec::new());
                }
                return Err(err);
            }
        };

        let prompts = result["prompts"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| serde_json::from_value(p.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();

        Ok(prompts)
    }

    pub(in crate::ai) fn call_tool(
        &self,
        server_name: &str,
        tool_name: &str,
        arguments: Value,
    ) -> Result<String, String> {
        let conn_cell = self
            .servers
            .get_str_ref(server_name)
            .ok_or_else(|| format!("Server not found: {}", server_name))?;

        let mut conn = conn_cell
            .lock()
            .map_err(|_| format!("Server connection poisoned: {}", server_name))?;
        let id1 = self.next_request_id();
        let params1 = json!({ "name": tool_name, "arguments": arguments.clone() });
        let first = send_request_to_conn(&mut conn, id1, "tools/call", Some(params1));
        match first {
            Ok(result) => return Ok(tool_call_content(&result)),
            Err(failure) => {
                let err = failure.message;
                if Self::is_user_interrupt_error(&err) {
                    let restart_res = self.restart_connection(&mut conn);
                    drop(conn);
                    if restart_res.is_ok() {
                        // A restart re-runs tools/list; keep the routing/schema
                        // cache in sync with the live tool set.
                        self.rebuild_metadata_cache();
                    }
                    return match restart_res {
                        Ok(()) => Err(format!(
                            "MCP tool call canceled by user (Ctrl+C): {}",
                            tool_name
                        )),
                        Err(restart_err) => Err(format!(
                            "MCP tool call canceled by user (Ctrl+C): {} | restart failed: {}",
                            tool_name, restart_err
                        )),
                    };
                }
                if !Self::is_transport_error(&err) && !Self::is_protocol_desync_error(&err) {
                    return Err(err);
                }
                // Reconnect unconditionally, but replay only when the failure
                // proves the call never executed (`possibly_sent == false`:
                // the request never left the client, or the server explicitly
                // rejected it). A timeout, dead stream, or failed write may
                // have delivered the request; replaying could duplicate its
                // side effects.
                let restart_res = self.restart_connection(&mut conn);
                drop(conn);
                if restart_res.is_ok() {
                    self.rebuild_metadata_cache();
                }
                match restart_res {
                    Ok(()) if failure.possibly_sent => Err(unknown_result_error(tool_name, &err)),
                    Ok(()) => {
                        let mut conn2 = conn_cell
                            .lock()
                            .map_err(|_| format!("Server connection poisoned: {}", server_name))?;
                        let id2 = self.next_request_id();
                        let params2 = json!({ "name": tool_name, "arguments": arguments.clone() });
                        match send_request_to_conn(&mut conn2, id2, "tools/call", Some(params2)) {
                            Ok(result) => Ok(tool_call_content(&result)),
                            // The replay itself may have executed; report the
                            // same unknown-result contract instead of a bare
                            // timeout the model would simply retry.
                            Err(retry) if retry.possibly_sent => {
                                Err(unknown_result_error(tool_name, &retry.message))
                            }
                            Err(retry) => Err(retry.message),
                        }
                    }
                    Err(restart_err) => {
                        if failure.possibly_sent {
                            return Err(format!(
                                "{} | restart failed: {}",
                                unknown_result_error(tool_name, &err),
                                restart_err
                            ));
                        }
                        let kind = if Self::is_protocol_desync_error(&err) {
                            "Protocol desync"
                        } else {
                            "Transport error"
                        };
                        Err(format!(
                            "{}: {} | restart failed: {}",
                            kind, err, restart_err
                        ))
                    }
                }
            }
        }
    }

    pub(in crate::ai) fn get_all_tools(&self) -> Vec<ToolDefinition> {
        self.cached_tool_definitions
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .clone()
    }

    /// Returns an `Arc` snapshot of the cached tool definitions, avoiding a
    /// full `Vec<ToolDefinition>` clone (O(n)) while holding the
    /// `SharedMcpClient` outer lock, leaving conversion work to callers after
    /// they release it.
    pub(in crate::ai) fn cached_tool_definitions_arc(&self) -> Arc<Vec<ToolDefinition>> {
        Arc::clone(
            &self
                .cached_tool_definitions
                .read()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }

    pub(in crate::ai) fn parse_tool_name_for_known_server(
        &self,
        full_name: &str,
    ) -> Option<(String, String)> {
        if !full_name.starts_with("mcp_") {
            return None;
        }

        let prefixes = self
            .cached_server_prefixes
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for (server_name, prefix) in prefixes.iter() {
            if let Some(tool_name) = full_name.strip_prefix(prefix)
                && !tool_name.is_empty()
            {
                return Some((server_name.clone(), tool_name.to_string()));
            }
        }

        None
    }

    pub(in crate::ai) fn get_all_resources(&self) -> Vec<(String, McpResource)> {
        self.cached_resources
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .clone()
    }

    pub(in crate::ai) fn get_all_prompts(&self) -> Vec<(String, McpPrompt)> {
        self.cached_prompts
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .clone()
    }

    pub(in crate::ai) fn disconnect_all(&mut self) {
        for (_, conn) in self.servers.drain() {
            drop(conn);
        }
        *self
            .cached_tool_definitions
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(Vec::new());
        *self
            .cached_resources
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(Vec::new());
        *self
            .cached_prompts
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(Vec::new());
        *self
            .cached_server_prefixes
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Arc::new(Vec::new());
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        self.disconnect_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: name.to_string(),
                description: format!("description of {name}"),
                parameters: json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } },
                    "required": ["query"]
                }),
            },
        }
    }

    fn wire(tools: &[ToolDefinition]) -> Value {
        serde_json::to_value(tools).expect("tool definitions serialize")
    }

    #[test]
    fn mcp_catalog_snapshot_matches_owned_copy_and_survives_rebuild() {
        let client = McpClient::with_cached_tool_definitions_for_test(vec![
            tool("mcp_beta_lookup"),
            tool("mcp_alpha_search"),
        ]);
        let snapshot = client.cached_tool_definitions_arc();

        // The snapshot carries exactly what the owned accessor returns: the
        // same names, order, descriptions, and schemas.
        assert_eq!(wire(&snapshot), wire(&client.get_all_tools()));
        // Repeated reads share one allocation instead of cloning the catalog.
        assert!(Arc::ptr_eq(
            &snapshot,
            &client.cached_tool_definitions_arc()
        ));

        // A rebuild replaces the cache wholesale; a snapshot taken earlier
        // keeps serving the definitions it was taken from.
        client.rebuild_metadata_cache();
        assert_eq!(snapshot.len(), 2);
        assert_eq!(snapshot[0].function.name, "mcp_beta_lookup");
        assert!(client.cached_tool_definitions_arc().is_empty());
        assert!(client.get_all_tools().is_empty());
    }

    /// Regression: a `tools/call` whose response is lost (the fake server
    /// stalls past the request timeout) must not be replayed after the
    /// reconnect, because the server may already have executed its side
    /// effect. The fake server logs every `tools/call` it receives; after the
    /// call returns, the log must hold exactly one entry.
    #[cfg(unix)]
    #[test]
    fn call_tool_reports_unknown_result_instead_of_replaying() {
        use crate::ai::types::{McpServerConfig, McpTransportKind};

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let log_path = std::env::temp_dir().join(format!("mcp_replay_regression_{unique}.log"));
        let script = r#"
log="__LOG__"
while IFS= read -r line; do
  case "$line" in
    *'"method":"tools/call"'*)
      printf 'call\n' >> "$log"
      sleep 10
      ;;
    *'"method":"initialize"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"do_thing","inputSchema":{"type":"object"}}]}}\n' "$id"
      ;;
    *'"method":"notifications/initialized"'*)
      ;;
    *)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"Method not found"}}\n' "$id"
      ;;
  esac
done
"#;
        let script = script.replace("__LOG__", log_path.to_str().unwrap());
        let config = McpServerConfig {
            command: "/bin/sh".to_string(),
            args: vec!["-c".to_string(), script],
            env: Default::default(),
            url: String::new(),
            headers: Default::default(),
            transport: Some(McpTransportKind::Stdio),
            // Short enough that the fake server's stall reliably times out.
            request_timeout_ms: 800,
            disabled: false,
        };

        let mut client = McpClient::new();
        let mut conn = McpServerConnection::connect("fake", &config).unwrap();
        client.initialize_server(&mut conn).unwrap();
        conn.tools = client.list_tools(&mut conn).unwrap();
        assert_eq!(conn.tools.len(), 1);
        client
            .servers
            .insert("fake".to_string(), Arc::new(Mutex::new(conn)));

        let err = client
            .call_tool("fake", "do_thing", json!({}))
            .expect_err("an unknown-result error is expected; replay is forbidden");
        assert!(
            err.contains("result unknown"),
            "expected the unknown-result contract, got: {err}"
        );

        let log = std::fs::read_to_string(&log_path).unwrap();
        let calls = log.lines().filter(|line| *line == "call").count();
        assert_eq!(
            calls, 1,
            "the timed-out call was replayed after reconnect: {log}"
        );
        std::fs::remove_file(&log_path).ok();
    }

    /// Regression: a stdio write failure must not replay the call. The
    /// request body and its framing newline are written separately, so a
    /// failure can leave the server holding part of the request; the client
    /// cannot prove nothing executed, so the unknown-result contract applies
    /// even though the connection is restarted. The fake server closes its
    /// stdin (flag mode) so the first write fails with EPIPE; after the
    /// restart the call log must stay empty — no replayed `tools/call` may
    /// arrive at the fresh server.
    #[cfg(unix)]
    #[test]
    fn call_tool_does_not_replay_after_stdio_write_failure() {
        use crate::ai::types::{McpServerConfig, McpTransportKind};

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("mcp_write_failure_{unique}"));
        let flag_path = base.with_extension("flag");
        let marker_path = base.with_extension("marker");
        let log_path = base.with_extension("log");
        let script = r#"
if [ -f "__FLAG__" ]; then
  exec 0<&-
  touch "__MARKER__"
  sleep 30
  exit 0
fi
log="__LOG__"
while IFS= read -r line; do
  id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  case "$line" in
    *'"method":"tools/call"'*)
      printf 'call\n' >> "$log"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"done"}]}}\n' "$id"
      ;;
    *'"method":"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}}}}\n' "$id"
      ;;
    *'"method":"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"do_thing","inputSchema":{"type":"object"}}]}}\n' "$id"
      ;;
    *'"method":"notifications/initialized"'*)
      ;;
    *)
      printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"Method not found"}}\n' "$id"
      ;;
  esac
done
"#;
        let script = script
            .replace("__FLAG__", flag_path.to_str().unwrap())
            .replace("__MARKER__", marker_path.to_str().unwrap())
            .replace("__LOG__", log_path.to_str().unwrap());
        let config = McpServerConfig {
            command: "/bin/sh".to_string(),
            args: vec!["-c".to_string(), script],
            env: Default::default(),
            url: String::new(),
            headers: Default::default(),
            transport: Some(McpTransportKind::Stdio),
            request_timeout_ms: 2000,
            disabled: false,
        };

        // Flag mode: the fake server closes its stdin and signals readiness,
        // so the first tools/call write fails with EPIPE.
        std::fs::write(&flag_path, b"").unwrap();
        let mut client = McpClient::new();
        let mut conn = McpServerConnection::connect("fake", &config).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !marker_path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "the fake server never closed its stdin"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // The restarted server must behave normally so the test observes the
        // replay decision, not a broken restart.
        std::fs::remove_file(&flag_path).unwrap();
        client
            .servers
            .insert("fake".to_string(), Arc::new(Mutex::new(conn)));

        let err = client
            .call_tool("fake", "do_thing", json!({}))
            .expect_err("a write failure must surface as an error; replay is forbidden");
        assert!(
            err.contains("result unknown"),
            "expected the unknown-result contract, got: {err}"
        );
        assert!(
            !log_path.exists(),
            "the failed write was replayed after reconnect: {:?}",
            std::fs::read_to_string(&log_path)
        );
        std::fs::remove_file(&flag_path).ok();
        std::fs::remove_file(&marker_path).ok();
        std::fs::remove_file(&log_path).ok();
    }
}
