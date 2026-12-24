use std::error::Error;
use std::fs;
use std::io;
use std::path::PathBuf;

use crate::ai::mcp::{McpClient, connection::McpServerConnection};
use crate::ai::types::{App, McpPrompt, McpResource, McpServerConfig, McpTool};
use rust_tools::cw::SkipMap;

#[derive(Debug, Clone)]
pub struct McpConfigProbe {
    pub config_path: String,
    pub exists: bool,
}

#[derive(Debug, Clone)]
pub struct McpInitReport {
    pub config_path: String,
    pub loaded: bool,
    pub server_count: usize,
    pub tool_count: usize,
    pub resource_count: usize,
    pub prompt_count: usize,
    pub failures: Vec<String>,
}

pub struct PreparedMcpInit {
    pub report: McpInitReport,
    pub loaded_servers: SkipMap<String, McpServerConfig>,
    pub client: McpClient,
}

fn empty_prepared_mcp_init(report: McpInitReport) -> PreparedMcpInit {
    PreparedMcpInit {
        report,
        loaded_servers: SkipMap::default(),
        client: McpClient::new(),
    }
}

pub fn probe_mcp_config(app: &App) -> McpConfigProbe {
    let cfg = crate::commonw::configw::get_all_config();
    let mcp_path = if !app.cli.mcp_config.trim().is_empty() {
        app.cli.mcp_config.trim().to_string()
    } else {
        cfg.get_opt("ai.mcp.config")
            .unwrap_or_else(|| "~/.config/mcp.json".to_string())
    };
    let mcp_path = crate::commonw::utils::expanduser(&mcp_path);
    let mcp_path = mcp_path.as_ref().to_string();

    let exists = fs::metadata(&mcp_path).is_ok();

    McpConfigProbe {
        config_path: mcp_path,
        exists,
    }
}

#[crate::ai::agent_hang_span(
    "pre-fix",
    "M",
    "driver::run:init_mcp",
    "[DEBUG] initializing mcp",
    "[DEBUG] initialized mcp",
    {},
    {
        "loaded": __agent_hang_result.loaded,
        "server_count": __agent_hang_result.server_count,
        "tool_count": __agent_hang_result.tool_count,
        "elapsed_ms": __agent_hang_elapsed_ms,
    }
)]
pub async fn init_mcp(app: &mut App, mcp_client: &mut McpClient) -> McpInitReport {
    let cfg = crate::commonw::configw::get_all_config();
    let mcp_path = if !app.cli.mcp_config.trim().is_empty() {
        app.cli.mcp_config.trim().to_string()
    } else {
        cfg.get_opt("ai.mcp.config")
            .unwrap_or_else(|| "~/.config/mcp.json".to_string())
    };
    let mcp_path = crate::commonw::utils::expanduser(&mcp_path);
    let mcp_path = mcp_path.as_ref();

    let prepared = prepare_mcp_initialization_from_path_with_plugins(
        mcp_path.to_string(),
        crate::ai::plugins::plugin_mcp_files(),
    )
    .await;
    apply_prepared_mcp_init(app, mcp_client, prepared)
}

pub async fn prepare_mcp_initialization_from_path(config_path: String) -> PreparedMcpInit {
    let fallback_config_path = config_path.clone();
    prepare_mcp_initialization_from_path_inner(config_path, false, None, Vec::new())
        .await
        .unwrap_or_else(|| empty_prepared_mcp_init(new_mcp_init_report(fallback_config_path)))
}

pub async fn prepare_mcp_initialization_from_path_interruptible(
    config_path: String,
    local_interrupt_futex: Option<aios_kernel::primitives::FutexAddr>,
) -> Option<PreparedMcpInit> {
    prepare_mcp_initialization_from_path_inner(
        config_path,
        true,
        local_interrupt_futex,
        Vec::new(),
    )
    .await
}

async fn prepare_mcp_initialization_from_path_with_plugins(
    config_path: String,
    plugin_files: Vec<(String, PathBuf)>,
) -> PreparedMcpInit {
    let fallback_config_path = config_path.clone();
    prepare_mcp_initialization_from_path_inner(config_path, false, None, plugin_files)
        .await
        .unwrap_or_else(|| empty_prepared_mcp_init(new_mcp_init_report(fallback_config_path)))
}

async fn prepare_mcp_initialization_from_path_inner(
    config_path: String,
    interruptible: bool,
    local_interrupt_futex: Option<aios_kernel::primitives::FutexAddr>,
    plugin_files: Vec<(String, PathBuf)>,
) -> Option<PreparedMcpInit> {
    let report = new_mcp_init_report(config_path.clone());

    let mut servers = match fs::metadata(&config_path) {
        Ok(_) => match super::super::mcp::load_mcp_config_from_file(&config_path) {
            Ok(servers) => servers,
            Err(err) => {
                eprintln!("[mcp] failed to load config from {}: {}", config_path, err);
                Default::default()
            }
        },
        Err(err) => {
            if err.kind() != io::ErrorKind::NotFound {
                eprintln!(
                    "[mcp] failed to access config file {}: {}",
                    config_path, err
                );
            }
            Default::default()
        }
    };

    for (plugin, path) in plugin_files {
        let path = path.display().to_string();
        match super::super::mcp::load_mcp_config_from_file(&path) {
            Ok(plugin_servers) => {
                for (name, config) in plugin_servers {
                    let key = format!("{plugin}__{name}");
                    if servers.get_ref(&key).is_some() {
                        eprintln!(
                            "[mcp] plugin `{plugin}` server `{name}` collides with an existing server; skipping"
                        );
                    } else {
                        servers.insert(key, config);
                    }
                }
            }
            Err(err) => {
                eprintln!("[mcp] failed to load plugin `{plugin}` config {path}: {err}");
            }
        }
    }

    let loaded_servers = servers;

    let server_entries: Vec<_> = loaded_servers
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let results =
        connect_configured_servers(&server_entries, interruptible, local_interrupt_futex).await?;

    Some(assemble_prepared_mcp_init(
        report,
        loaded_servers,
        &server_entries,
        results,
    ))
}

fn new_mcp_init_report(config_path: String) -> McpInitReport {
    McpInitReport {
        config_path,
        loaded: false,
        server_count: 0,
        tool_count: 0,
        resource_count: 0,
        prompt_count: 0,
        failures: Vec::new(),
    }
}

/// Connect every configured server concurrently and return one result per
/// entry, aligned with `server_entries`. Each connection owns its transport and
/// request-ID counter, so servers share no state while connecting; the ordered
/// merge in `assemble_prepared_mcp_init` is what keeps the registry identical
/// to a serial connect loop.
///
/// Returns `None` when an interrupt is pending. The serial loop checked before
/// the first server and after each server; this checks before spawning anything
/// and again as each connection completes, so an interrupt still abandons the
/// preload. Connections still in flight are dropped when their blocking task
/// finishes, which reaps their child processes.
async fn connect_configured_servers(
    server_entries: &[(String, McpServerConfig)],
    interruptible: bool,
    local_interrupt_futex: Option<aios_kernel::primitives::FutexAddr>,
) -> Option<Vec<Result<McpServerConnection, String>>> {
    use futures_util::stream::{FuturesUnordered, StreamExt};

    if server_entries.is_empty() {
        return Some(Vec::new());
    }
    if interruptible && crate::ai::driver::signal::interrupt_sources_ready(local_interrupt_futex) {
        return None;
    }

    let mut in_flight = FuturesUnordered::new();
    let mut results: Vec<Option<Result<McpServerConnection, String>>> =
        (0..server_entries.len()).map(|_| None).collect();
    for (index, (name, cfg)) in server_entries.iter().enumerate() {
        let name = name.clone();
        let cfg = cfg.clone();
        in_flight.push(async move { (index, connect_single_server_async(name, cfg).await) });
    }

    while let Some((index, result)) = in_flight.next().await {
        if interruptible
            && crate::ai::driver::signal::interrupt_sources_ready(local_interrupt_futex)
        {
            return None;
        }
        results[index] = Some(result);
    }

    Some(
        results
            .into_iter()
            .map(|result| result.expect("every server connection completed"))
            .collect(),
    )
}

/// Merge per-server connection results into the client in configured order,
/// then finalize the report. Walking `server_entries` rather than completion
/// order keeps failure logging and `report.failures` identical to a serial
/// connect loop; `rebuild_metadata_cache` walks the key-sorted `servers` map,
/// so tool order never depends on insertion order.
fn assemble_prepared_mcp_init(
    mut report: McpInitReport,
    loaded_servers: SkipMap<String, McpServerConfig>,
    server_entries: &[(String, McpServerConfig)],
    results: Vec<Result<McpServerConnection, String>>,
) -> PreparedMcpInit {
    let mut client = McpClient::new();
    for ((name, _cfg), result) in server_entries.iter().zip(results) {
        match result {
            Ok(conn) => {
                client.servers.insert(
                    name.clone(),
                    std::sync::Arc::new(std::sync::Mutex::new(conn)),
                );
            }
            Err(err) => {
                eprintln!("[mcp] failed to connect to server {}: {}", name, err);
                report.failures.push(format!("{}: {}", name, err));
            }
        }
    }

    client.rebuild_metadata_cache();
    report.loaded = true;
    report.server_count = loaded_servers.len();
    report.tool_count = client.get_all_tools().len();
    report.resource_count = client.get_all_resources().len();
    report.prompt_count = client.get_all_prompts().len();

    PreparedMcpInit {
        report,
        loaded_servers,
        client,
    }
}

pub fn apply_prepared_mcp_init(
    app: &mut App,
    mcp_client: &mut McpClient,
    prepared: PreparedMcpInit,
) -> McpInitReport {
    let PreparedMcpInit {
        report,
        loaded_servers,
        client,
    } = prepared;

    *mcp_client = client;

    if let Some(ctx) = app.agent_context.as_mut() {
        ctx.mcp_servers = loaded_servers;
        ctx.tools.extend(mcp_client.get_all_tools());
    }
    crate::ai::tools::enable_tools::set_available_mcp_tools(mcp_client.get_all_tools());

    report
}

/// Asynchronously connect a single MCP server (wraps blocking operations with
/// spawn_blocking).
async fn connect_single_server_async(
    name: String,
    config: McpServerConfig,
) -> Result<McpServerConnection, String> {
    tokio::task::spawn_blocking(move || connect_single_server(&name, &config))
        .await
        .map_err(|e| format!("Task join error: {}", e))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::tools::os_tools::{GLOBAL_OS, init_os_tools_globals};

    #[tokio::test]
    async fn interruptible_prepare_mcp_init_stops_before_connecting_servers() {
        let _signal_guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let kernel = crate::ai::driver::new_local_kernel();
        init_os_tools_globals(kernel.clone());
        crate::ai::driver::signal::clear_request_interrupt();

        let config_path =
            std::env::temp_dir().join(format!("mcp-interruptible-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(
            &config_path,
            r#"{
                "mcpServers": {
                    "demo": {
                        "command": "/definitely/not/run",
                        "args": ["--demo"]
                    }
                }
            }"#,
        )
        .unwrap();

        crate::ai::driver::signal::signal_request_interrupt();
        let prepared = prepare_mcp_initialization_from_path_interruptible(
            config_path.to_string_lossy().to_string(),
            None,
        )
        .await;

        assert!(prepared.is_none());

        crate::ai::driver::signal::clear_request_interrupt();
        let _ = std::fs::remove_file(config_path);
        if let Ok(mut guard) = GLOBAL_OS.lock() {
            *guard = None;
        }
    }

    /// Minimal MCP stdio server for tests. Discovery returns two tools named
    /// after `$1` in a deliberately unsorted order; `bravo` answers
    /// `prompts/list` with Method not found. Start markers go to `$2`. When
    /// `$3` names a peer, the server waits (bounded) for that peer to start and
    /// records whether it showed up, which is only possible when both connect
    /// concurrently.
    const FAKE_MCP_SERVER_SH: &str = r##"#!/bin/sh
label="$1"
markers="$2"
peer="$3"
: > "$markers/$label.started"
if [ -n "$peer" ]; then
  i=0
  while [ "$i" -lt 20 ]; do
    if [ -e "$markers/$peer.started" ]; then
      : > "$markers/$label.saw_$peer"
      break
    fi
    sleep 0.05
    i=$((i + 1))
  done
fi
while IFS= read -r line; do
  id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
  [ -n "$id" ] || continue
  case "$line" in
    *'"initialize"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{},"resources":{},"prompts":{}},"serverInfo":{"name":"fake","version":"0"}}}\n' "$id"
      ;;
    *'"tools/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"%s_zeta","description":"z","inputSchema":{"type":"object","properties":{}}},{"name":"%s_alpha","description":"a","inputSchema":{"type":"object","properties":{}}}]}}\n' "$id" "$label" "$label"
      ;;
    *'"resources/list"'*)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"resources":[]}}\n' "$id"
      ;;
    *'"prompts/list"'*)
      if [ "$label" = "bravo" ]; then
        printf '{"jsonrpc":"2.0","id":%s,"error":{"code":-32601,"message":"Method not found"}}\n' "$id"
      else
        printf '{"jsonrpc":"2.0","id":%s,"result":{"prompts":[{"name":"%s_prompt","description":"p"}]}}\n' "$id" "$label"
      fi
      ;;
  esac
done
"##;

    #[derive(Debug, PartialEq)]
    struct RegistrySummary {
        loaded: bool,
        counts: [usize; 4],
        failures: Vec<String>,
        servers: Vec<String>,
        tools: Vec<String>,
        resources: serde_json::Value,
        prompts: serde_json::Value,
    }

    fn summarize(prepared: &PreparedMcpInit) -> RegistrySummary {
        let report = &prepared.report;
        RegistrySummary {
            loaded: report.loaded,
            counts: [
                report.server_count,
                report.tool_count,
                report.resource_count,
                report.prompt_count,
            ],
            failures: report.failures.clone(),
            servers: prepared
                .client
                .servers
                .iter()
                .map(|(name, _)| name.clone())
                .collect(),
            tools: prepared
                .client
                .get_all_tools()
                .into_iter()
                .map(|tool| tool.function.name)
                .collect(),
            resources: serde_json::to_value(prepared.client.get_all_resources()).unwrap(),
            prompts: serde_json::to_value(prepared.client.get_all_prompts()).unwrap(),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn concurrent_mcp_preload_matches_serial_registry_and_failures() {
        use std::os::unix::fs::PermissionsExt;

        let _signal_guard = crate::ai::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());

        let dir = std::env::temp_dir().join(format!("mcp-parallel-{}", uuid::Uuid::new_v4()));
        let markers = dir.join("markers");
        std::fs::create_dir_all(&markers).unwrap();
        let script = dir.join("fake_mcp_server.sh");
        std::fs::write(&script, FAKE_MCP_SERVER_SH).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let script = script.to_string_lossy().to_string();
        let markers_path = markers.to_string_lossy().to_string();
        let config_path = dir.join("mcp.json");
        std::fs::write(
            &config_path,
            serde_json::json!({
                "mcpServers": {
                    // Key-sorted order is the connect order: alpha goes first.
                    "alpha": { "command": script.as_str(), "args": ["alpha", markers_path.as_str(), "bravo"] },
                    "bravo": { "command": script.as_str(), "args": ["bravo", markers_path.as_str(), ""] },
                    "charlie": { "command": "/bin/sleep", "disabled": true },
                    "delta": { "command": "/definitely/not/run", "args": ["--demo"] }
                }
            })
            .to_string(),
        )
        .unwrap();
        let config_path = config_path.to_string_lossy().to_string();

        // Production path: every server connects concurrently, so alpha is
        // still connecting when bravo starts.
        let concurrent = prepare_mcp_initialization_from_path(config_path.clone()).await;
        assert!(
            markers.join("alpha.saw_bravo").exists(),
            "alpha and bravo must connect concurrently"
        );

        // Reference: the same per-server connect driven serially and merged by
        // the same function. Serially, bravo only starts once alpha finished.
        std::fs::remove_dir_all(&markers).unwrap();
        std::fs::create_dir_all(&markers).unwrap();
        let entries: Vec<(String, McpServerConfig)> =
            crate::ai::mcp::load_mcp_config_from_file(&config_path)
                .unwrap()
                .into_iter()
                .collect();
        let mut serial_results = Vec::with_capacity(entries.len());
        for (name, cfg) in &entries {
            serial_results.push(connect_single_server_async(name.clone(), cfg.clone()).await);
        }
        let serial = assemble_prepared_mcp_init(
            new_mcp_init_report(config_path.clone()),
            entries.iter().cloned().collect(),
            &entries,
            serial_results,
        );
        assert!(
            !markers.join("alpha.saw_bravo").exists(),
            "the serial reference must not overlap"
        );

        // Literal expectations pin the registry the serial loop produced:
        // key-sorted servers, per-server tool order, failures in server order.
        let summary = summarize(&concurrent);
        assert!(summary.loaded);
        assert_eq!(summary.counts, [4, 4, 0, 1]);
        assert_eq!(summary.servers, ["alpha", "bravo"]);
        assert_eq!(
            summary.tools,
            [
                "mcp_alpha_alpha_zeta",
                "mcp_alpha_alpha_alpha",
                "mcp_bravo_bravo_zeta",
                "mcp_bravo_bravo_alpha",
            ]
        );
        assert_eq!(summary.failures.len(), 2);
        assert_eq!(summary.failures[0], "charlie: Server is disabled");
        assert!(
            summary.failures[1].starts_with("delta: Failed to start MCP server 'delta':"),
            "unexpected delta failure: {}",
            summary.failures[1]
        );

        assert_eq!(summarize(&concurrent), summarize(&serial));

        drop((concurrent, serial));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Connect and initialize a server, then discover its tools, resources, and prompts.
fn connect_single_server(
    name: &str,
    config: &McpServerConfig,
) -> Result<McpServerConnection, String> {
    if config.disabled {
        return Err("Server is disabled".to_string());
    }
    let mut conn = McpServerConnection::connect(name, config)?;

    // Use a dedicated request-ID counter.
    let next_id = std::sync::atomic::AtomicU64::new(1);

    initialize_server(&mut conn, &next_id)?;
    conn.tools = list_tools(&mut conn, &next_id)?;
    conn.resources = list_resources(&mut conn, &next_id)?;
    conn.prompts = list_prompts(&mut conn, &next_id)?;

    Ok(conn)
}

fn initialize_server(
    conn: &mut McpServerConnection,
    next_id: &std::sync::atomic::AtomicU64,
) -> Result<(), String> {
    use crate::ai::mcp::{send_notification_to_conn, send_request_to_conn};
    use serde_json::json;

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

    let id1 = next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    send_request_to_conn(conn, id1, "initialize", Some(params))
        .map_err(|failure| failure.message)?;

    // notifications/initialized is a notification (no id, no response
    // expected) and cannot be sent as a request.
    send_notification_to_conn(conn, "notifications/initialized", None)?;
    Ok(())
}

fn list_tools(
    conn: &mut McpServerConnection,
    next_id: &std::sync::atomic::AtomicU64,
) -> Result<Vec<McpTool>, String> {
    use crate::ai::mcp::{is_method_not_found, send_request_to_conn};
    let id = next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let result = match send_request_to_conn(conn, id, "tools/list", None) {
        Ok(v) => v,
        Err(failure) => {
            if is_method_not_found(&failure.message) {
                return Ok(Vec::new());
            }
            return Err(failure.message);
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

fn list_resources(
    conn: &mut McpServerConnection,
    next_id: &std::sync::atomic::AtomicU64,
) -> Result<Vec<McpResource>, String> {
    use crate::ai::mcp::{is_method_not_found, send_request_to_conn};
    let id = next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let result = match send_request_to_conn(conn, id, "resources/list", None) {
        Ok(v) => v,
        Err(failure) => {
            if is_method_not_found(&failure.message) {
                return Ok(Vec::new());
            }
            return Err(failure.message);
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

fn list_prompts(
    conn: &mut McpServerConnection,
    next_id: &std::sync::atomic::AtomicU64,
) -> Result<Vec<McpPrompt>, String> {
    use crate::ai::mcp::{is_method_not_found, send_request_to_conn};
    let id = next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let result = match send_request_to_conn(conn, id, "prompts/list", None) {
        Ok(v) => v,
        Err(failure) => {
            if is_method_not_found(&failure.message) {
                return Ok(Vec::new());
            }
            return Err(failure.message);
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

pub async fn drain_response(response: &mut reqwest::Response) -> Result<(), Box<dyn Error>> {
    while response.chunk().await?.is_some() {}
    Ok(())
}
