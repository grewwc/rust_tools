# MCP Guide

## Scope

Host-side contracts for `src/bin/ai/mcp/**`: live connections, request correlation, discovery, restart. Stdio contracts: `crates/mcp_stdio/AGENTS.md`.

## Key invariants

1. **Transport model.** Servers are stdio subprocesses, Streamable HTTP (`type: "http"` or bare `url`), or legacy HTTP+SSE (`type: "sse"`). `mcp/connection.rs` owns the transport enum; request/notify must go through it so HTTP and stdio share correlation, timeout, and restart behavior.
2. **Routing vs execution.** `routing_snapshot()` is metadata for discovery/routing; real tool execution must use the live shared client/connection set.
3. **Initialized notification.** `notifications/initialized` is a JSON-RPC notification (no `id`, no response): send it with `send_notification_to_conn`, never `send_request_to_conn`.
4. **Response matching.** `send_request_to_conn` must ignore responses with missing or `null` ids; spurious initialized acknowledgments otherwise consume the next request's response slot.
5. **Timeouts are behavior.** Request timeouts and restart logic can interrupt long-running flows; treat changes as user-visible. `is_transport_error`, `is_protocol_desync_error`, and `is_user_interrupt_error` (`mcp/client.rs`) own restart classification; the stdio guide references them.
6. **Lazy MCP schemas.** Per-turn schemas include MCP tools only with an explicit `mcp_servers` allowlist; otherwise expose the hidden MCP catalog and load tools via `enable_tools`.
7. **Name consistency.** Prompt hints, hidden catalogs, and enablement behavior must match the real configured MCP tool names.
8. **The request deadline covers trickling data.** Check the deadline every loop iteration, not only when the fd is idle, so trickling writes cannot hold the caller past `request_timeout_ms`.
9. **One malformed server config does not disable the rest.** Skip a malformed `mcpServers` entry with a warning; never take down other servers.
10. **A restart invalidates the cached schemas.** Rebuild the tool/resource/prompt cache only when a restart completes, including re-discovery (`restart_connection` in `mcp/client.rs`); failure leaves pre-restart schemas. Rebuild outside the per-server lock (outer → inner).
11. **Streamable HTTP session state.** Capture `Mcp-Session-Id`, replay it on every POST, and send `MCP-Protocol-Version` after initialize; 404 means the session is gone and restart is required.
12. **Legacy SSE is a long-lived GET.** Wait for the `endpoint` event before posting `initialize`; responses arrive on the GET stream, and the stream reader runs on its own thread, so shutdown is best-effort and must not block tool execution.
