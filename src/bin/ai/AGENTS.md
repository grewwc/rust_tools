# AI Module Guide

## Scope

Runtime-wide contracts for `src/bin/ai/**`.

## Session inspection & sessionid debugging

Sessions are the persistence unit; IDs are opaque names, not necessarily UUIDs, and layout is independent of cwd. Inspect read-only via `session` tools (`session_list` / `session_read` / `session_search`, loaded with `enable_tools`), exact runtime-listed archive/overflow paths, or read-only shell reads over the store. `execute_command` therefore reaches another session's `.assets` files and database; mutating commands stay under the writable-root policy, and `/sessions` owns lifecycle. `history.sessions/` at repo root is gitignored test data, not the store. Capability-first: a session-id question starts with `session` tools; use shell reads when they lack the data. A top-level turn referencing a UUID-shaped session id auto-loads `session` tools (`session_id_referenced` in `driver/skill_runtime.rs`); vaguer references get guidance only. Session guidance follows the driver's prompt-residency contract.

## Runtime-wide invariants

1. **Configuration & tests (`a` only).** Config keys go in `AiConfig` (`config_schema.rs`); serial tests use `test_support::ENV_LOCK` (`mod.rs`); not for standalone crates.
2. **Driver owns the turn.** Prompt assembly, model calls, tool loops, history mutation, and final response flow through `driver/`; no ad-hoc side effects.
3. **Provider/request boundary.** Routing/normalization in `request/`; wire differences in `provider/` adapter hooks. `ApiProvider` is the adapter axis (`provider/AGENTS.md`).
4. **Tool contracts.** Names/schemas/display/history policy are registry-driven; visibility and naming rules are in `tools/AGENTS.md` and `mcp/AGENTS.md`.
5. **Path/session authority.** `runtime_ctx::effective_cwd()` is the working-directory authority for user paths (tools and sub-agents); runtime helpers manage session/temp state.
6. **History is truth.** Canonical `turn_messages` differ from the rebuildable context projection. Only explicit user lifecycle operations and automatic deduplication of repeated waiting notes (`coalesce_repeated_wait_wake_notes` in `history/blob.rs`) may truncate canonical history; compression, pruning, and offloading change only the projection. Archive truth-bearing reads, commands, or task evidence durably before replacing them with overflow/file pointers; retain raw messages if the archive commit fails. Persist delivered subagent results before IPC cleanup; a failed memory merge preserves only the private memory file. Task evidence is prunable only when the durable ledger proves every named task integrated via `task_integrate` or automatic Team/Graph integration (`integrate_collected_task` in `tools/task_tools/agent_team.rs`); reads preserve integration state.
7. **Derived-context provenance.** Runtime policy notes may map to `system`; model-authored self-notes/checkpoints stay `assistant`-derived and unverified. Never promote prior assistant wording into system fact; project via user/assistant handoff pairs only.
8. **Synthetic user messages.** Runtime-injected `role=="user"` messages (subagent handoff, image followup, etc.) must use `history::runtime_synthetic_user_message` and be detected via `history::is_runtime_synthetic_user_message`/`last_real_user_index` — never bare `rposition(role=="user")`. Clear the origin sidecar in `request/normalize` before provider serialization. `reasoning_content` on user/internal-note messages is runtime metadata (origin, request reminder, fold provenance): check `history::has_runtime_message_metadata` before treating it as model reasoning.
9. **Compression purity.** Speculative fold/summary candidates stay pure until selected; persist evidence only for accepted candidates. Summary increments bind removed projection bytes in `summary-sources/`; prior summaries never become fresh summarizer input. Older overflow records are archived verbatim with one archive-pointer note (`[archive-pointer-v2]` in `history/compress/persisted.rs`); repeated summaries and identical pointers coalesce. Binding is a recovery locator, not claim verification. Bump the projection fingerprint when persisted projection semantics change.
10. **Model-visible wording is English.** Base prompt / gate notes / injected notes use one English system; keep Chinese only in keyword-match lists and terminal text.
11. **Output post-processing is display-only.** `ai.output.postprocess_command` is a best-effort final-body filter before rendering; failures show the original. History retention follows **History is truth**; script behavior is in `scripts/AGENTS.md`.
12. **Registry-driven tests.** Discover `models/*.json` entries via `model_names::all()` and assert properties, never volatile identifiers. Select fixtures by required metadata (thinking channel, tier, protocol).
13. **Serve-chat parity.** Serve children have no terminal: route confirmations through `serve_confirm`, never read the local TTY. Browser text input arrives as `input_request` events (`serve/app.html`), while terminal serve-chat handles `confirm_request` only; fail closed without a channel. Keep `serve_confirm.rs`, `serve/chat.rs`, and `serve/app.html` synchronized.

## Scoped guides
- [Driver](driver/AGENTS.md) · [Tools](tools/AGENTS.md) · [MCP](mcp/AGENTS.md) · [Provider](provider/AGENTS.md) · [Knowledge](knowledge/AGENTS.md) · [Serve](serve/AGENTS.md)
