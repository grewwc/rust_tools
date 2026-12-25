# Serve Guide

## Scope

Applies to `src/bin/ai/serve/**`. Process supervision (`--serve-start`,
`--serve-stop`, `--serve-restart`, `--serve-status`) lives in `ctl.rs`; the
HTTP/SSE surface lives in `mod.rs`.

## Key invariants

1. **The daemon runs a frozen copy.** `start_daemon` re-execs
   `<state-dir>/run/a-<content-hash>` produced by `freeze_daemon_exe` (`ctl.rs`),
   never the install path. Installing a new `bin/a` does not change a running
   daemon — only a restart re-freezes. That freeze covers the binary, not the
   served page: `page_path` (`info.rs`) resolves `app.html` from the build
   checkout (`CARGO_MANIFEST_DIR` path baked at compile time, or
   `A_SERVE_APP_HTML`), and `stamped_page` stats it on every request and
   re-reads it only when the path, modification time, or length changed, falling
   back to the embedded `include_str!` copy when that read fails. While the
   file is readable, a front-end edit needs only a page reload; the embedded
   fallback changes only with a rebuild and restart.
2. **Deferred restart.** Never stop the daemon while it carries the current
   turn's SSE reply: `restart_daemon` and `schedule_restart_after_turn` (`ctl.rs`)
   defer in-turn requests until the owning turn exits, bound the wait with
   `DEFERRED_RESTART_WAIT`, and skip abandoned or superseded requests. Turn-free
   requests use the immediate path. A successful in-turn command confirms
   scheduling only; verify the restart in a later turn.
3. **Model turns are child processes.** The `/dirs add|ls|del` family (with
   `/add-dir <DIR>` as an add alias) is intercepted in the daemon;
   session grants live in `SessionServeConfig` and cwd/grants are read under the
   session lock before forwarding roots to a child. `run_one_shot_turn` (`mod.rs`)
   spawns model turns, so under the release build (`panic = "abort"` in
   `Cargo.toml`) a panicking tool aborts the turn child and every tool result in
   it, while the daemon survives; in unwind builds `run_tool_guarded`
   (`tools/registry/common.rs`) converts the panic into an ordinary tool error
   instead. Tool implementations must turn panics into ordinary tool errors.
   Read-only cwd commands answer without waiting for a turn to exit. The
   browser and serve-chat use `subagent_backends` from `server_info` (`info.rs`)
   and request the selected backend's catalog with `GET /subagent-models?backend=…`.
   `SessionServeConfig` stores external worker models
   by backend, keeps a separate kernel model, and reads legacy `subagent_model`
   values as TraeCLI preferences. `/subagent` picks the worker backend and model.
   `/use` also enables the sticky agent-team skill.
   The browser saves Team selections with `POST /sessions/{id}/config`, sends
   typed `/use`, `/subagent`, and `/proxy` through the session turn stream, and
   reloads session config when the stream finishes.
   A proxy child runs its explicit submission first, then resumes the same CLI
   thread for foreground side notes queued through serve. Terminal notes
   stay with the local native turn, and room mail waits for a native turn.
   Foreground proxy threads use `danger-full-access` so commands can
   use the host user's filesystem permissions, including the serve state
   directory and additional workspace directories by path. The backend process
   inherits the turn environment and uses the host user's existing login
   configuration. It also receives the native user-only directory grant marker.
   Serve launches Codex directly from the daemon's `PATH` or `CODEX_BIN`. For
   a shell alias, use an executable wrapper or symlink on `PATH`, or point
   `CODEX_BIN` at the executable.
   Fresh proxy launches forward additional native writable roots with `--add-dir`.
   Each backend owns its tool approval policy.
   `restore_serve_mode` (`driver/proxy.rs`) reads the current session's proxy
   record and exits the mode if the working directory or inherited backend
   changed. It clears an incompatible thread ID or sandbox so the next relay
   starts a new thread and preserves the displayed transcript.
   The driver holds the native work and turn leases during proxy routing and
   transcript writes, so a restarted daemon can adopt a surviving child.
   `post_turn_sse` (`mod.rs`) rejects new submissions while that session has
   an adopted child. The reaper releases the entry, and Stop uses its original PID.
   `submit` (`driver/proxy.rs`) commits the input and each assistant reply to
   canonical history with ordered display previews on the reply row, including
   activity-only replies. A successful side-note resume commits the user row,
   stable delivery ID, reply and activity in one transaction before publishing
   buffered output. Queue acknowledgement follows that commit, and a surviving
   queue entry with a committed ID is removed without another resume.
   Native context and auto-title inputs exclude these rows because the backend owns
   the thread. A rewind that removes a proxy row clears the resume ID in the
   same history transaction. `proxy_transcript_events` (`history.rs`) sends
   persisted answers, activity and side notes in order, including when the live
   FIFO is absent. Each preview has a UTF-16 offset in the stored reply text.
   `renderStoredProxyActivity` (`app.html`) uses those offsets in history and
   when recovering missing frames, and shows failed command and tool counts.
   Rows without offsets show activity before the reply.
   Proxy prose and preview frames carry the canonical input ID, and previews
   also carry a step index. The stored reply keeps the input ID so mounted
   history can take over even when the input is outside the history window. `ExecTrace`
   (`tools/task_tools/traecli/proxy.rs`) bounds previews by count and encoded
   size and emits one omission marker. A reply that would exceed the replay
   budget with its activity carries a history reference for the activity.
   For SSE children that recovery is authoritative, so proxy transcript rows
   are not also printed to stdout. Plain turn children use stdout.
   Native serve children publish the `input_committed` live frame after the
   turn's first real user row is persisted (`driver/turn_runtime/persistence.rs`);
   `ServeTurnMetadata::decorate_input_event` (`history.rs`) attaches that row's
   canonical `user_message` identity so the browser replaces its optimistic
   prompt before the model produces output. Terminal rendering in `chat.rs`
   keeps this frame and `proxy_backend` invisible.
4. **Health follows the TLS setting.** `serve_url` (`ctl.rs`) prefixes `https://`
   when a certificate is configured and `http://` otherwise, and `--serve-status`
   prints that URL as `bind=`. Probe `<bind>/healthz` with the same scheme;
   plain HTTP against a TLS port fails.
5. **The APK download is a compile-time embed.** `serve_android_apk` in
   `info.rs` serves `include_bytes!` of `android/a-serve/dist/a-serve.apk`, and
   the download name comes from `ANDROID_APK_VERSION`, which a test keeps equal
   to the gradle `versionName`. Copying a new APK into `dist/` does not change
   a built `bin/a`: bump both version strings, copy, then rebuild and restart
   the daemon. Verify by hashing the download and `dist/a-serve.apk`; equal
   hashes prove the served bytes, not just the filename.
6. **A restart preserves the daemon cwd.** Sessions without a `/cd` entry use
   the cwd their terminal last persisted in session history, otherwise the
   daemon's own working directory (`session_cwd.rs`), so inheriting the
   `--serve-restart` caller's cwd would move every daemon-default session.
   `start_daemon` launches the frozen copy with `daemon_start_cwd(previous)`:
   `serve.pid` records `cwd` and a restart replays it. On Linux,
   `running_daemon_cwd` (`ctl.rs`) recovers an unrecorded cwd before the stop
   only if the process is still executing a frozen copy from this state's run
   directory. If that identity cannot be verified, or the cwd is missing or
   relative, restart uses the caller's cwd.
7. **Evaluation sessions belong to `abtest`.** The `agent_task_eval.py`
   coding-task harness reuses or creates that group and assigns every fresh session
   through `POST /sessions/{id}/group` before launching its agent. This endpoint
   intentionally accepts a syntactically valid session ID whose history does
   not exist yet; do not add a session-existence requirement. Group assignment
   is persisted in the organization sidecar so it survives the later first
   history write.

## Front-end test contract

`app.html` is the client; the `app_*.test.cjs` files beside it pin its CSS
contracts (including hashed bytes of the shared token blocks and desktop
media query), the vm slices they evaluate, and rendered behavior. Any change to
markup, a token block, a CSS rule, or script structure updates every owning test
in the same change: a stale pin or a slice that no longer carries a needed
definition is a test failure, not acceptable drift. Shared token edits reach
several files at once, so run the touched files directly
(`node --test src/bin/ai/serve/<name>.test.cjs`) and rerun the whole
`src/bin/ai/serve/*.test.cjs` set before claiming the change is done. When a
pin is deliberately replaced, state the new contract in the test; never delete,
skip, or weaken an assertion to make a run green — fix the harness slice or the
product rule instead.

## Restart verification

After a deferred restart, inspect the serve log and `a --serve-status` for the
new pid/uptime in a later turn, then confirm the intended frozen executable.
On Linux hash `/proc/<pid>/exe`; on macOS compare the frozen-copy name under
`<state-dir>/run/a-<content-hash>`. `report_status`, `file_hash`, and `freeze_copy`
(`ctl.rs`) own status reporting and frozen-copy identity; the installed `bin/a`
alone does not prove which daemon is running.
