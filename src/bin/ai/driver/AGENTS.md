# Driver Guide

## Scope

Applies to `src/bin/ai/driver/**` and nearby driver glue. The driver owns prompt
assembly, turn orchestration, scheduling, session/runtime context, agent and MCP
routing, commands, observation, and terminal output.

## Key invariants

1. **Prompt assembly is explicit.** Don't duplicate instructions across system prompts/catalogs/skill prompts/reminders. Trust-boundary block is injected once by `build_system_prompt` in `skill_runtime.rs`. Keep earlier request bytes stable: scoped instructions and session guidance stay resident (prompt residency, dropped by history truncation) and are replaced in place — only a paused mutation's documents may evict resident ones from the budget; the per-turn reminder is recorded on the persisted user message and replayed byte-identically. Turn-start skill pointers are snapshots: the current `<skill_instructions>` section owns the effective set after activation changes, including for older persisted pointers, and this turn-start skill-pointer rule is not overridden by skill or agent text. Known exceptions: image digest substitution, text-attachment materialization, and edited instruction files. A lower process cost never justifies dropping the inspection and repeated verification that high-risk cases need.
2. **Progress sampling.** Sample progress from the pre-compression current tool-round snapshot, not compressed `messages`.
3. **Retry & streaming are contracts.** Retry only on classified transport/provider/context-window failures. Event ordering and final-response semantics are stable; terminal previews are not persisted truth.
4. **Skill runtime isolation.** Manifests determine visible tools, MCP allowlists, prompt overlays, and inheritance. Keep default `core` visibility and explicit pinning aligned with `tools/registry/`. Multi-skill: ordered active set, union tools/MCP, most-restrictive `disable_*` wins. `/use <backend>` couples the backend with a sticky mode skill in `App::session_default_skills`; `/skills pin|unpin` maintains the same persisted session-default floor, and explicit per-turn selections add to it. Only `/reset` removes the mode skill and leaves the `/use` mode.
5. **Subagent recovery.** Restore unintegrated evidence after rebuild; timeouts
   publish bounded last-phase recovery and incremental checkpoints. Retention
   follows **History is truth** in `src/bin/ai/AGENTS.md`; the Tools guide owns
   task scoping, ledger, depth, and timeout mechanisms.
6. **Code-grounding reads stay serial.** Don't batch `read_file` in driver/system-prompt path; use each result to refine the next lookup.
7. **Tool-result projection.** Project oversized output as self-describing stubs
   and apply the same cap during context rebuild. Retention follows **History is
   truth** in `src/bin/ai/AGENTS.md`. `evidence_status.rs` marks provably historical
   or stale results only in model-visible content; guidance lives in
   `system_prompts/tool_result_evidence.md`.
8. **Runtime environment is prompt context.** Base prompt includes OS/arch/shell/`effective_cwd`; keep cwd distinct from project root. Foreground owns the terminal — background subagents publish via task IPC only, never write live ANSI to stdout/stderr (one compact status line at scheduler safe points is allowed).
9. **Interactive handoffs are explicit, one-shot.** `request_user_input` records the active skill set for exactly the next normal turn; in non-skill turns the tool call is the explicit ask and the turn simply ends with the question. The continuation is honored only when no explicit pin, scheduler resume, or session-default promotion applies: `prepare_skill_for_turn` in `skill_runtime.rs` discards `pending_skill_continuation` whenever forced skills are non-empty (explicit pins, or session defaults promoted when no pin/resume is present), so skills selected during the turn can be lost there; scheduler wakeups instead restore the pre-suspension set from `resume_skill_names`.
10. **Persist the actual response model.** Auto fallback doesn't rewrite `app.current_model`; projection/provenance use the model that produced each response. Provenance is per message and never inferred: `Message` carries no model (`source_model` travels beside it), overflow archives persist bodies only, so expanded messages report unknown instead of inheriting the stub's model, and `/history` labels assistant rows only.
11. **Mutation preflight.** Load target-scoped instructions root-to-deep before
    first write and prioritize paused mutation over observed targets. Target
    instruction discovery is limited to the project scope and session `--add-dir` roots by
    `load_scoped_project_instruction_docs_for_targets` and its downstream loader
    `load_scoped_project_instruction_docs_for_target_tiers_from`
    (`src/bin/ai/agents.rs`);
    write authorization is owned by `configured_write_roots`
    (`src/bin/ai/tools/storage/file_store.rs`). Writable roots and the
    `AGENT_COMMAND_ENV` origin marker in `src/bin/ai/write_roots.rs` are guardrails,
    not a security boundary: models with command execution can bypass the marker
    and write outside these roots. User-only grant expansion is not an implemented
    security guarantee. Keep preflight grace separate from
    tool/kernel quotas. Reasoning control needs a parsed control channel; redirect
    notes never quote user content. Pure mode deliberately skips scoped-instruction
    injection and reports nothing missing: `build_skill_turn_guard` seeds resident
    scoped-instruction dirs only outside pure mode, and the guard's
    `push_scoped_project_instructions` returns "nothing missing" in pure mode
    without consulting `scoped_project_instructions_missing`.
12. **Final-response gates.** Quality gates share one bounded reopen; the
    unsettled-plan gate has an independent bounded reopen and binds only a
    plan written this turn (or resume/goal-mode turns); older plans project as
    non-binding carried context. Settled plans allow final answers directly. Gates
    key on gate-specific evidence: the completion gate consults only the tool record
    (the final's wording is never classified), while the citation gate evaluates the
    citations in the final text. Consequential claims state their basis and scope where they
    stand, limitations sit next to the claim they limit, and a claim backed by
    only part of a set describes that part. Simple common-knowledge answers
    stay plain, with no added citations, qualifiers, or steps.
    - **Completion.** After a provable `apply_patch`/`write_file` mutation, tool
      records alone decide: command intent and temp-only effects do not count as
      mutations. Plan bookkeeping is not post-mutation activity; without observed
      follow-up work the gate reopens once, then warns.
      Command-level changes are intent classification and never trigger the gate;
      non-mutation action promises have no gate of their own.
    - **Citation.** Reopen once for locally provably bad `path:line` citations;
      for relative paths, one base that proves the line absent flags the citation
      even when other base-dir verdicts stay unknown (`unvalidated_final_response_citations_with_bases`
      in `final_citations.rs`). A second invalid final receives an unverified-citation warning.
13. **Scheduler is event-driven.** Foreground wakes via scheduler notifier (completion, shutdown, deadlines, `task_wait` budget) — no polling sleeps, except a recurring one-second wake while background subagents are in flight to refresh elapsed/last-activity status (`SchedulerClock::wait` in `mod.rs`). Progress events are display-only (`notify_scheduler` for status line, never `wake_process`).
14. **Terminal & offloading.** Withhold `Completed` bodies until final gates accept;
    previews are display-only. Before requests, reclaim eligible old tool evidence
    from transient context within bounded limits, preserving recent, protected,
    and task-integration evidence under the AI guide's **History is truth** contract.
    Runtime evidence, not model claims, controls limits. `request_user_input`
    metadata is the sole ask protocol.
15. **Side-note listener lifetime.** The Ctrl+G side-note listener stays alive whenever the driver is not reading stdin: the whole turn AND the subagent wait window (foreground parked after `task_wait` PARKED, or background subagents still in flight). Exactly one listener / one stdin lease exists at a time: run_turn's turn-scoped guard during a turn, run_loop's wait-window guard (`spawn_wait_window_side_note_input`) during a wait, none while the input box is open. The wait-window guard is created once per wait window, lives across the whole scheduler wait, and is dropped before the next turn or input box, restoring termios. Each spawn binds the current session's history file, so respawn with fresh values after session switches.
    An unsubmitted composer draft survives that swap: the listener stores it per session and the next spawn for the same session reopens the composer with it, so output resuming after a subagent wait cannot drop a note the user was still typing.
