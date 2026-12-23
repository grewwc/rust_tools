# scripts/ AGENTS.md

Repo shell/Python scripts. Keep each script self-contained and documented in
its own header.

## postprocess_terminal.py

Display-only filter for the agent's terminal body text; rules live in the
script header (`scripts/postprocess_terminal.py`).

Runtime integration belongs to **Output post-processing is display-only** in
`src/bin/ai/AGENTS.md`. Keep the filter's rendered output consistent between live
turns and `/history last` replay.

## Eval session grouping

Every session launched by `agent_task_eval.py --run` belongs to the serve
session group named `abtest`. The harness reuses the existing group or creates
it once, then assigns each fresh session ID through
`POST /sessions/{id}/group` before launching the agent. There is no ungrouped
fallback or opt-out. Serve setup failure stops the run before creating run
artifacts or launching a model. Session assignment failure records
`infra_error`, stops subsequent attempts, and never launches that session's
agent.

`--serve-url` wins over `A_EVAL_SERVE_URL` / `A_SERVE_URL`; otherwise the
harness reads the live bind and TLS state from `serve.pid` under
`A_SERVE_STATE_DIR` or `~/.config/rust_tools`, then `ai.serve.bind`, defaulting
to `127.0.0.1:8080`. The bearer token comes from `A_EVAL_SERVE_TOKEN` /
`A_SERVE_TOKEN` or `ai.serve.token` in `CONFIGW_PATH` (default `~/.configW`).
TLS verification uses `A_EVAL_SERVE_CA_CERT` or `ai.serve.ca_cert`, falling back
to the live daemon's certificate chain. Never print the token, pass it in argv,
store it in artifacts, or inherit eval-token environment variables into agent
children. `--list`, `--dry-run`, `--selftest`, and `--compare` remain
offline and must not resolve or contact serve. The loopback-only regression
suite is `python3 scripts/test_eval_session_groups.py`.

## agent_task_eval.py

End-to-end coding-task regression suite. The frozen corpus lives in
`agent_task_cases/`; each case has
an exact `task.md`, initial `project/`, reference `solution/` overlay, and hidden
`grader/` copied into the workspace only after the agent exits.
`agent_task_cases/index.json` is the human-readable catalog; full metadata is
still owned by each `case.json`, and full-corpus loading checks the two agree.

- Use `--list`, `--selftest`, `--run`, and `--compare`; run artifacts and
  workspaces default to the gitignored `agent_task_runs/`. `--run` requires the
  mandatory `abtest` grouping described above; the other modes stay offline.
- Every run records `manifest.json`, `results.json`, and an explicit
  `conclusion.json` (`passed` / `failed` / `partial` / `incomplete`), plus
  agent/verification logs and each retained workspace. `incomplete` means the
  expected attempt count was not reached, not a completed task failure.
  `conclusion.json.scores[case_id]` gives passed/expected/recorded attempts,
  percent, and outcome for each case; `score_percent` is the run total.
- Every comparison is saved under the candidate run's `comparisons/` directory;
  `--report PATH` additionally writes a copy. Regression gates are opt-in via
  `--fail-on-regression` and `--require-candidate-pass`.
  A/B JSON has the same per-case indexing in `scores`, including baseline and
  candidate percentages and `delta_percent` (candidate minus baseline).
- `--selftest` requires every initial project to fail verification and its
  reference answer to pass. Add or change a case only with that check green.
- Comparisons require identical case fingerprints and matching repeat counts;
  differing model/agent/reasoning settings are warnings, not causal isolation.
- Graders are acceptance checks, not a security boundary against deliberate
  filesystem searches. Keep solutions and graders out of initial workspaces.

## cleanup_test_files.sh

One-off historical helper: it removes a hardcoded list of test sources/binaries
and moves `test_memory_feature.sh` into `scripts/`, under a hardcoded
`/Users/bytedance/rust_tools` path. None of those files exist at the repo root
today, so the move fails under `set -e`.

## test_memory_feature.sh

Opt-in smoke script for memory / knowledge-base retrieval: runs `cargo check
--bin a`, then exercises save/recent/search via the `/memory` CLI command
(stale — the runtime command is now `/memo`) and prints retrieval config hints.
It hardcodes `cd /Users/bytedance/rust_tools`, and its header documents no usage.
