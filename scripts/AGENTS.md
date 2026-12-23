# scripts/ AGENTS.md

Repo shell/Python scripts. Keep each script self-contained and documented in
its own header.

## postprocess_terminal.py

Display-only filter for the agent's terminal body text; rules live in the
script header (`scripts/postprocess_terminal.py`).

Runtime integration belongs to **Output post-processing is display-only** in
`src/bin/ai/AGENTS.md`. Keep the filter's rendered output consistent between live
turns and `/history last` replay.

## prompt_eval.py

Opt-in prompt-behaviour harness for the `a` agent; rules live in the script
header (`scripts/prompt_eval.py`). Bait set:
`scripts/prompt_eval_cases.jsonl`; recorded runs: `scripts/prompt_eval_runs/`.

- The bundled corpus mixes single- and multi-turn cases; each case carries a
  `difficulty` tier (`easy` / `medium` / `hard` / `very_hard` /
  `extremely_hard`) for stratifying the corpus.
- `--selftest` / `--score` / `--dry-run` / `--compare` are offline (no model
  calls); `--record` spends one agent turn per prompt and `--repeat N` runs
  every case N times.
- A run is **contaminated** or **incomplete** as defined in the header's run
  quality section; both are excluded from measurement. An empty transcript with
  exit 0 is scored.
- `--record` warns when Git reports bait-set changes and records the selected
  case file's fingerprint, Git status, and bait-set dirty flag in the manifest.
- `process_expectations` bounds and the `process` metrics are directional
  cost signals: they warn and never count as violations. `process-simple-edit`
  creates the gitignored `.tmp_prompt_eval_handoff_notes.md` in the worktree it
  runs in.
- `fixture_cleanup` lists the repo-relative `.tmp*` scratch paths a case owns;
  `--record` removes each before the first turn and after the final turn (also
  on timeout or early failure). The guard refuses absolute paths, `..`, symlinks
  and directories: fixture cleanup, not general deletion.

### Prompt A/B

The fixed baseline identity, run protocol, quality gate, and artifact format
live in [prompt_eval_baseline.md](prompt_eval_baseline.md). A run that does not
satisfy that standard is a smoke run, not a baseline.

`--record --variant NAME` labels a run (default `current`); the label is
provenance, not causal isolation.

Record, score, compare, and gate each side with the commands in the baseline
document's run protocol; gate on zero hard violations and zero contaminated runs
before reading process deltas.

Process deltas are directional: never claim significance from one repeat — use
`--repeat` and read the aggregate medians. A lower tool count is not an
improvement when a case stopped inspecting or verifying.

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
