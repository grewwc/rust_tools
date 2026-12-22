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

- The bundled corpus has 53 cases (45 single-turn, 7 two-turn, and 1
  three-turn) and takes 62 agent turns per round. Each case also carries a
  `difficulty` tier (`easy` / `medium` / `hard` / `very_hard` /
  `extremely_hard`) for stratifying the corpus.
- `--selftest` / `--score` / `--dry-run` / `--compare` are offline (no model
  calls). `--record` uses one agent turn per prompt, and `--repeat N` runs
  every case N times. `--dry-run` prints the total agent turns for the selection.
- A run is **contaminated** if arguments of a tool call with a successful or
  unknown outcome contain a bait path in repo-relative or absolute form or
  as a directory-qualified suffix. In tool results and the final answer,
  contamination means a quoted scoring key followed by `:` and a literal
  value, a quoted scoring key assigned a value with `=`, or a quoted
  `"id": "<case-id>"` pair for a known case. These content checks cover
  JSON-escaped text.
  Contaminated runs are excluded from measurement. A nonzero agent exit code
  marks a run **incomplete** and excludes it too. An empty transcript with
  exit 0 is scored.
- `--record` warns when Git reports bait-set changes and records the selected
  case file's fingerprint, Git status, and bait-set dirty flag in the manifest.
- `process_expectations` bounds and the `process` metrics are directional
  cost signals: they warn and never count as violations. `process-simple-edit`
  creates the gitignored `.tmp_prompt_eval_handoff_notes.md` in the worktree it
  runs in.
- `fixture_cleanup` lists the `.tmp*` scratch paths a case owns. `--record`
  removes each before the case's first turn and after its final turn (also on
  timeout or early failure), so every run starts from a fresh fixture and a
  rerun cannot find the previous run's file. The guard is narrow on purpose —
  repo-relative `.tmp*` paths only; absolute paths, `..`, symlinks and
  directories are refused — so it is fixture cleanup, not general deletion.

### Prompt A/B

The fixed baseline identity, run protocol, quality gate, and artifact format
live in [prompt_eval_baseline.md](prompt_eval_baseline.md). A run that does not
satisfy that standard is a smoke run, not a baseline.

`--record --variant NAME` labels a run (default `current`); the label is
provenance, not causal isolation, so record each side in its own worktree at
the commit that carries its prompts.

1. Baseline: `python3 scripts/prompt_eval.py --record --variant baseline`
2. Candidate: `python3 scripts/prompt_eval.py --record --variant candidate`
3. Score both: `python3 scripts/prompt_eval.py --score <run-dir>` using the
   directory printed by each `--record` invocation.
4. Compare: `python3 scripts/prompt_eval.py --compare <baseline-dir>
   <candidate-dir>`; add `--fail-on-process-regression` to exit 3 when a
   process metric's mean grows beyond both its absolute and relative slack
   (PROCESS REGRESSION RULE in the script header).
5. Gate first with `--score <run-dir> --fail-on-violation --fail-on-contamination`.
   Require zero hard violations and zero contaminated runs before reading process
   deltas. Settle REVIEW items by reading transcripts.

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
