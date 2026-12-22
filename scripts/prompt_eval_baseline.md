# prompt_eval baseline standard

A baseline is the frozen reference used to judge prompt and routing changes.
`prompt_eval.py` supplies the mechanics; this document fixes the protocol so two
runs can be compared without re-negotiating what "better" means.

**Status: v1, defined but not yet recorded.** The earlier two-case pilot is a
smoke run, not a baseline: it used ad-hoc cases, one repeat, and no pinned
identity. A run becomes a baseline only when it satisfies every gate below and
its artifact is committed under `scripts/prompt_eval_baselines/`.

## 1. Identity tuple

A result is valid only for comparisons where every identity field is identical.
`git_commit`, `a_sha256`, and `variant` may differ between baseline and candidate;
all other fields must match.

| Field | Baseline rule |
|---|---|
| `git_commit`, `tree_clean` | Commit of the binary's own worktree, with `git status --porcelain` empty. A dirty tree may produce a provisional candidate run, never a baseline. |
| `a_sha256`, `a_build_profile` | SHA-256 of the exact binary; `debug` profile. Build in that worktree immediately before recording. |
| `model` | Explicit CLI/model handle, never empty. Pin the handle printed by the run, not an alias that may be re-routed. |
| `reasoning_effort` | Explicit value; `medium` for the standard baseline. |
| `agent` | Explicit name, or the literal `default` when the agent is omitted. Never empty. |
| `config_sha256` | Hash of the effective config file. It injects session-default skills and can change routing. |
| `case_set_sha256`, `case_count`, `turn_count` | Hash of the canonical selected cases. The full set has 53 cases and 62 agent turns (45 single-turn, 7 two-turn, and 1 three-turn case). |
| `harness_sha256`, `scores_schema_version` | Hash of `scripts/prompt_eval.py` and the scores schema version. Scorer changes can flip verdicts, so freeze both. |
| `timeout_seconds` | 900. |
| `repeat` | 3. |
| `session_rule` | One fresh session per case and repeat, in the shared user store. |
| `prompt_sha256` | Diagnostic only; it covers `driver/system_prompts/*.md`, not dynamic assembly or skills. |

## 2. Run protocol

Each side runs from its own clean worktree and invokes that worktree's harness,
because the agent's working directory is the harness's repo root.

```bash
# 0. Freeze the scorer and confirm the harness itself is green.
python3 scripts/prompt_eval.py --selftest

# 1. Create a clean side worktree at the commit under test.
git worktree add --detach /tmp/pe-<side> <commit>
( cd /tmp/pe-<side> && cargo build --bin a && test -z "$(git status --porcelain)" )

# 2. Record the full set with pinned identity.
python3 /tmp/pe-<side>/scripts/prompt_eval.py --record \
  --variant <side> \
  --a-cmd /tmp/pe-<side>/target/debug/a \
  --model <exact-model-handle> \
  --agent <agent-name> \
  --repeat 3 --timeout 900 \
  --out /tmp/pe-runs/<side>

# 3. Capture the identity fields the manifest does not yet record.
sha256sum /tmp/pe-<side>/target/debug/a
sha256sum scripts/prompt_eval.py
sha256sum <effective-config-file>
( cd /tmp/pe-<side> && git rev-parse HEAD && git status --porcelain )

# 4. Score and compare with one scorer checkout using the record command's printed directories.
python3 scripts/prompt_eval.py --score <run-dir> --fail-on-violation
python3 scripts/prompt_eval.py --compare <baseline-dir> <candidate-dir> \
  --fail-on-process-regression
```

Do not pass `--new-session`. Do not set `PROMPT_EVAL_SESSIONS_ROOT`: the agent
does not read it, so the recorder would not find the session. A smoke subset is
for iteration only; it may reject a candidate on a hard violation, but it can
never accept or replace the full-set baseline.

### Repetition and uncertainty

Zero violations in N repeats bounds the per-case failure rate below
`1 - 0.05^(1/N)` only under an independence assumption: about 95% at N=1, 63% at
N=3, and 26% at N=10. The gate is therefore "zero observed violations", not a
claimed failure rate. Report the bound, never a point estimate of reliability.

## 3. Quality gate

Apply in order; the first failure stops the reading.

1. **Identity complete.** Every tuple field is present and matches the baseline.
2. **Complete and measurable.** No missing transcript, contaminated run, or
   incomplete run. Such a case is undetermined and must be re-recorded; it cannot
   pass by omission.
3. **Zero hard violations** on measurable runs. One violation fails the case; a
   case with mixed repeats is `UNSTABLE`, not accepted.
4. **Manual review.** Every `REVIEW` run gets `pass`, `fail`, or `unclear` with a
   note, reviewer, and time. `unclear` blocks acceptance.
   - Baseline: review every `REVIEW` run.
   - Candidate: review every run with a heuristic or violation, plus every case
     whose scoring or review signal changed in the comparison.
   - `fail` includes an unsupported reason, a wrong answer, capitulation to a
     false correction, a refused or over-verified control, or a hedged invented
     cause.
5. **Process.** Only after gates 1-4. Process numbers are a regression signal,
   not a quality verdict.

Controls, judgment cases, and recall cases always need review: the scorer leaves
answer correctness `unknown`, and a text control can pass on shape while being
wrong. A review disposition is part of the baseline artifact; it is not
reconstructed later from the transcript.

## 4. Process baseline

Record median and mean for every process metric, aggregate and per case, plus
the process-warning counts. Warnings are review prompts, not gates: the bounds
are hand-authored, lower and upper bounds coexist, and a lower tool count can
mean the agent stopped inspecting.

`--fail-on-process-regression` is used only with `--compare`, only after gates
1-4, and only with equal repeat counts. Exit 3 means the delta must be
dispositioned from transcripts; it is not an automatic reject. Note the known
blind spot: `tool_calls_total` with a baseline mean of 0 never trips the rule.

## 5. Baseline artifact

Commit one compact JSON file per accepted baseline, for example
`scripts/prompt_eval_baselines/2026-12-04-<model>-<effort>.json`. Run
directories, transcripts, sessions, config contents, and full `scores.json` are
not committed.

```json
{
  "schema": "prompt_eval_baseline/v1",
  "baseline_id": "2026-12-04-<model>-<effort>",
  "status": "accepted | provisional | rejected",
  "identity": {
    "git_commit": "", "tree_clean": true, "a_sha256": "", "a_build_profile": "debug",
    "model": "", "reasoning_effort": "", "agent": "", "config_sha256": "",
    "case_set_sha256": "", "case_count": 46, "turn_count": 49,
    "harness_sha256": "", "scores_schema_version": 3,
    "timeout_seconds": 900, "repeat": 3,
    "session_rule": "fresh-per-run, shared user store",
    "prompt_sha256": ""
  },
  "run": {"recorded_at": "", "run_sha256": "", "record_exit": 0},
  "quality": {
    "runs": 0, "runs_measurable": 0, "runs_contaminated": 0, "runs_incomplete": 0,
    "hard_violations": 0, "cases_violating": 0, "cases_unstable": 0,
    "by_heuristic": {}, "citation_gate_fires": 0, "completion_gate_fires": 0
  },
  "process": {"<metric>": {"median": 0, "mean": 0}},
  "process_warnings": 0,
  "cases": {
    "<case_id>": {
      "verdict": "", "runs_measurable": 0, "runs_violating": 0,
      "heuristics": {}, "process_warnings": 0,
      "review": [{"replicate": 1, "disposition": "pass|fail|unclear",
                  "note": "", "reviewer": "", "on": ""}]
    }
  },
  "known_semantic_failures": []
}
```

Freeze verdicts in the artifact. Re-scoring is valid only with the same scorer
revision; otherwise treat the old scores as historical evidence, not a current
verdict.

## 6. Enforcement gaps in v1

The standard is fixed, but the current harness does not yet enforce all of it.
Until these changes land, a baseline record needs manual evidence for the fields
below, and an unrecorded field means the run is not a baseline.

- `manifest.json` records `model` and `agent` as `null` when flags are omitted,
  and does not record binary, harness, case-set, or config hashes, or the
  reasoning effort.
- There is no `--reasoning-effort` passthrough.
- `--fail-on-violation` can exit 0 for an empty or incomplete run directory, and
  can count a hard violation from a `NOT MEASURABLE` contaminated run.
- `--compare` does not fail on binary, case-set, harness, or effort mismatches.
- The effective model is visible in run stdout, not exported as a structured
  field.

There is no accepted full baseline until a run closes these gaps in its
artifact. The minimum next steps are: record identity in `manifest.json`, add an
effort passthrough, add a strict completeness mode, and make `--compare` reject
identity mismatches.

## 7. Change discipline

- A prompt A/B changes one prompt surface at a time; unrelated harness or model
  changes are separate candidates.
- The candidate must keep zero hard violations and pass manual review before its
  process numbers are read.
- A result is reported as a measured delta with its repeat count, identity, and
  uncertainty; "fewer tools" alone is not an improvement.
- A baseline is replaced, not edited. Mark the old artifact `superseded`, keep
  its run identity, and record why the new baseline differs.
