#!/usr/bin/env python3
"""Replay runner for the RSI task corpus (measurement/corpus/tasks.jsonl).

Purpose
-------
Run a corpus task's frozen `prompt` through one real agent turn and compare the
counters that turn produced against the task's frozen `source_profile`. The
historical session is never the baseline of a replay: the baseline is the
counter snapshot embedded in the corpus, so the comparison stays valid after the
source sessions are deleted.

Isolation (non-negotiable)
--------------------------
A corpus prompt is never executed in the working tree. Every replay runs with
its cwd in a detached local clone of the current HEAD, created under a private
temp dir and removed when the turn ends (`git clone --local --no-hardlinks
--no-checkout`, then `git checkout --detach <HEAD>`, then `origin` removed).
The clone holds tracked files only, so untracked state of the main repo
(secrets directories, build output, the user's uncommitted changes) is neither
copied nor reachable as the cwd, and nothing is written to the main repo's
`.git` (a `git worktree` would need `.git/worktrees/`, which is read-only
under the sandbox). The agent binary is the main repo's build, addressed by
absolute path. `CARGO_TARGET_DIR` points inside the isolate, so a `cargo` the
agent runs can only write there. The runner never runs
`git reset/checkout/restore/stash` on the main repo, never creates a branch
there, and never prunes worktrees (other worktrees may exist). The session
store (`~/.history_file.sessions`) is shared with every other session: the
replay's history and signal files land there under a runner-owned session id,
which is what `rsi_signals` reads.

An interrupt (Ctrl-C, SIGTERM, SIGHUP) unwinds through the same cleanup
instead of killing the runner: the agent's process group is killed, the
isolate is removed, and the runner exits with 128 + the signal number.

Modes
-----
  --list                       print the classification of every task; offline
                               (--provenance names the provenance of every row)
  --dry-run --task ID [...]    validate the wiring offline: corpus hashes,
                               binary, session ids, and a create/check/remove
                               probe of the clone isolate; no model call
  --run --task ID [...]        replay each selected task (one real agent turn
                               each) and write the report
  --noise DIR [DIR ...]        measure the run-to-run spread across replay
                               report dirs of one configuration; offline
  --ab BASE_DIR CAND_DIR       paired per-task verdict (PASS / REGRESS /
                               INCONCLUSIVE) of a candidate replay against a
                               base one, judged against a --noise report;
                               offline
  --selftest                   offline checks of the pure logic and of the
                               interrupt cleanup on synthetic fixtures (no
                               binary or model)

Selection: `--task` takes a task id or a unique fragment of one. Only tasks
classified `replay` run by default; `--allow degraded` adds the tasks whose
subject may be missing; `--allow unsafe` / `--allow unreplayable` exist for
deliberate experiments and are refused otherwise.

Classification (embedded below as CLASSIFICATION)
--------------------------------------------------
  replay        non-mutating and answerable from the prompt plus the isolate
  degraded      non-mutating, but the prompt points at something outside the
                isolate (another path, the home dir) that may not exist
  unsafe        the prompt asks for a mutation (code changes, starting a
                service, exporting files); never replay by default
  unreplayable  non-mutating, but the subject is an external resource the
                corpus does not carry (URL behind auth, a document, a logid)
`replay_class` in the corpus is a keyword heuristic; the table here is a
reading of the prompt text and overrides it where the two disagree.

Every id the table does not list is derived from the task's frozen record
(`derive_classification`; first match wins, and anything missing or
contradictory ends in `unreplayable`, never `replay`):
  source_profile.session_totals.mutations.write or .delete > 0     unsafe
  source_profile.warnings names a missing mutation_log.jsonl       unreplayable
  asset_deps is not empty                                          degraded
  replay_class is knowledge or local_repo (and has_urls is false)  replay
  anything else (external, mixed, an unknown class)                unreplayable
`mutations` counts the source session's mutation log entries (the write and
patch tools); a shell command that mutates leaves no entry, and a missing log
leaves the counters at zero without proving anything. No frozen field declares
a daemon or an external side effect. A row's `provenance` is `hand-reviewed`
or `derived`: `--list --jsonl` prints it on every derived row, and on every
row with --provenance (a hand-reviewed row otherwise keeps its legacy shape,
so the 16-task corpus lists byte-identically).

Report (rsi_replay.v0), written to --out
----------------------------------------
  tasks[].session_id / wall_seconds / exit_code / timed_out
  tasks[].replay.session_totals    the replay's counters (rsi_signals.v0)
  tasks[].replay.turns[]           per-turn counters of the replay
  tasks[].provenance               models, cwd, tool names read from the
                                   replay session's history (a scratch copy)
  tasks[].baseline.frozen          the corpus `source_profile.session_totals`
  tasks[].baseline.source_turn     optional: one turn of the source session
                                   (--baseline-turn N), only while it exists
  tasks[].deltas[]                 per metric: baseline, replay, delta, pct,
                                   direction, favors
  tasks[].isolate                  head, cleanliness before/after, removed
  main_repo                        `git status --porcelain` and `git worktree
                                   list` before and after the whole run
How to read `deltas[]`
----------------------
`direction` is the cost reading of a metric: `lower` (requests, tokens, tool
calls, request errors/failures, failed checks), `neutral` (a shape, not a
cost: responses, running/unknown checks, task counts, turn-0 records), or
`context` (mutations: `lower` for a non-mutating task, `neutral` for a
mutating one). `favors` is `replay` or `baseline` when the delta has a
direction, else `equal` / `n/a`. These are cost counters, not a quality
verdict: a cheaper turn is not shown to be a better answer.

Noise report (rsi_noise.v1), from --noise
-----------------------------------------
  inputs[].fingerprint          prompt_sha256 per common task, binary sha256,
                                corpus tasks sha256, model, agent, HEAD
  identical_config / verdict    false + `incomparable` when the fingerprints
                                differ (exit 3); the numbers are still computed
  common_tasks / excluded_tasks tasks with signals in every input; the rest
  tasks[].metrics[]             per metric: values (one per input, in order),
                                min, max, median, spread, spread_pct
  overall.metrics[]             the same math over each metric summed across
                                the common tasks (per input)
  descriptive                   metrics of `tasks[].metrics[]` that never drive
                                an A/B verdict (`wall_seconds`, which is a
                                task field of the replay report, is emitted
                                here and listed)
`spread` is max - min; `spread_pct` is 100 * spread / median, null when the
median is zero. Exit codes: 0, 2 (usage), 3 (configurations differ). The
report goes to stdout, or to `rsi_noise.json` under --out.

A/B verdict (rsi_ab.v1), from --ab
----------------------------------
  --ab BASE_DIR CAND_DIR [--noise-report FILE_OR_DIR] [--allow-low-power]
        [--expect-diff KEY[,KEY ...]]
  compares two replay run dirs task by task. `--noise-report` is a
  rsi_noise.v1 file or a dir holding one; its `overall` rows are the noise
  floor, validated strictly (a row without a string `metric`, a non-numeric,
  non-finite or negative `spread_pct`, or a repeated metric is invalid input).
  `--expect-diff` names fingerprint keys that may differ between the two runs
  (repeatable, comma-separated; the keys are those of `inputs[].fingerprint`
  minus the per-task `prompt_sha256` map, which is compared as a whole); any
  other differing key makes the pair INCOMPARABLE. Exit codes: 0 PASS,
  1 REGRESS, 2 usage / invalid input (every malformed report, duplicate
  task_id or unexpected error on the verdict path ends here, never a
  traceback), 3 INCONCLUSIVE or INCOMPARABLE. The report goes to stdout, or
  to `rsi_ab.json` under --out.
  inputs[].fingerprint / identical_config / config_differences / comparable
                                the same fingerprint comparison as --noise;
                                `comparable` is false only on a differing
                                key that --expect-diff did not list
  expected_diffs               the listed keys that actually differ
  noise.source / allow_low_power / metrics
                                `{metric: {spread_pct, n, low_power}}`;
                                low_power is n < 3
  crashed_tasks                `{base: {task_id: reason}, candidate: {...}}`
                                runs whose exit code is nonzero, that timed
                                out, or whose `verdict` is `error`
  tasks[].metrics[] / overall.metrics[]
                                per metric: base, cand, delta, delta_pct,
                                tolerance_abs, tolerance_pct, signal;
                                `overall` sums the common tasks per input
                                first, as --noise does
  verdict / reasons             every non-PASS verdict names its cause
Metric classes: guard (request_errors, request_failures, checks.failure,
mutations.write, mutations.delete, crashed_runs: any increase regresses at
tolerance 0, whatever the noise report says, and even without one), cost
(requests, prompt_tokens, cached_prompt_tokens, unscoped_turn0_records: lower
is better), progress (checks.success, tasks.integrated: higher is better),
descriptive (tool_calls, tasks.total, responses, wall_seconds,
completion_tokens, reasoning_tokens and anything unlisted: reported, never
drives the verdict). Tolerance is symmetric: `tolerance_abs` is
`spread_pct / 100 * max(base, cand)` and the signal compares it with
`delta = cand - base`, so swapping the two runs swaps the signs and nothing
else; `delta_pct` and `tolerance_pct` are both relative to `base` (None when
it is zero) and are for reading only. Signals: guard_regressed, improved,
regressed, within_noise, low_power (n < 3 without --allow-low-power: cannot
drive the verdict and blocks PASS), uncalibrated (no entry in the noise
report), no_data (missing on one side). REGRESS on any guard increase or cost
regression beyond tolerance; PASS only when comparable, no run crashed on
either side, every cost or progress metric judgeable (present on both sides,
and with a floor row whenever it moved), regression-free, with no low-power
driver and at least one cost or progress improvement beyond tolerance;
otherwise INCONCLUSIVE (a progress regression is reported but is not a
REGRESS). Tasks without signals on both sides are left out and named in
`reasons`.

Honest limits
-------------
- The frozen profile is the WHOLE source session (every user turn); the replay
  is the first turn alone. `--baseline-turn 1` narrows the baseline to the
  source session's first turn while that session still exists.
- The source session's cwd is recorded for almost none of the tasks; a prompt
  that says "this project" is replayed against this repository, which may not
  be the project the user meant.
- The replay uses today's binary, default agent and default model; the source
  session may have used another model (see `provenance.models`).
- The isolate is committed HEAD, while the binary may be built from the working
  tree (HEAD plus uncommitted changes).
- The replay agent has the same session tools as any session; nothing stops it
  from reading the source session. `provenance.tool_names` shows whether it did.
"""

import argparse
import contextlib
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
CORPUS_DIR = os.path.join(REPO_ROOT, "measurement", "corpus")
# The release build is what `make install` produces; `bin/a` is the same bytes.
DEFAULT_A_CMD = "target/release/a"
DEFAULT_RSI_CMD = "scripts/rsi.sh"
SCHEMA = "rsi_replay.v0"
NOISE_SCHEMA = "rsi_noise.v1"
AB_SCHEMA = "rsi_ab.v1"
SESSION_PREFIX = "rsi-replay"
VERDICTS = ("replay", "degraded", "unsafe", "unreplayable")
DEFAULT_ALLOWED = ("replay",)
# `meta` keys worth copying into the report as provenance.
PROVENANCE_KEYS = {
    "session_cwd", "serve_model", "serve_agent", "serve_reasoning_effort",
    "session_subagent_backend", "session_subagent_model", "turn_seq",
}

# Cost reading of every flattened `session_totals` metric.
METRIC_DIRECTIONS = {
    "requests": "lower",
    "responses": "neutral",
    "request_errors": "lower",
    "request_failures": "lower",
    "prompt_tokens": "lower",
    "cached_prompt_tokens": "neutral",
    "completion_tokens": "lower",
    "reasoning_tokens": "lower",
    "tool_calls": "lower",
    "checks.success": "neutral",
    "checks.failure": "lower",
    "checks.running": "neutral",
    "checks.unknown": "neutral",
    "mutations.write": "context",
    "mutations.delete": "context",
    "tasks.total": "neutral",
    "tasks.integrated": "neutral",
    "unscoped_turn0_records": "neutral",
}

# How --ab reads each metric. `wall_seconds` and `crashed_runs` are task
# fields of the replay report, not `session_totals` keys (see `signal_flat`);
# a metric no class names is descriptive. Guards are judged at tolerance 0
# whatever the noise report says; `wall_seconds` is reported but never drives.
# `cost` is input-side overhead only: cutting it is quality-neutral, so it may
# be an optimization target. Output volume (`completion_tokens`,
# `reasoning_tokens`) is descriptive and reported only: a cheaper answer can be
# a worse answer, and the harness has no answer-quality oracle.
AB_CLASSES = {
    "guard": ("request_errors", "request_failures", "checks.failure", "mutations.delete",
              "mutations.write", "crashed_runs"),
    "cost": ("requests", "prompt_tokens", "cached_prompt_tokens", "unscoped_turn0_records"),
    "progress": ("checks.success", "tasks.integrated"),
    "descriptive": ("tool_calls", "tasks.total", "responses", "wall_seconds",
                    "completion_tokens", "reasoning_tokens"),
}
AB_METRIC_CLASS = {metric: kind for kind, metrics in AB_CLASSES.items() for metric in metrics}
# A noise floor measured over fewer inputs than this cannot drive a verdict
# unless --allow-low-power is given (guards are exempt: tolerance 0 needs no
# calibration).
AB_MIN_POWER = 3
AB_EXIT_CODES = {"PASS": 0, "REGRESS": 1, "INCONCLUSIVE": 3, "INCOMPARABLE": 3}
# The keys --expect-diff accepts: those of `noise_fingerprint`.
AB_FINGERPRINT_KEYS = ("prompt_sha256", "binary_sha256", "corpus_tasks_sha256", "model", "agent", "head")

# Semantic reading of each prompt. `mutating` is about the prompt's intent;
# `self_contained` means the prompt plus the isolate suffice to do the task.
CLASSIFICATION = {
    "rsi-day-049f9fb9": {
        "mutating": False, "self_contained": True, "needs_image": False, "verdict": "replay",
        "reason": "report request; read-only by intent (the source session wrote 5 files in later turns). "
                  "The source session's recorded cwd was vqs-next, not this repo, so a replay here "
                  "reports on a different project.",
    },
    "rsi-day-18aaa8a3": {
        "mutating": True, "self_contained": False, "needs_image": False, "verdict": "unsafe",
        "reason": "asks to add a plugin mechanism to the agent (34 writes in the source session) and "
                  "depends on a GitHub URL.",
    },
    "rsi-day-2d5922a0": {
        "mutating": False, "self_contained": True, "needs_image": False, "verdict": "replay",
        "reason": "evaluate the search_overflow tool; read-only (0 mutations in the source session); "
                  "the tool exists in HEAD.",
    },
    "rsi-day-4c58cac7": {
        "mutating": False, "self_contained": False, "needs_image": True, "verdict": "unreplayable",
        "reason": "diagnoses an internal GitLab merge request behind auth; the archived image is "
                  "only a screenshot of the failure.",
    },
    "rsi-day-7ae014e9": {
        "mutating": False, "self_contained": False, "needs_image": False, "verdict": "degraded",
        "reason": "read-only question, but the reference project lives at /data01/AeolusLLM, outside "
                  "the isolate and possibly absent.",
    },
    "rsi-day-7da6a852": {
        "mutating": False, "self_contained": False, "needs_image": False, "verdict": "degraded",
        "reason": "read-only overview that also asks for related projects under the home directory, "
                  "outside the isolate.",
    },
    "rsi-day-8c3fd6de": {
        "mutating": False, "self_contained": False, "needs_image": False, "verdict": "unreplayable",
        "reason": "needs ERA session 330995380 through an authenticated internal CLI.",
    },
    "rsi-week-011ded85": {
        "mutating": True, "self_contained": False, "needs_image": False, "verdict": "unsafe",
        "reason": "asks whether the agent has a bug and cites two sessions as reference; the source "
                  "session made 65 writes.",
    },
    "rsi-week-03b3f9d2": {
        "mutating": False, "self_contained": False, "needs_image": False, "verdict": "unreplayable",
        "reason": "compares two internal trace URLs behind auth.",
    },
    "rsi-week-1dbd53a8": {
        "mutating": True, "self_contained": True, "needs_image": False, "verdict": "unsafe",
        "reason": "starts a service: binds ports and can leave daemons behind the isolate.",
    },
    "rsi-week-28e16703": {
        "mutating": False, "self_contained": False, "needs_image": False, "verdict": "unreplayable",
        "reason": "reviews a document the prompt refers to but does not carry; it is not in the corpus.",
    },
    "rsi-week-8fe2bcc5": {
        "mutating": False, "self_contained": False, "needs_image": False, "verdict": "unreplayable",
        "reason": "diagnoses a session on an internal web console behind auth.",
    },
    "rsi-week-93cc5ca8": {
        "mutating": True, "self_contained": False, "needs_image": False, "verdict": "unsafe",
        "reason": "needs req.txt (not in the corpus) and an internal log service; the source session "
                  "made 42 writes and 1 delete.",
    },
    "rsi-week-c5a06c84": {
        "mutating": False, "self_contained": False, "needs_image": False, "verdict": "unreplayable",
        "reason": "looks up a logid on an internal logging service.",
    },
    "rsi-week-cb92a06f": {
        "mutating": True, "self_contained": False, "needs_image": False, "verdict": "unsafe",
        "reason": "exports a Lark wiki sheet to JSON and CSV: needs Lark auth and writes files "
                  "(20 writes, 10 deletes in the source session).",
    },
    "rsi-week-ee4c4e10": {
        "mutating": True, "self_contained": False, "needs_image": False, "verdict": "unsafe",
        "reason": "investigates another machine's path and six logids; the source session made 58 "
                  "writes and 1 delete.",
    },
}

# Provenance of a classification row: CLASSIFICATION, or the frozen record.
HAND_REVIEWED = "hand-reviewed"
DERIVED = "derived"
# The `replay_class` values rsi_corpus.py assigns.
REPLAY_CLASSES = ("external", "knowledge", "local_repo", "mixed")
# ...and the ones whose prompt carries no external token, so the prompt plus
# the isolate suffice as far as the frozen record can tell.
SELF_CONTAINED_CLASSES = ("knowledge", "local_repo")
# The source session's mutation log. rsi_signals counts its entries into
# `mutations` and, when the file is absent, leaves the counters at zero and
# reports the file as missing under `warnings`.
MUTATION_LOG = "mutation_log.jsonl"


# ---------------------------------------------------------------------------
# Pure logic
# ---------------------------------------------------------------------------

def flatten(totals):
    """`session_totals` nested object -> flat `{requests, checks.failure, ...}`."""
    flat = {}
    for key, value in (totals or {}).items():
        if isinstance(value, dict):
            for sub, sub_value in value.items():
                flat[f"{key}.{sub}"] = sub_value
        else:
            flat[key] = value
    return flat


def compare_totals(replay, baseline, mutating):
    """One row per metric of METRIC_DIRECTIONS, in that order."""
    replay, baseline = flatten(replay), flatten(baseline)
    rows = []
    for key, direction in METRIC_DIRECTIONS.items():
        base_value = baseline.get(key, 0) or 0
        replay_value = replay.get(key, 0) or 0
        if direction == "context":
            direction = "neutral" if mutating else "lower"
        delta = replay_value - base_value
        pct = round(100.0 * delta / base_value, 1) if base_value else None
        if direction == "neutral":
            favors = "n/a"
        elif delta == 0:
            favors = "equal"
        else:
            improved = (delta < 0) if direction == "lower" else (delta > 0)
            favors = "replay" if improved else "baseline"
        rows.append({
            "metric": key, "baseline": base_value, "replay": replay_value,
            "delta": delta, "delta_pct": pct, "direction": direction, "favors": favors,
        })
    return rows


def session_id_for(task_id, stamp):
    """Runner-owned id; the runtime allows only [A-Za-z0-9_-] and 128 bytes."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", f"{SESSION_PREFIX}-{task_id}-{stamp}")
    return cleaned[:128]


def select_tasks(tasks, fragments):
    """Resolve each fragment to exactly one task, in the order given."""
    selected = []
    for fragment in fragments:
        hits = [task for task in tasks if fragment in task["task_id"]]
        if len(hits) != 1:
            names = ", ".join(task["task_id"] for task in hits) or "none"
            raise SystemExit(f"--task {fragment!r} matches {len(hits)} tasks ({names}); use a unique fragment")
        if hits[0] not in selected:
            selected.append(hits[0])
    return selected


def tally(deltas):
    """`{replay: n, baseline: n, equal: n}` over the rows that have a direction."""
    counts = Counter(row["favors"] for row in deltas if row["favors"] != "n/a")
    return {key: counts.get(key, 0) for key in ("replay", "baseline", "equal")}


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def spread_row(values):
    """min / max / median / spread / spread_pct over the numeric `values`.

    `values` holds one observation per input, in order; a missing one is None
    and stays out of the math. `spread_pct` is relative to the median and None
    when the median is zero. None when nothing is observed.
    """
    observed = [value for value in values if is_number(value)]
    if not observed:
        return None
    low, high = min(observed), max(observed)
    median = statistics.median(observed)
    spread = high - low
    return {
        "n": len(observed), "values": list(values), "min": low, "max": high, "median": median,
        "spread": spread, "spread_pct": round(100.0 * spread / median, 1) if median else None,
    }


def noise_rows(per_input_totals):
    """One spread row per metric over the flattened totals of each input.

    Metrics follow METRIC_DIRECTIONS order, then any extra key sorted; a
    metric no input carries is left out.
    """
    flats = [flatten(totals) for totals in per_input_totals]
    keys = set().union(*(flat.keys() for flat in flats))
    ordered = [key for key in METRIC_DIRECTIONS if key in keys] + sorted(keys - set(METRIC_DIRECTIONS))
    rows = []
    for key in ordered:
        row = spread_row([flat.get(key) for flat in flats])
        if row:
            rows.append({"metric": key, **row})
    return rows


def noise_fingerprint(report, task_ids):
    """What a replay depended on, as far as the report records it.

    `prompt_sha256` is per task; the other fields come from the report header
    and are None when the report does not carry them.
    """
    prompts = {result["task_id"]: result.get("prompt_sha256")
               for result in report.get("tasks") or [] if result.get("task_id") in task_ids}
    return {
        "prompt_sha256": prompts,
        "binary_sha256": (report.get("binary") or {}).get("sha256"),
        "corpus_tasks_sha256": (report.get("corpus") or {}).get("tasks_sha256"),
        "model": (report.get("agent") or {}).get("model"),
        "agent": (report.get("agent") or {}).get("agent"),
        "head": (report.get("isolate") or {}).get("head"),
    }


def replay_signals(result):
    """The `session_totals` of one replay report entry; empty without signals."""
    return (result.get("replay") or {}).get("session_totals") or {}


def crash_reasons(result):
    """Why one replay report entry is a crashed run; empty when it is not.

    A run crashed when its exit code is not 0 (a missing one is unknown, and
    counts the same), when it timed out, or when its `verdict` is `error`.
    The exit code and the timeout flag sit under `success` when the entry has
    it, else at the top level. `timed_out` is read by truthiness: false or
    absent means no timeout, anything else (1, or a malformed string that
    cannot vouch for a clean exit) is one.
    """
    success = result.get("success") if isinstance(result.get("success"), dict) else {}
    exit_code = success.get("exit_code", result.get("exit_code"))
    timed_out = success.get("timed_out", result.get("timed_out"))
    reasons = []
    if exit_code != 0:
        reasons.append("exit_code=unknown" if exit_code is None else f"exit_code={exit_code!r}")
    if timed_out:
        reasons.append("timed_out" if timed_out is True else f"timed_out={timed_out!r}")
    if result.get("verdict") == "error":
        reasons.append("verdict=error")
    return reasons


def signal_flat(result):
    """One task's flattened counters plus `wall_seconds` when it is numeric
    and `crashed_runs` (1 or 0); the metrics --noise and --ab both read."""
    flat = flatten(replay_signals(result))
    if is_number(result.get("wall_seconds")):
        flat["wall_seconds"] = result["wall_seconds"]
    flat["crashed_runs"] = 1 if crash_reasons(result) else 0
    return flat


def paired_reports(reports, dirs):
    """What loaded replay reports share, for --noise and --ab.

    Returns the per-input tables (task_id -> report entry), the task ids with
    signals in every input, the excluded rest (`{task_id:
    {absent_or_without_signals_in: [dirs]}}`), the fingerprints over the
    common tasks and the sorted keys on which they differ. A `task_id` that
    repeats inside one report is a `ValueError`: keeping the first entry
    would silently ignore the other.
    """
    tables = []
    for report, directory in zip(reports, dirs):
        table = {}
        for result in report.get("tasks") or []:
            task_id = result.get("task_id")
            if task_id in table:
                raise ValueError(f"duplicate task_id {task_id!r} in {directory!r}")
            table[task_id] = result
        tables.append(table)
    task_ids = []
    for table in tables:
        for task_id in table:
            if task_id not in task_ids:
                task_ids.append(task_id)
    common, excluded = [], {}
    for task_id in task_ids:
        lacking = [dirs[i] for i, table in enumerate(tables)
                   if task_id not in table or not replay_signals(table[task_id])]
        if lacking:
            excluded[task_id] = {"absent_or_without_signals_in": lacking}
        else:
            common.append(task_id)
    fingerprints = [noise_fingerprint(report, set(common)) for report in reports]
    differences = sorted(key for key in fingerprints[0]
                         if any(fingerprint[key] != fingerprints[0][key] for fingerprint in fingerprints[1:]))
    return tables, common, excluded, fingerprints, differences


def sum_flats(flats, complete=False):
    """Each metric summed over flattened totals; non-numeric values are ignored.

    `complete` drops a metric that any flat lacks, so that a partial sum never
    stands in as a total.
    """
    total = Counter()
    for flat in flats:
        total.update({key: value for key, value in flat.items() if is_number(value)})
    if complete:
        present = Counter(key for flat in flats for key, value in flat.items() if is_number(value))
        total = Counter({key: value for key, value in total.items() if present[key] == len(flats)})
    return dict(total)


def build_noise_report(reports, dirs):
    """The rsi_noise.v1 report over loaded `rsi_replay.json` objects.

    Only tasks with signals in every input are compared; the rest are listed
    under `excluded_tasks`. The numbers are computed whether or not the
    configurations match; `verdict` says which case it is.
    """
    tables, common, excluded, fingerprints, differences = paired_reports(reports, dirs)
    # Overall: each metric summed over the common tasks, per input.
    overall_inputs = [sum_flats([signal_flat(table[task_id]) for task_id in common])
                      for table in tables]
    task_rows = [{"task_id": task_id,
                  "metrics": noise_rows([signal_flat(table[task_id]) for table in tables])}
                 for task_id in common]
    overall_rows = noise_rows(overall_inputs)
    present = {row["metric"] for block in task_rows for row in block["metrics"]}
    present.update(row["metric"] for row in overall_rows)
    return {
        "schema": NOISE_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [{"dir": dirs[i], "report_generated_at": reports[i].get("generated_at"),
                    "fingerprint": fingerprints[i]} for i in range(len(reports))],
        "identical_config": not differences,
        "config_differences": differences,
        "verdict": "comparable" if not differences else "incomparable",
        "common_tasks": common,
        "excluded_tasks": excluded,
        "tasks": task_rows,
        "overall": {"tasks": len(common), "metrics": overall_rows},
        "descriptive": sorted(metric for metric in present if AB_METRIC_CLASS.get(metric) == "descriptive"),
    }


def noise_exit_code(report):
    """0 when every input shares one configuration, 3 when they do not."""
    return 0 if report["identical_config"] else 3


def noise_floor(noise_report):
    """`{metric: {spread_pct, n, low_power}}` from a rsi_noise.v1 report's
    `overall` rows; empty without a report.

    Strict: every row is an object with a string `metric` and a `spread_pct`
    that is null (a zero median) or a finite number >= 0; `n`, when present,
    is an integer >= 0; a metric may appear once. Anything else is a
    `ValueError` naming the row index and the field.
    """
    rows = ((noise_report or {}).get("overall") or {}).get("metrics") or []
    if not isinstance(rows, list):
        raise ValueError("noise report: overall.metrics is not a list")
    floor = {}
    for index, row in enumerate(rows):
        where = f"noise report: overall.metrics[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{where} is not an object")
        metric = row.get("metric")
        if not isinstance(metric, str) or not metric:
            raise ValueError(f"{where}: field `metric` must be a non-empty string, got {metric!r}")
        if metric in floor:
            raise ValueError(f"{where}: field `metric`: {metric!r} appears more than once")
        spread = row.get("spread_pct")
        if spread is not None and (not is_number(spread) or not math.isfinite(spread) or spread < 0):
            raise ValueError(f"{where}: field `spread_pct` must be null or a finite number >= 0, got {spread!r}")
        n = row.get("n")
        if n is None:
            n = 0
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"{where}: field `n` must be an integer >= 0, got {n!r}")
        floor[metric] = {"spread_pct": spread, "n": n, "low_power": n < AB_MIN_POWER}
    return floor


def ab_signal(metric, delta, tolerance_abs, entry, allow_low_power):
    """The reading of one A/B row (see "A/B verdict" in the module docstring).

    `delta` is `cand - base` and `tolerance_abs` the absolute tolerance it is
    compared with, None when the noise report has no entry for the metric
    (`entry` is that entry, None likewise). Guards are judged at tolerance 0
    whatever the report says; a zero tolerance is exceeded by any nonzero
    delta.
    """
    kind = AB_METRIC_CLASS.get(metric, "descriptive")
    if kind == "guard":
        return "guard_regressed" if delta > 0 else "within_noise"
    if tolerance_abs is None:
        return "uncalibrated"
    # A descriptive row gets the same reading but never reaches the verdict,
    # so the power gate does not apply to it.
    if kind != "descriptive" and entry["low_power"] and not allow_low_power:
        return "low_power"
    if delta == 0 or abs(delta) <= tolerance_abs:
        return "within_noise"
    worse = delta < 0 if kind == "progress" else delta > 0
    return "regressed" if worse else "improved"


def ab_rows(base_flat, cand_flat, floor, allow_low_power):
    """One A/B row per metric either side carries, in METRIC_DIRECTIONS order
    then extras sorted (as `noise_rows` does).

    The judgment is on absolute values: `tolerance_abs` is
    `spread_pct / 100 * max(base, cand)` (0.0 for a null spread and for every
    guard, None when the noise report has no entry) and the signal compares it
    with `delta = cand - base`. `delta_pct` and `tolerance_pct` are both
    relative to `base` (None when it is zero) and are for reading only.
    """
    keys = set(base_flat) | set(cand_flat)
    ordered = [key for key in METRIC_DIRECTIONS if key in keys] + sorted(keys - set(METRIC_DIRECTIONS))
    rows = []
    for key in ordered:
        base_value, cand_value = base_flat.get(key), cand_flat.get(key)
        if not (is_number(base_value) and is_number(cand_value)):
            rows.append({"metric": key, "base": base_value, "cand": cand_value, "delta": None,
                         "delta_pct": None, "tolerance_abs": None, "tolerance_pct": None, "signal": "no_data"})
            continue
        delta = cand_value - base_value
        if isinstance(delta, float):
            delta = round(delta, 6)
        entry = floor.get(key)
        if AB_METRIC_CLASS.get(key) == "guard":
            tolerance_abs, tolerance_pct = 0.0, 0.0
        elif entry is None:
            tolerance_abs, tolerance_pct = None, None
        else:
            tolerance_abs = 0.0 if entry["spread_pct"] is None else entry["spread_pct"] / 100.0 * max(base_value, cand_value)
            if isinstance(tolerance_abs, float):
                tolerance_abs = round(tolerance_abs, 6)
            tolerance_pct = round(100.0 * tolerance_abs / base_value, 1) if base_value else None
        pct = round(100.0 * delta / base_value, 1) if base_value else None
        rows.append({
            "metric": key, "base": base_value, "cand": cand_value, "delta": delta,
            "delta_pct": pct, "tolerance_abs": tolerance_abs, "tolerance_pct": tolerance_pct,
            "signal": ab_signal(key, delta, tolerance_abs, entry, allow_low_power),
        })
    return rows


def ab_row_text(scope, row):
    """One metric row as a reason string."""
    pct = "n/a" if row["delta_pct"] is None else f"{row['delta_pct']:+.1f}%"
    tolerance = "none" if row["tolerance_pct"] is None else f"{row['tolerance_pct']}%"
    return (f"{scope} {row['metric']}: {row['base']} -> {row['cand']} ({pct}, tolerance {tolerance}, "
            f"{row['signal']})")


def crashed_table(table):
    """`{task_id: [reasons]}` for the crashed entries of one task table."""
    crashed = {}
    for task_id in sorted(table, key=str):
        reasons = crash_reasons(table[task_id])
        if reasons:
            crashed[task_id] = reasons
    return crashed


def ab_verdict(report, allow_low_power):
    """(verdict, reasons) over every metric row, per task and overall alike.

    Order of refusal: incomparable, a guard or cost regression (judged even
    without a noise report), a crashed run on either side, an unjudgeable cost
    or progress metric (missing on one side, or moved without a floor row), a
    progress loss, a low-power driver without the override; then PASS on any
    cost or progress improvement, else INCONCLUSIVE.
    """
    rows = [(task["task_id"], row) for task in report["tasks"] for row in task["metrics"]]
    rows += [("overall", row) for row in report["overall"]["metrics"]]
    if not report["comparable"]:
        return "INCOMPARABLE", ["incomparable: the two runs do not share one configuration; differing: "
                                + ", ".join(report["unexpected_diffs"])]
    floor = report["noise"]["metrics"]

    def kind(row):
        return AB_METRIC_CLASS.get(row["metric"], "descriptive")

    drivers = [(scope, row) for scope, row in rows if kind(row) != "descriptive"]
    regressions = [(scope, row) for scope, row in drivers
                   if row["signal"] == "guard_regressed" or (row["signal"] == "regressed" and kind(row) == "cost")]
    progress_losses = [(scope, row) for scope, row in drivers if row["signal"] == "regressed" and kind(row) == "progress"]
    improvements = [(scope, row) for scope, row in drivers if row["signal"] == "improved"]
    weak = sorted(metric for metric, entry in floor.items()
                  if entry["low_power"] and AB_METRIC_CLASS.get(metric, "descriptive") not in ("descriptive", "guard"))
    # Unjudgeable: missing on one side, or moved with no floor row to judge
    # the move against. A metric that did not move is within any tolerance.
    unjudgeable = [(scope, row) for scope, row in drivers
                   if row["signal"] == "no_data" or (row["signal"] == "uncalibrated" and row["delta"] != 0)]
    flat_uncalibrated = sorted({row["metric"] for _, row in drivers
                                if row["signal"] == "uncalibrated" and row["delta"] == 0})
    descriptive = sorted({row["metric"] for _, row in rows
                          if kind(row) == "descriptive" and row["signal"] == "uncalibrated"})
    crashed = report["crashed_tasks"]
    notes = []
    if weak:
        names = ", ".join(f"{metric} (n={floor[metric]['n']})" for metric in weak)
        notes.append(f"low power: --allow-low-power lets these n<{AB_MIN_POWER} metrics drive the verdict: {names}"
                     if allow_low_power else
                     f"low power: n<{AB_MIN_POWER} without --allow-low-power, so these metrics cannot drive "
                     f"the verdict: {names}")
    if flat_uncalibrated:
        notes.append("not judged (no entry in the noise report, and unchanged): " + ", ".join(flat_uncalibrated))
    if descriptive:
        notes.append("descriptive (never drives the verdict; no entry in the noise report): " + ", ".join(descriptive))
    if regressions:
        return "REGRESS", [ab_row_text(scope, row) for scope, row in regressions] + notes
    if crashed["base"] or crashed["candidate"]:
        # A candidate crash without a matching baseline one is a regression
        # (the common-task case already went through the `crashed_runs` guard
        # row); a crash on both sides, or on the baseline only, leaves nothing
        # a PASS could rest on.
        worse = sorted(set(crashed["candidate"]) - set(crashed["base"]))
        lines = [f"crashed run: {side} {task_id}: {', '.join(reasons)}"
                 for side in ("base", "candidate") for task_id, reasons in sorted(crashed[side].items())]
        return ("REGRESS" if worse else "INCONCLUSIVE"), lines + notes
    if report["noise"]["source"] is None:
        return "INCONCLUSIVE", ["uncalibrated: no --noise-report was given, so no metric has a measured "
                                "noise floor; nothing can be judged"] + notes
    if unjudgeable:
        return "INCONCLUSIVE", [f"unjudgeable: {ab_row_text(scope, row)}" for scope, row in unjudgeable] + notes
    if progress_losses:
        return "INCONCLUSIVE", [ab_row_text(scope, row) for scope, row in progress_losses] + notes
    if weak and not allow_low_power:
        return "INCONCLUSIVE", notes
    if improvements:
        return "PASS", [ab_row_text(scope, row) for scope, row in improvements] + notes
    return "INCONCLUSIVE", ["within noise: no cost or progress metric moved beyond its tolerance"] + notes


def build_ab_report(reports, dirs, noise, allow_low_power, expect_diff=()):
    """The rsi_ab.v1 report over two loaded `rsi_replay.json` objects.

    `noise` is (source, loaded rsi_noise.v1 report or None); `expect_diff`
    the fingerprint keys allowed to differ. The rows are computed whether or
    not the configurations match; `verdict` says which case it is.
    """
    tables, common, excluded, fingerprints, differences = paired_reports(reports, dirs)
    source, noise_report = noise
    floor = noise_floor(noise_report)
    unexpected = [key for key in differences if key not in expect_diff]
    flats = [[signal_flat(table[task_id]) for task_id in common] for table in tables]
    crashed = [crashed_table(table) for table in tables]
    report = {
        "schema": AB_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": [{"role": role, "dir": dirs[i], "report_generated_at": reports[i].get("generated_at"),
                    "fingerprint": fingerprints[i]} for i, role in enumerate(("base", "candidate"))],
        "identical_config": not differences,
        "config_differences": differences,
        "expected_diffs": [key for key in differences if key in expect_diff],
        "unexpected_diffs": unexpected,
        "comparable": not unexpected,
        "noise": {"source": source, "allow_low_power": allow_low_power, "metrics": floor},
        "crashed_tasks": {"base": crashed[0], "candidate": crashed[1]},
        "tasks": [{"task_id": task_id, "metrics": ab_rows(flats[0][i], flats[1][i], floor, allow_low_power)}
                  for i, task_id in enumerate(common)],
        "overall": {"tasks": len(common),
                    "metrics": ab_rows(sum_flats(flats[0], complete=True), sum_flats(flats[1], complete=True),
                                       floor, allow_low_power)},
    }
    report["verdict"], report["reasons"] = ab_verdict(report, allow_low_power)
    for task_id, info in excluded.items():
        report["reasons"].append(f"excluded: {task_id} has no signals in "
                                 + ", ".join(info["absent_or_without_signals_in"]))
    return report


def ab_exit_code(report):
    """0 PASS, 1 REGRESS, 3 INCONCLUSIVE or INCOMPARABLE."""
    return AB_EXIT_CODES[report["verdict"]]


def launcher_argv(launcher):
    """The rsi_signals launcher as an argv list.

    A str is one executable path and is never split (the path may contain
    spaces); a list or tuple is copied; an empty launcher is refused."""
    if isinstance(launcher, str):
        launcher = [launcher]
    elif isinstance(launcher, (list, tuple)):
        launcher = list(launcher)
    else:
        raise SystemExit(f"rsi_signals launcher must be a str or a list of str, got {type(launcher).__name__}")
    if not launcher or not launcher[0]:
        raise SystemExit("rsi_signals launcher must not be empty")
    return launcher


# ---------------------------------------------------------------------------
# Corpus and classification
# ---------------------------------------------------------------------------

def load_corpus(corpus_dir):
    tasks_path = os.path.join(corpus_dir, "tasks.jsonl")
    manifest_path = os.path.join(corpus_dir, "manifest.json")
    with open(tasks_path, "rb") as handle:
        tasks_bytes = handle.read()
    with open(manifest_path, "rb") as handle:
        manifest_bytes = handle.read()
    manifest = json.loads(manifest_bytes)
    tasks = [json.loads(line) for line in tasks_bytes.decode("utf-8").splitlines() if line.strip()]
    return tasks, manifest, {
        "dir": os.path.relpath(corpus_dir, REPO_ROOT),
        "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_tasks_sha256": manifest.get("tasks_sha256"),
    }


def is_count(value):
    """A non-negative integer that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def missing_mutation_log(warnings):
    """True when `source_profile.warnings` reports the mutation log as absent."""
    return any(isinstance(warning, str) and warning.startswith("missing ") and warning.endswith(MUTATION_LOG)
               for warning in warnings or [])


def derive_classification(task):
    """The classification row of a task CLASSIFICATION does not list, read off
    its frozen record alone: never the session store, never the id or title.

    First match wins (see "Classification" in the module docstring). Every way
    the evidence can be missing or contradictory ends in `unreplayable`:
      mutations.write or mutations.delete > 0        unsafe
      warnings name a missing mutation_log.jsonl     unreplayable
      asset_deps is not empty                        degraded
      replay_class is knowledge or local_repo        replay
      anything else                                  unreplayable
    `mutations` counts the entries of the session's mutation log by `op`: the
    file writes and patches of the write / patch tools. A shell command that
    mutates (rm, git checkout, sed -i) leaves no entry, so a zero means "no
    tool-mediated write was logged", not "read-only". When the log file itself
    is missing the counters are zero by construction, which is why that case
    is refused rather than read as a zero. No frozen field declares a daemon
    or an external side effect (a service started in the source session leaves
    no trace in `session_totals`); only a hand review catches one. An
    attachment is `degraded` whether or not the corpus archived it: the replay
    passes the prompt text alone, so the image never reaches the turn.
    """
    needs_image = bool(task.get("asset_deps"))

    def row(verdict, reason, mutating=False, self_contained=False):
        return {"mutating": mutating, "self_contained": self_contained, "needs_image": needs_image,
                "verdict": verdict, "reason": reason}

    def refuse(reason):
        return row("unreplayable", reason)

    profile = task.get("source_profile")
    if not isinstance(profile, dict):
        return refuse("source_profile is missing, so nothing frozen shows whether the session mutated")
    totals = profile.get("session_totals")
    mutations = totals.get("mutations") if isinstance(totals, dict) else None
    if not isinstance(mutations, dict):
        return refuse("source_profile.session_totals.mutations is missing, so nothing frozen shows "
                      "whether the session mutated")
    writes, deletes = mutations.get("write"), mutations.get("delete")
    if not (is_count(writes) and is_count(deletes)):
        return refuse("source_profile.session_totals.mutations is not a pair of counts "
                      f"(write={writes!r}, delete={deletes!r})")
    if writes or deletes:
        return row("unsafe", f"the source session logged {writes} write(s) and {deletes} delete(s)",
                   mutating=True)
    if missing_mutation_log(profile.get("warnings")):
        return refuse("source_profile.warnings reports a missing mutation log, so the zero mutation "
                      "counters do not vouch for a read-only session")
    deps = task.get("asset_deps") or []
    if deps:
        archived = {record.get("path") for record in task.get("asset_files") or [] if isinstance(record, dict)}
        lost = [str(dep) for dep in deps if dep not in archived]
        if lost:
            return row("degraded", "asset dependency not archived in the corpus: " + ", ".join(lost))
        return row("degraded", "needs an attachment the corpus archived but the replay does not pass to "
                               "the turn: " + ", ".join(str(dep) for dep in deps))
    replay_class = task.get("replay_class")
    if replay_class in SELF_CONTAINED_CLASSES:
        if task.get("has_urls"):
            return refuse(f"replay_class is {replay_class} but the prompt carries a URL")
        return row("replay", f"no tool-mediated write was logged and replay_class is {replay_class}",
                   self_contained=True)
    if replay_class in REPLAY_CLASSES:
        return refuse(f"replay_class is {replay_class}: the prompt names something outside the isolate")
    return refuse(f"replay_class is {replay_class!r}, which is not one of " + ", ".join(REPLAY_CLASSES))


def classify(task):
    """The classification row of one task: CLASSIFICATION when it lists the id
    (authoritative, whatever the record says), else the derived verdict."""
    hand = CLASSIFICATION.get(task["task_id"])
    entry = dict(hand) if hand is not None else derive_classification(task)
    entry["provenance"] = HAND_REVIEWED if hand is not None else DERIVED
    entry["task_id"] = task["task_id"]
    entry["tier"] = task["tier"]
    entry["replay_class"] = task["replay_class"]
    entry["has_urls"] = task["has_urls"]
    entry["needs_image"] = entry["needs_image"] or bool(task.get("asset_deps"))
    return entry


def list_row(task, with_provenance):
    """One --list row. A hand-reviewed row keeps its legacy shape (no
    `provenance` key) unless --provenance is given, so the 16-task corpus lists
    byte-identically; a derived row always names its provenance."""
    row = classify(task)
    if row["provenance"] == HAND_REVIEWED and not with_provenance:
        del row["provenance"]
    return row


def cmd_list(tasks, args):
    if args.jsonl:
        for task in tasks:
            print(json.dumps(list_row(task, args.provenance), ensure_ascii=False, sort_keys=True))
        return 0
    provenance = f" {'prov':13s}" if args.provenance else ""
    header = (f"{'task_id':20s} {'tier':4s} {'class':10s} {'urls':4s} {'img':3s} {'mut':3s} {'self':4s} "
              f"{'verdict':12s}{provenance} reason")
    print(header)
    print("-" * len(header))
    for task in tasks:
        row = classify(task)
        flags = (
            "Y" if row["has_urls"] else "-",
            "Y" if row["needs_image"] else "-",
            "Y" if row["mutating"] else "-",
            "Y" if row["self_contained"] else "-",
        )
        provenance = f" {row['provenance']:13s}" if args.provenance else ""
        print(f"{row['task_id']:20s} {row['tier']:4s} {row['replay_class']:10s} "
              f"{flags[0]:4s} {flags[1]:3s} {flags[2]:3s} {flags[3]:4s} {row['verdict']:12s}{provenance} {row['reason']}")
    counts = Counter(classify(task)["verdict"] for task in tasks)
    print()
    print("verdicts: " + ", ".join(f"{name}={counts.get(name, 0)}" for name in VERDICTS))
    print(f"replayable by default: {counts.get('replay', 0)} of {len(tasks)}")
    return 0


# ---------------------------------------------------------------------------
# Git isolate
# ---------------------------------------------------------------------------

def git(*args, cwd=REPO_ROOT, check=True):
    run = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if check and run.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({run.returncode}): {run.stderr.strip()}")
    return run.stdout


class Isolate:
    """A detached local clone of HEAD under a private temp dir; `close()` removes it.

    A `git worktree` would be the natural isolate, but it must write
    `.git/worktrees/` in the main repo, which is read-only under the sandbox;
    a `cp -a` of the working tree would copy untracked secrets and 1.4 GB. A
    local clone holds the tracked tree at HEAD only, writes nothing to the main
    repo, and goes away with the temp dir."""

    def __init__(self, name):
        self.scratch = tempfile.mkdtemp(prefix=f"{SESSION_PREFIX}-{name}-")
        self.path = os.path.join(self.scratch, name)
        try:
            self.head = git("rev-parse", "HEAD").strip()
            # --no-hardlinks: a hardlink would bump the source inode's link
            # count, which a read-only .git refuses. --no-checkout: no branch
            # is created; the detached checkout below is the only HEAD.
            git("clone", "--quiet", "--local", "--no-hardlinks", "--no-checkout", REPO_ROOT, self.path)
            git("checkout", "--quiet", "--detach", self.head, cwd=self.path)
            # No remote: nothing in the isolate can fetch from or push to the main repo.
            git("remote", "remove", "origin", cwd=self.path)
        except BaseException:
            # Covers an interrupt (see install_interrupt_handlers) at any step.
            shutil.rmtree(self.scratch, ignore_errors=True)
            raise

    def status(self):
        return git("status", "--porcelain", cwd=self.path)

    def head_in_isolate(self):
        return git("rev-parse", "HEAD", cwd=self.path).strip()

    def remotes(self):
        return git("remote", cwd=self.path).split()

    def close(self):
        # Only the temp dir this object created is removed; the main repo's
        # worktree list is never touched (other worktrees may exist).
        shutil.rmtree(self.scratch, ignore_errors=True)


def worktree_list():
    return [line for line in git("worktree", "list", "--porcelain").splitlines() if line.strip()]


def probe_isolate():
    """Create, check and remove one isolate; returns a dict of what was verified."""
    head = git("rev-parse", "HEAD").strip()
    isolate = Isolate("probe")
    try:
        checks = {
            "head_matches": isolate.head_in_isolate() == head,
            "detached": git("branch", "--show-current", cwd=isolate.path).strip() == "",
            "clean_checkout": isolate.status() == "",
            "no_remote": isolate.remotes() == [],
            "untracked_secrets_absent": not any(
                os.path.exists(os.path.join(isolate.path, name))
                for name in (".aws", ".codex", ".trae", "history.sessions", "target")
            ),
        }
    finally:
        isolate.close()
    checks["removed"] = not os.path.exists(isolate.path)
    return {"head": head, "checks": checks, "ok": all(checks.values())}


# ---------------------------------------------------------------------------
# Interrupts
# ---------------------------------------------------------------------------

class Interrupted(BaseException):
    """SIGINT, SIGTERM or SIGHUP delivered to the runner. A `BaseException`,
    not an `Exception`: `cmd_run`'s per-task `except Exception` must not file
    it as a failed task, and every `finally` on the way out still runs."""

    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


def install_interrupt_handlers():
    """Unwind on SIGINT/SIGTERM/SIGHUP instead of dying.

    The agent runs in its own session (`start_new_session=True`), so a
    terminal's Ctrl-C never reaches it, and a default SIGTERM kills the runner
    before any `finally` runs: either way the agent and the isolate stayed
    behind. The handler raises, so `run_turn` kills the agent's process group
    and the isolate's `close()` runs. A repeat signal during that cleanup is
    ignored, so the cleanup finishes."""
    unwinding = []

    def raise_interrupted(signum, frame):
        if unwinding:
            return
        unwinding.append(signum)
        raise Interrupted(signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, raise_interrupted)


# ---------------------------------------------------------------------------
# Agent turn, signals, provenance
# ---------------------------------------------------------------------------

def reap_group(proc):
    """After a normal exit, terminate any child the agent left behind (MCP
    servers, shells). The group is the agent's own: it was started in a new
    session, so nothing else can be a member."""
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return
    kill_group(proc, wait_first=False)


def kill_group(proc, wait_first=True):
    """SIGTERM then SIGKILL the whole process group (the agent spawns children)."""
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        if not wait_first:
            # The leader is gone already; give the group a moment per signal.
            time.sleep(2 if sig == signal.SIGTERM else 0)
            continue
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def run_turn(command, cwd, timeout, extra_env, stdout_path, stderr_path):
    """Run one one-shot agent turn; returns (exit_code, wall_seconds, timed_out).

    The agent runs in its own session, so nothing else stops it on the way
    out: every exit that is not a normal agent exit (timeout, interrupt) kills
    its whole process group first."""
    env = dict(os.environ)
    env.update(extra_env)
    started = time.monotonic()
    with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
        proc = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(proc)
        except BaseException:
            # An interrupt (see install_interrupt_handlers) unwinds through here.
            kill_group(proc)
            raise
        else:
            reap_group(proc)
    return proc.returncode, round(time.monotonic() - started, 1), timed_out


def read_signals(rsi_cmd, session_id, turn=None):
    """`rsi_signals.v0` for a session id via the one-click script; (doc, error)."""
    command = [*launcher_argv(rsi_cmd), "--session-id", session_id, "--pretty"]
    if turn is not None:
        command += ["--turn", str(turn)]
    try:
        run = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True,
                             timeout=300, check=False)
    except subprocess.TimeoutExpired:
        return None, "rsi_signals timed out"
    if run.returncode != 0:
        return None, (run.stderr or run.stdout).strip()[-600:]
    try:
        return json.loads(run.stdout), None
    except json.JSONDecodeError as exc:
        return None, f"rsi_signals output is not JSON: {exc}"


def sessions_root():
    return os.path.expanduser(os.environ.get("RSI_REPLAY_SESSIONS_ROOT", "~/.history_file.sessions"))


def session_exists(session_id):
    root = sessions_root()
    return (os.path.exists(os.path.join(root, f"{session_id}.sqlite"))
            or os.path.isdir(os.path.join(root, f"{session_id}.assets")))


def session_provenance(session_id):
    """Models, cwd and tool names from the session's history, read on a scratch
    copy (a WAL-mode file cannot be opened read-only without its sidecars)."""
    db_path = os.path.join(sessions_root(), f"{session_id}.sqlite")
    if not os.path.exists(db_path):
        return {"sqlite": None}
    with tempfile.TemporaryDirectory() as scratch:
        copy_path = os.path.join(scratch, "session.sqlite")
        shutil.copy2(db_path, copy_path)
        for suffix in ("-wal", "-shm"):
            if os.path.exists(db_path + suffix):
                shutil.copy2(db_path + suffix, copy_path + suffix)
        connection = sqlite3.connect(copy_path)
        try:
            models = sorted(row[0] for row in connection.execute(
                "SELECT DISTINCT source_model FROM messages WHERE source_model IS NOT NULL"))
            meta = {key: value for key, value in connection.execute("SELECT key, value FROM meta")
                    if key in PROVENANCE_KEYS}
            roles = dict(connection.execute("SELECT role, COUNT(*) FROM messages GROUP BY role"))
            tools = Counter()
            for (raw,) in connection.execute(
                    "SELECT tool_calls FROM messages WHERE tool_calls IS NOT NULL"):
                try:
                    calls = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                for call in calls if isinstance(calls, list) else []:
                    name = (call.get("function") or {}).get("name") or call.get("name") if isinstance(call, dict) else None
                    if name:
                        tools[name] += 1
        finally:
            connection.close()
    return {
        "sqlite": os.path.relpath(db_path, os.path.expanduser("~")),
        "models": models, "meta": meta, "roles": roles,
        "tool_names": dict(sorted(tools.items())),
        "session_tool_used": any(name.startswith("session") for name in tools),
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_binary(a_cmd):
    """The agent binary as an absolute path (a relative executable would be
    resolved against the isolate's cwd, where it does not exist)."""
    path = os.path.abspath(a_cmd if os.path.isabs(a_cmd) else os.path.join(REPO_ROOT, a_cmd))
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        raise SystemExit(f"agent binary not found or not executable: {path}")
    return {"a_cmd": a_cmd, "path": path,
            "rel": os.path.relpath(path, REPO_ROOT) if path.startswith(REPO_ROOT + os.sep) else path,
            "sha256": file_sha256(path),
            "mtime": datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).isoformat()}


# ---------------------------------------------------------------------------
# Dry run and replay
# ---------------------------------------------------------------------------

def resolve_selection(tasks, args):
    selected = select_tasks(tasks, args.task)
    allowed = set(DEFAULT_ALLOWED) | set(args.allow or [])
    refused = [classify(task) for task in selected if classify(task)["verdict"] not in allowed]
    if refused:
        names = ", ".join(f"{row['task_id']} ({row['verdict']})" for row in refused)
        raise SystemExit(f"refused by classification: {names}; pass --allow <verdict> to override")
    return selected, allowed


def cmd_dry_run(tasks, args):
    _, manifest, corpus_info = load_corpus(args.corpus)
    if corpus_info["tasks_sha256"] != manifest.get("tasks_sha256"):
        raise SystemExit("corpus integrity: tasks.jsonl does not match manifest.tasks_sha256")
    print(f"corpus: {corpus_info['dir']} tasks_sha256={corpus_info['tasks_sha256'][:16]} ok")
    binary = describe_binary(args.a_cmd)
    print(f"binary: {binary['rel']} sha256={binary['sha256'][:16]} mtime={binary['mtime']}")
    rsi_path = os.path.join(REPO_ROOT, args.rsi_cmd)
    if not os.access(rsi_path, os.X_OK):
        raise SystemExit(f"rsi script not executable: {rsi_path}")
    print(f"signals: {args.rsi_cmd} ok")
    selected, _ = resolve_selection(tasks, args)
    probe = probe_isolate()
    print("isolate probe: " + ("ok" if probe["ok"] else "FAILED") + " " + json.dumps(probe["checks"]))
    if not probe["ok"]:
        return 1
    for task in selected:
        row = classify(task)
        session_id = session_id_for(task["task_id"], args.stamp)
        if session_exists(session_id):
            raise SystemExit(f"session id already exists: {session_id}")
        print(f"\n[{row['task_id']}] verdict={row['verdict']} provenance={row['provenance']} session={session_id}")
        print(f"  isolate: git clone --local --no-hardlinks --no-checkout <repo> <$TMPDIR>/{task['task_id']}; "
              f"git checkout --detach {probe['head'][:12]}; git remote remove origin")
        print(f"  turn:    {args.a_cmd} --session {session_id} <prompt, {task['prompt_chars']} chars> "
              f"(cwd=isolate, timeout={args.timeout}s)")
        print(f"  signals: {args.rsi_cmd} --session-id {session_id} --pretty")
        if args.baseline_turn is not None:
            print(f"  baseline: {args.rsi_cmd} --session-id {task['source_session']} --turn {args.baseline_turn} --pretty")
        print("  cleanup: rm -rf <isolate temp dir> (nothing was written to the main repo's .git)")
    print(f"\n{len(selected)} task(s) = {len(selected)} agent turn(s); nothing was executed against the model.")
    return 0


def replay_task(task, args, out_dir, binary):
    row = classify(task)
    session_id = session_id_for(task["task_id"], args.stamp)
    if session_exists(session_id):
        raise SystemExit(f"session id already exists: {session_id}")
    stdout_path = os.path.join(out_dir, f"{task['task_id']}.stdout.txt")
    stderr_path = os.path.join(out_dir, f"{task['task_id']}.stderr.txt")
    isolate = Isolate(task["task_id"])
    result = {"task_id": task["task_id"], "tier": task["tier"], "verdict": row["verdict"],
              # Where the verdict came from; `provenance` further down is the replay session's.
              "classification_provenance": row["provenance"], "classification_reason": row["reason"],
              "session_id": session_id, "prompt_sha256": task["prompt_sha256"]}
    try:
        result["isolate"] = {
            "kind": "git-clone-detached-head", "head": isolate.head,
            "clean_before": isolate.status() == "",
        }
        command = [binary["path"], "--session", session_id]
        if args.model:
            command += ["--model", args.model]
        if args.agent:
            command += ["--agent", args.agent]
        command.append(task["prompt"])
        # The report records the argv without the prompt text (its hash stands in).
        result["command"] = command[:-1] + [f"<prompt sha256 {task['prompt_sha256'][:16]}>"]
        # A `cargo` the agent runs must only be able to write inside the isolate.
        env = {"CARGO_TARGET_DIR": os.path.join(isolate.path, "target")}
        exit_code, wall, timed_out = run_turn(
            command, isolate.path, args.timeout, env, stdout_path, stderr_path)
        result.update(exit_code=exit_code, wall_seconds=wall, timed_out=timed_out)
        after = isolate.status()
        result["isolate"]["status_after"] = after.splitlines()
        result["isolate"]["mutated"] = bool(after.strip())
    finally:
        isolate.close()
    result["isolate"]["removed"] = not os.path.exists(isolate.path)

    signals, error = read_signals(args.rsi_cmd, session_id)
    if signals is None:
        result["replay"] = None
        result["replay_error"] = error
        return result
    with open(os.path.join(out_dir, f"{task['task_id']}.signals.json"), "w", encoding="utf-8") as handle:
        json.dump(signals, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    result["replay"] = {
        "schema": signals.get("schema"), "session_totals": signals.get("session_totals"),
        "turns": signals.get("turns"), "warnings": signals.get("warnings"),
        "sources": signals.get("sources"),
    }
    result["provenance"] = session_provenance(session_id)

    frozen = (task.get("source_profile") or {}).get("session_totals")
    result["baseline"] = {"frozen": frozen, "frozen_generated_at": (task.get("source_profile") or {}).get("generated_at")}
    result["deltas"] = compare_totals(signals.get("session_totals"), frozen, row["mutating"]) if frozen else []
    result["tally"] = tally(result["deltas"])
    if args.baseline_turn is not None:
        source, source_error = read_signals(args.rsi_cmd, task["source_session"], turn=args.baseline_turn)
        if source is None:
            result["baseline"]["source_turn"] = None
            result["baseline"]["source_turn_error"] = source_error
        else:
            turn_totals = next((turn for turn in source.get("turns", [])
                                if turn.get("turn") == args.baseline_turn), None)
            # `--turn` keeps session totals session-wide; the per-turn row is the baseline.
            result["baseline"]["source_turn"] = {
                "turn": args.baseline_turn, "session_totals": turn_totals, "warnings": source.get("warnings"),
            }
            result["deltas_source_turn"] = (
                compare_totals(signals.get("session_totals"), turn_totals, row["mutating"]) if turn_totals else [])
    return result


def write_summary(report, path):
    lines = [f"# RSI corpus replay `{report['generated_at']}`", "",
             f"- corpus: `{report['corpus']['dir']}` tasks_sha256=`{report['corpus']['tasks_sha256'][:16]}`",
             f"- binary: `{report['binary']['rel']}` sha256=`{report['binary']['sha256'][:16]}` built {report['binary']['mtime']}",
             f"- isolate: {report['isolate']['kind']} at `{report['isolate']['head'][:12]}` (branch {report['isolate']['branch']})",
             f"- agent args: model={report['agent']['model'] or 'default'} agent={report['agent']['agent'] or 'default'}; timeout {report['timeout_seconds']}s",
             f"- main repo untouched: {report['main_repo']['status_unchanged']}; worktree list restored: {report['main_repo']['worktrees_unchanged']}",
             "", "## Tasks", "",
             "| task | verdict | session | wall s | exit | timed out | requests | tool calls | req errors | req failures | mutations w/d | tally replay/baseline/equal |",
             "|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|"]
    for result in report["tasks"]:
        totals = (result.get("replay") or {}).get("session_totals") or {}
        mutations = totals.get("mutations") or {}
        t = result.get("tally") or {}
        lines.append(
            f"| {result['task_id']} | {result['verdict']} | `{result['session_id']}` | {result.get('wall_seconds')} | "
            f"{result.get('exit_code')} | {'yes' if result.get('timed_out') else 'no'} | {totals.get('requests', '-')} | "
            f"{totals.get('tool_calls', '-')} | {totals.get('request_errors', '-')} | {totals.get('request_failures', '-')} | "
            f"{mutations.get('write', '-')}/{mutations.get('delete', '-')} | {t.get('replay', '-')}/{t.get('baseline', '-')}/{t.get('equal', '-')} |")
    for result in report["tasks"]:
        lines += ["", f"### {result['task_id']}", "",
                  # A report written before the provenance was recorded came from
                  # CLASSIFICATION alone.
                  f"- classification [{result.get('classification_provenance', 'hand-reviewed')}]: "
                  f"{result.get('classification_reason', '-')}", ""]
        if result.get("replay_error"):
            lines += [f"no signals: {result['replay_error']}", ""]
            continue
        provenance = result.get("provenance") or {}
        lines += [f"- models: {provenance.get('models')}; cwd: {provenance.get('meta', {}).get('session_cwd', 'not recorded')}; "
                  f"session tool used: {provenance.get('session_tool_used')}",
                  f"- tools: {provenance.get('tool_names')}",
                  f"- isolate mutated by the agent: {result['isolate'].get('mutated')} ({len(result['isolate'].get('status_after') or [])} status lines); removed: {result['isolate'].get('removed')}",
                  f"- replay warnings: {result['replay'].get('warnings')}", ""]
        baseline = result.get("baseline") or {}
        source_turn = baseline.get("source_turn") or {}
        comparisons = [("vs frozen whole-session source_profile", result.get("deltas"))]
        if source_turn:
            comparisons.append((f"vs source session turn {source_turn.get('turn')}", result.get("deltas_source_turn")))
        for label, deltas in comparisons:
            if not deltas:
                continue
            lines += [f"| metric | baseline ({label}) | replay | delta | pct | direction | favors |",
                      "|---|---:|---:|---:|---:|---|---|"]
            for d in deltas:
                pct = "-" if d["delta_pct"] is None else f"{d['delta_pct']:+.1f}%"
                lines.append(f"| {d['metric']} | {d['baseline']} | {d['replay']} | {d['delta']:+d} | {pct} | {d['direction']} | {d['favors']} |")
            lines.append("")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def cmd_run(tasks, args):
    _, manifest, corpus_info = load_corpus(args.corpus)
    if corpus_info["tasks_sha256"] != manifest.get("tasks_sha256"):
        raise SystemExit("corpus integrity: tasks.jsonl does not match manifest.tasks_sha256")
    selected, _ = resolve_selection(tasks, args)
    binary = describe_binary(args.a_cmd)
    out_dir = args.out or os.path.join(REPO_ROOT, "measurement", "replay", args.stamp)
    os.makedirs(out_dir, exist_ok=True)
    status_before = git("status", "--porcelain").splitlines()
    worktrees_before = worktree_list()
    report = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": corpus_info,
        "binary": binary,
        "rsi_cmd": args.rsi_cmd,
        "isolate": {"kind": "git-clone-detached-head", "head": git("rev-parse", "HEAD").strip(),
                    "branch": git("branch", "--show-current").strip(),
                    "cargo_target_dir": "inside the isolate"},
        "agent": {"model": args.model, "agent": args.agent},
        "timeout_seconds": args.timeout,
        "baseline_turn": args.baseline_turn,
        "tasks": [],
    }
    print(f"replaying {len(selected)} task(s) into {os.path.relpath(out_dir, REPO_ROOT)}", flush=True)
    for index, task in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {task['task_id']} ...", flush=True)
        try:
            result = replay_task(task, args, out_dir, binary)
        except Exception as exc:  # keep going: one failed task must not lose the others
            row = classify(task)
            result = {"task_id": task["task_id"], "verdict": row["verdict"],
                      "classification_provenance": row["provenance"], "classification_reason": row["reason"],
                      "session_id": session_id_for(task["task_id"], args.stamp),
                      "replay": None, "replay_error": f"{type(exc).__name__}: {exc}"}
        report["tasks"].append(result)
        totals = (result.get("replay") or {}).get("session_totals") or {}
        print(f"  session={result['session_id']} exit={result.get('exit_code')} wall={result.get('wall_seconds')}s "
              f"timed_out={result.get('timed_out')} requests={totals.get('requests')} tool_calls={totals.get('tool_calls')}"
              + (f" ERROR={result.get('replay_error')}" if result.get("replay_error") else ""), flush=True)
    status_after = git("status", "--porcelain").splitlines()
    worktrees_after = worktree_list()
    report["main_repo"] = {
        "status_before": status_before, "status_after": status_after,
        "status_unchanged": status_before == status_after,
        "worktrees_before": worktrees_before, "worktrees_after": worktrees_after,
        "worktrees_unchanged": worktrees_before == worktrees_after,
    }
    report["summary"] = {
        "tasks": len(report["tasks"]),
        "with_signals": sum(1 for r in report["tasks"] if r.get("replay")),
        "timed_out": sum(1 for r in report["tasks"] if r.get("timed_out")),
        "total_wall_seconds": round(sum(r.get("wall_seconds") or 0 for r in report["tasks"]), 1),
    }
    report_path = os.path.join(out_dir, "rsi_replay.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    write_summary(report, os.path.join(out_dir, "summary.md"))
    print(f"report: {os.path.relpath(report_path, REPO_ROOT)}")
    print(f"main repo status unchanged: {report['main_repo']['status_unchanged']}; "
          f"worktree list unchanged: {report['main_repo']['worktrees_unchanged']}")
    return 0 if report["summary"]["with_signals"] == len(report["tasks"]) else 1


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------

def load_replay_report(directory, label, parser):
    """One `rsi_replay.json` from a replay run dir; a usage error when it is
    missing, unreadable or not a rsi_replay.v0 report."""
    path = os.path.join(directory, "rsi_replay.json")
    if not os.path.isfile(path):
        parser.error(f"{label}: {directory!r} has no rsi_replay.json")
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError) as exc:
        parser.error(f"{label}: cannot read {path!r}: {exc}")
    if not isinstance(loaded, dict) or loaded.get("schema") != SCHEMA:
        parser.error(f"{label}: {path!r} is not a {SCHEMA} report")
    return loaded


def load_noise_report(target, parser):
    """(path, loaded rsi_noise.v1 report) from a file or a dir holding
    `rsi_noise.json`; a usage error when missing, unreadable or of another
    schema."""
    path = target if os.path.isfile(target) else os.path.join(target, "rsi_noise.json")
    if not os.path.isfile(path):
        parser.error(f"--noise-report: {target!r} is neither a rsi_noise.json file nor a dir holding one")
    try:
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError) as exc:
        parser.error(f"--noise-report: cannot read {path!r}: {exc}")
    overall = loaded.get("overall") if isinstance(loaded, dict) else None
    if not isinstance(loaded, dict) or loaded.get("schema") != NOISE_SCHEMA \
            or not isinstance(overall, dict) or not isinstance(overall.get("metrics"), list):
        parser.error(f"--noise-report: {path!r} is not a {NOISE_SCHEMA} report")
    return path, loaded


def invalid_input(parser, label, func, *func_args, **func_kwargs):
    """Run one verdict-path step; any exception it raises is a usage error.

    A malformed report (duplicate task_id, bad noise row) raises `ValueError`
    with a message of its own; anything unexpected is reported with its type,
    so that no input can end the run with a traceback or with the exit code
    of a verdict.
    """
    try:
        return func(*func_args, **func_kwargs)
    except Exception as exc:  # the verdict path must never raise past here
        detail = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
        parser.error(f"{label}: invalid input: {detail}")


def cmd_noise(args, parser):
    reports = [load_replay_report(directory, "--noise", parser) for directory in args.noise]
    report = invalid_input(parser, "--noise", build_noise_report, reports, args.noise)
    if not report["common_tasks"]:
        parser.error("--noise: the inputs share no task with signals in every directory")
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if not args.out:
        sys.stdout.write(text)
        return noise_exit_code(report)
    os.makedirs(args.out, exist_ok=True)
    report_path = os.path.join(args.out, "rsi_noise.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"report: {os.path.relpath(report_path, REPO_ROOT)}")
    return noise_exit_code(report)


# ---------------------------------------------------------------------------
# A/B verdict
# ---------------------------------------------------------------------------

def cmd_ab(args, parser):
    reports = [load_replay_report(directory, "--ab", parser) for directory in args.ab]
    noise = (None, None) if args.noise_report is None else load_noise_report(args.noise_report, parser)
    expect_diff = [key for group in args.expect_diff for key in group.split(",") if key]
    unknown = sorted(set(expect_diff) - set(AB_FINGERPRINT_KEYS))
    if unknown:
        parser.error(f"--expect-diff: unknown key(s) {', '.join(unknown)}; the compared keys are "
                     + ", ".join(AB_FINGERPRINT_KEYS))
    report = invalid_input(parser, "--ab", build_ab_report, reports, args.ab, noise,
                           args.allow_low_power, expect_diff)
    if not report["tasks"]:
        # A crash is a verdict, not a usage error: a gate that retries on exit
        # 2 would retry a crashed candidate. Only a REGRESS, or a crashed
        # candidate, overrides the usage error; a pair with no signals on
        # either side and no crash stays one.
        if report["verdict"] != "REGRESS" and not report["crashed_tasks"]["candidate"]:
            parser.error("--ab: the two runs share no task with signals in both")
        silent = sorted(str(result.get("task_id")) for result in reports[1].get("tasks") or []
                        if crash_reasons(result) and not replay_signals(result))
        if silent:
            report["reasons"].append("the candidate crashed and has no signals for " + ", ".join(silent)
                                     + "; the two runs share no task with signals in both")
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if not args.out:
        sys.stdout.write(text)
        return ab_exit_code(report)
    os.makedirs(args.out, exist_ok=True)
    report_path = os.path.join(args.out, "rsi_ab.json")
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"report: {os.path.relpath(report_path, REPO_ROOT)}")
    return ab_exit_code(report)


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------

def cmd_selftest(args):
    failures = []

    def check(name, condition):
        print(f"  {'ok  ' if condition else 'FAIL'} {name}")
        if not condition:
            failures.append(name)

    flat = flatten({"requests": 3, "checks": {"failure": 1, "success": 2}, "mutations": {"write": 0, "delete": 0}})
    check("flatten nested keys", flat["checks.failure"] == 1 and flat["mutations.write"] == 0 and flat["requests"] == 3)

    replay = {"requests": 10, "tool_calls": 5, "checks": {"failure": 1, "success": 2}, "mutations": {"write": 0, "delete": 0}}
    baseline = {"requests": 20, "tool_calls": 5, "checks": {"failure": 0, "success": 2}, "mutations": {"write": 4, "delete": 0}}
    rows = {row["metric"]: row for row in compare_totals(replay, baseline, mutating=False)}
    check("lower metric: replay lower favors replay", rows["requests"]["favors"] == "replay" and rows["requests"]["delta"] == -10)
    check("equal metric favors equal", rows["tool_calls"]["favors"] == "equal")
    check("lower metric: replay higher favors baseline", rows["checks.failure"]["favors"] == "baseline")
    check("mutations are lower for a non-mutating task", rows["mutations.write"]["direction"] == "lower" and rows["mutations.write"]["favors"] == "replay")
    check("pct against a zero baseline is null", rows["checks.failure"]["delta_pct"] is None)
    rows_mut = {row["metric"]: row for row in compare_totals(replay, baseline, mutating=True)}
    check("mutations are neutral for a mutating task", rows_mut["mutations.write"]["direction"] == "neutral" and rows_mut["mutations.write"]["favors"] == "n/a")
    check("neutral metrics favor nothing", rows["responses"]["favors"] == "n/a")
    check("every metric direction is covered", set(rows) == set(METRIC_DIRECTIONS))
    # Directed rows: requests, request_errors, request_failures, prompt_tokens,
    # completion_tokens, reasoning_tokens, tool_calls, checks.failure,
    # mutations.write, mutations.delete (10); the rest are neutral.
    check("tally counts only directed rows", tally(list(rows.values())) == {"replay": 2, "baseline": 1, "equal": 7})

    # Noise mode: the spread math and the incomparable-config path, over
    # synthetic in-memory reports.
    row = spread_row([18, 15])
    check("spread: min/max/median/spread over two inputs",
          row["min"] == 15 and row["max"] == 18 and row["median"] == 16.5 and row["spread"] == 3)
    check("spread: pct is relative to the median", row["spread_pct"] == 18.2)
    check("spread: a zero median gives a null pct",
          spread_row([0, 0])["spread_pct"] is None and spread_row([0, 4])["spread_pct"] == 200.0)
    check("spread: a missing observation stays out of the math",
          spread_row([None, 4, None])["n"] == 1 and spread_row([None, None]) is None)
    noise = noise_rows([{"requests": 18, "checks": {"failure": 0}}, {"requests": 15, "extra": 1}])
    check("noise rows: values stay aligned with the inputs, extra metrics sort last",
          [r["metric"] for r in noise] == ["requests", "checks.failure", "extra"]
          and noise[0]["values"] == [18, 15] and noise[1]["values"] == [0, None] and noise[1]["spread"] == 0)

    def noise_input(binary_sha, requests, prompt="prompt-1", task_id="rsi-day-aaaa1111", with_signals=True):
        return {
            "schema": SCHEMA, "generated_at": "2026-12-02T00:00:00+00:00",
            "corpus": {"tasks_sha256": "corpus-1"}, "binary": {"sha256": binary_sha},
            "isolate": {"head": "head-1"}, "agent": {"model": None, "agent": None},
            "tasks": [{"task_id": task_id, "prompt_sha256": prompt,
                       "replay": {"session_totals": {"requests": requests, "tool_calls": 22}} if with_signals else None}],
        }

    first = noise_input("bin-1", 18)
    same = build_noise_report([first, noise_input("bin-1", 15)], ["a", "b"])
    check("noise: identical inputs are comparable and exit 0",
          same["identical_config"] and same["verdict"] == "comparable" and noise_exit_code(same) == 0
          and same["config_differences"] == [] and same["common_tasks"] == ["rsi-day-aaaa1111"])
    check("noise: per-task rows carry the spread math",
          same["tasks"][0]["metrics"][0] == {"metric": "requests", "n": 2, "values": [18, 15], "min": 15,
                                             "max": 18, "median": 16.5, "spread": 3, "spread_pct": 18.2})
    check("noise: overall sums the common tasks per input",
          same["overall"]["metrics"][0]["values"] == [18, 15] and same["overall"]["tasks"] == 1)
    other_binary = build_noise_report([first, noise_input("bin-2", 15)], ["a", "b"])
    check("noise: a differing binary is incomparable, still computed, exit 3",
          not other_binary["identical_config"] and other_binary["verdict"] == "incomparable"
          and other_binary["config_differences"] == ["binary_sha256"]
          and other_binary["tasks"][0]["metrics"][0]["spread"] == 3 and noise_exit_code(other_binary) == 3)
    other_prompt = build_noise_report([first, noise_input("bin-1", 15, prompt="prompt-2")], ["a", "b"])
    check("noise: a differing prompt hash is incomparable", other_prompt["config_differences"] == ["prompt_sha256"])
    disjoint = build_noise_report([first, noise_input("bin-1", 9, task_id="rsi-week-bbbb2222")], ["a", "b"])
    silent = build_noise_report([first, noise_input("bin-1", 9, with_signals=False)], ["a", "b"])
    check("noise: a task absent or silent in one input is excluded",
          disjoint["common_tasks"] == [] and set(disjoint["excluded_tasks"]) == {"rsi-day-aaaa1111", "rsi-week-bbbb2222"}
          and silent["common_tasks"] == []
          and silent["excluded_tasks"]["rsi-day-aaaa1111"]["absent_or_without_signals_in"] == ["b"])

    # A/B mode: the verdict kernel over synthetic in-memory reports. A noise
    # report is (source, report); its rows are (metric, n, spread_pct).
    def ab_totals(**overrides):
        totals = {"requests": 100, "responses": 100, "request_errors": 0, "request_failures": 0,
                  "prompt_tokens": 10000, "cached_prompt_tokens": 5000, "completion_tokens": 2000,
                  "reasoning_tokens": 1000, "tool_calls": 50, "checks": {"success": 0, "failure": 0},
                  "mutations": {"write": 0, "delete": 0}, "tasks": {"total": 0, "integrated": 0},
                  "unscoped_turn0_records": 10}
        totals.update(overrides)
        return totals

    def ab_task(task_id="rsi-day-aaaa1111", wall=100.0, fields=None, **overrides):
        task = {"task_id": task_id, "prompt_sha256": f"prompt-{task_id}", "wall_seconds": wall,
                "verdict": "replay", "exit_code": 0, "timed_out": False,
                "replay": {"session_totals": ab_totals(**overrides)}}
        task.update(fields or {})
        return task

    def ab_report(*tasks, binary_sha="bin-1"):
        return {"schema": SCHEMA, "generated_at": "2026-12-02T00:00:00+00:00",
                "corpus": {"tasks_sha256": "corpus-1"}, "binary": {"sha256": binary_sha},
                "isolate": {"head": "head-1"}, "agent": {"model": None, "agent": None}, "tasks": list(tasks)}

    def ab_noise(*rows):
        return ("synthetic", {"schema": NOISE_SCHEMA, "overall": {"metrics": [
            {"metric": metric, "n": n, "spread_pct": pct} for metric, n, pct in rows]}})

    calibrated = ab_noise(("requests", 3, 18.2), ("tool_calls", 3, 18.2),
                          ("checks.failure", 3, None), ("checks.success", 3, None))

    def ab(base, cand, noise=calibrated, allow=False):
        return build_ab_report([base, cand], ["base", "cand"], noise, allow)

    def ab_row(report, metric, task=None):
        rows = report["overall"]["metrics"] if task is None else report["tasks"][task]["metrics"]
        return {row["metric"]: row for row in rows}[metric]

    def says(report, text):
        return any(text in reason for reason in report["reasons"])

    better = ab(ab_report(ab_task()), ab_report(ab_task(requests=70)))
    check("ab: a cost improvement beyond tolerance is PASS, exit 0",
          better["verdict"] == "PASS" and ab_exit_code(better) == 0 and better["comparable"]
          and better["config_differences"] == [] and says(better, "rsi-day-aaaa1111 requests: 100 -> 70")
          and ab_row(better, "requests", task=0)
          == {"metric": "requests", "base": 100, "cand": 70, "delta": -30, "delta_pct": -30.0,
              "tolerance_abs": 18.2, "tolerance_pct": 18.2, "signal": "improved"})
    worse = ab(ab_report(ab_task()), ab_report(ab_task(requests=130)))
    check("ab: a cost regression beyond tolerance is REGRESS, exit 1",
          worse["verdict"] == "REGRESS" and ab_exit_code(worse) == 1
          and ab_row(worse, "requests", task=0)["signal"] == "regressed" and says(worse, "100 -> 130"))
    guard = ab(ab_report(ab_task()), ab_report(ab_task(checks={"success": 0, "failure": 1})))
    check("ab: a guard increase regresses at zero tolerance",
          guard["verdict"] == "REGRESS" and ab_exit_code(guard) == 1
          and ab_row(guard, "checks.failure", task=0)["signal"] == "guard_regressed"
          and ab_row(guard, "checks.failure", task=0)["tolerance_pct"] == 0.0)
    flat_case = ab(ab_report(ab_task()), ab_report(ab_task(requests=105)))
    check("ab: everything within noise is INCONCLUSIVE, exit 3",
          flat_case["verdict"] == "INCONCLUSIVE" and ab_exit_code(flat_case) == 3
          and ab_row(flat_case, "requests", task=0)["signal"] == "within_noise" and says(flat_case, "within noise"))
    uncalibrated = ab(ab_report(ab_task()), ab_report(ab_task(requests=70)), noise=(None, None))
    check("ab: without a noise report nothing is calibrated: INCONCLUSIVE, exit 3, never PASS",
          uncalibrated["verdict"] == "INCONCLUSIVE" and ab_exit_code(uncalibrated) == 3
          and uncalibrated["noise"] == {"source": None, "allow_low_power": False, "metrics": {}}
          and ab_row(uncalibrated, "requests", task=0)["signal"] == "uncalibrated"
          and says(uncalibrated, "no --noise-report"))
    incomparable = ab(ab_report(ab_task()), ab_report(ab_task(requests=70), binary_sha="bin-2"))
    check("ab: a differing binary is INCOMPARABLE, exit 3, never PASS",
          incomparable["verdict"] == "INCOMPARABLE" and ab_exit_code(incomparable) == 3
          and not incomparable["comparable"] and incomparable["config_differences"] == ["binary_sha256"]
          and says(incomparable, "binary_sha256"))
    weak_floor = ab_noise(("requests", 2, 18.2))
    weak = ab(ab_report(ab_task()), ab_report(ab_task(requests=70)), noise=weak_floor)
    allowed = ab(ab_report(ab_task()), ab_report(ab_task(requests=70)), noise=weak_floor, allow=True)
    check("ab: n<3 cannot drive the verdict without --allow-low-power",
          weak["verdict"] == "INCONCLUSIVE" and ab_exit_code(weak) == 3
          and ab_row(weak, "requests", task=0)["signal"] == "low_power"
          and weak["noise"]["metrics"]["requests"] == {"spread_pct": 18.2, "n": 2, "low_power": True}
          and says(weak, "low power"))
    check("ab: --allow-low-power lets n<3 metrics drive the verdict and is recorded",
          allowed["verdict"] == "PASS" and ab_exit_code(allowed) == 0 and allowed["noise"]["allow_low_power"]
          and ab_row(allowed, "requests", task=0)["signal"] == "improved" and says(allowed, "--allow-low-power"))
    check("ab: a guard increase is judged on a low-power floor too: tolerance 0 needs no calibration",
          ab(ab_report(ab_task()), ab_report(ab_task(checks={"success": 0, "failure": 1})),
             noise=ab_noise(("checks.failure", 2, None)))["verdict"] == "REGRESS")
    loud = ab(ab_report(ab_task()), ab_report(ab_task(tool_calls=500, responses=900)))
    quiet = ab(ab_report(ab_task(tool_calls=500)), ab_report(ab_task()))
    check("ab: descriptive metrics never drive the verdict",
          loud["verdict"] == "INCONCLUSIVE" and quiet["verdict"] == "INCONCLUSIVE"
          and ab_row(loud, "tool_calls", task=0)["signal"] == "regressed"
          and ab_row(quiet, "tool_calls", task=0)["signal"] == "improved")
    progress = ab(ab_report(ab_task()), ab_report(ab_task(checks={"success": 3, "failure": 0})))
    check("ab: a progress improvement is PASS; a progress loss is INCONCLUSIVE, not REGRESS",
          progress["verdict"] == "PASS" and ab_row(progress, "checks.success", task=0)["signal"] == "improved"
          and ab(ab_report(ab_task(checks={"success": 3, "failure": 0})), ab_report(ab_task()))["verdict"] == "INCONCLUSIVE")
    base_two = ab_report(ab_task(), ab_task("rsi-week-bbbb2222", 50.0, requests=40))
    cand_two = ab_report(ab_task(requests=70), ab_task("rsi-week-bbbb2222", 50.0, requests=20))
    summed = ab(base_two, cand_two)
    check("ab: overall sums the common tasks per input before the delta; wall_seconds is a descriptive metric",
          summed["overall"]["tasks"] == 2 and ab_row(summed, "requests")["base"] == 140
          and ab_row(summed, "requests")["cand"] == 90 and ab_row(summed, "requests")["delta_pct"] == -35.7
          and ab_row(summed, "wall_seconds")
          == {"metric": "wall_seconds", "base": 150.0, "cand": 150.0, "delta": 0.0, "delta_pct": 0.0,
              "tolerance_abs": None, "tolerance_pct": None, "signal": "uncalibrated"})
    dropped = ab(base_two, ab_report(ab_task(requests=70)))
    check("ab: a task silent on one side is left out and named",
          [task["task_id"] for task in dropped["tasks"]] == ["rsi-day-aaaa1111"]
          and dropped["overall"]["tasks"] == 1 and says(dropped, "excluded: rsi-week-bbbb2222"))
    check("ab: exit codes map PASS 0, REGRESS 1, INCONCLUSIVE 3, INCOMPARABLE 3",
          [ab_exit_code(r) for r in (better, worse, flat_case, incomparable)] == [0, 1, 3, 3])
    check("ab: every class metric but wall_seconds and crashed_runs is a known metric, and the classes are disjoint",
          set(AB_METRIC_CLASS) - set(METRIC_DIRECTIONS) == {"wall_seconds", "crashed_runs"}
          and len(AB_METRIC_CLASS) == sum(len(metrics) for metrics in AB_CLASSES.values()))
    # `reasoning_tokens` is descriptive: its row is still read against the
    # tolerance, but its improvement never reaches the verdict.
    edge = ab(ab_report(ab_task(reasoning_tokens=14482)), ab_report(ab_task(reasoning_tokens=14417)),
              noise=ab_noise(("reasoning_tokens", 3, 0.4)))
    exact = ab(ab_report(ab_task(requests=1000)), ab_report(ab_task(requests=1050)),
               noise=ab_noise(("requests", 3, 5.0)))
    check("ab: the judgment is on absolute values; a delta equal to the tolerance is within noise",
          ab_row(edge, "reasoning_tokens", task=0)["tolerance_abs"] == 57.928
          and ab_row(edge, "reasoning_tokens", task=0)["signal"] == "improved" and edge["verdict"] == "INCONCLUSIVE"
          and ab_row(exact, "requests", task=0)["tolerance_abs"] == 52.5
          and ab_row(exact, "requests", task=0)["signal"] == "within_noise" and exact["verdict"] == "INCONCLUSIVE")
    # Output volume is descriptive: a drop beyond tolerance is read as
    # `improved` but never drives the verdict, so it cannot earn a PASS.
    leaner = ab(ab_report(ab_task()), ab_report(ab_task(completion_tokens=1000, reasoning_tokens=500)),
                noise=ab_noise(("completion_tokens", 3, 0.4), ("reasoning_tokens", 3, 0.4)))
    check("ab: completion_tokens and reasoning_tokens are descriptive: cheaper output never drives the verdict",
          AB_METRIC_CLASS["completion_tokens"] == "descriptive" and AB_METRIC_CLASS["reasoning_tokens"] == "descriptive"
          and ab_row(leaner, "completion_tokens", task=0)["signal"] == "improved"
          and ab_row(leaner, "reasoning_tokens", task=0)["signal"] == "improved"
          and leaner["verdict"] == "INCONCLUSIVE" and ab_exit_code(leaner) == 3)
    zero = ab_noise(("prompt_tokens", 3, 0.0))
    check("ab: a zero tolerance is exceeded by any nonzero delta",
          ab(ab_report(ab_task()), ab_report(ab_task(prompt_tokens=9999)), noise=zero)["verdict"] == "PASS"
          and ab(ab_report(ab_task()), ab_report(ab_task(prompt_tokens=10001)), noise=zero)["verdict"] == "REGRESS")
    check("ab: an unlisted metric is descriptive: its low-power floor neither blocks PASS nor is named",
          ab(ab_report(ab_task()), ab_report(ab_task(requests=70)),
             noise=ab_noise(("requests", 3, 18.2), ("checks.running", 2, None)))["verdict"] == "PASS")
    clock = ab(ab_report(ab_task(wall=260.6)), ab_report(ab_task(wall=155.4)))
    check("ab: a float delta carries no binary artifact",
          ab_row(clock, "wall_seconds", task=0)["delta"] == -105.2
          and ab_row(clock, "wall_seconds", task=0)["delta_pct"] == -40.4)

    # Regressions D1-D6: each pinned one defect that let --ab report PASS.
    # D1: a crashed candidate, whatever its counters say.
    crashed_cand = ab_task(requests=3, fields={"success": {"exit_code": 1, "timed_out": True}, "verdict": "error"})
    crashed = ab(ab_report(ab_task()), ab_report(crashed_cand))
    top_level = ab(ab_report(ab_task()), ab_report(ab_task(requests=3, fields={"exit_code": 1, "timed_out": True})))
    both = ab(ab_report(ab_task(fields={"exit_code": 2})), ab_report(crashed_cand))
    base_only = ab(ab_report(ab_task(fields={"timed_out": True})), ab_report(ab_task(requests=70)))
    silent_crash = ab(base_two, ab_report(ab_task(requests=70),
                                          {"task_id": "rsi-week-bbbb2222", "verdict": "replay", "exit_code": 1,
                                           "timed_out": True, "replay": None}))
    check("ab D1: a crashed candidate is REGRESS even when its counters look cheaper",
          crashed["verdict"] == "REGRESS" and ab_exit_code(crashed) == 1
          and ab_row(crashed, "crashed_runs", task=0)
          == {"metric": "crashed_runs", "base": 0, "cand": 1, "delta": 1, "delta_pct": None,
              "tolerance_abs": 0.0, "tolerance_pct": 0.0, "signal": "guard_regressed"}
          and crashed["crashed_tasks"]["candidate"] == {"rsi-day-aaaa1111": ["exit_code=1", "timed_out", "verdict=error"]}
          and crashed["crashed_tasks"]["base"] == {} and says(crashed, "crashed_runs")
          and top_level["verdict"] == "REGRESS" and ab_exit_code(top_level) == 1
          and both["verdict"] == "INCONCLUSIVE" and ab_exit_code(both) == 3 and says(both, "crashed run")
          and base_only["verdict"] == "INCONCLUSIVE" and says(base_only, "crashed run: base")
          and silent_crash["verdict"] == "REGRESS" and ab_exit_code(silent_crash) == 1
          and says(silent_crash, "crashed run: candidate rsi-week-bbbb2222"))
    # D2: a guard is judged at tolerance 0 even when the floor lacks its row.
    masked = ab(ab_report(ab_task()), ab_report(ab_task(request_errors=1)), noise=ab_noise(("requests", 3, 18.2)))
    masked_no_report = ab(ab_report(ab_task()), ab_report(ab_task(request_errors=1)), noise=(None, None))
    check("ab D2: a guard increase is REGRESS when the floor lacks its row, and without a noise report",
          masked["verdict"] == "REGRESS" and ab_exit_code(masked) == 1
          and ab_row(masked, "request_errors", task=0)["signal"] == "guard_regressed"
          and ab_row(masked, "request_errors", task=0)["tolerance_pct"] == 0.0
          and "request_errors" not in masked["noise"]["metrics"] and says(masked, "request_errors")
          and masked_no_report["verdict"] == "REGRESS" and ab_exit_code(masked_no_report) == 1
          and ab(ab_report(ab_task()), ab_report(ab_task(mutations={"write": 1, "delete": 0})))["verdict"] == "REGRESS")
    # D4: a cost or progress metric on one side only, or moved without a floor row.
    base_missing, cand_missing = ab_task(), ab_task()
    del base_missing["replay"]["session_totals"]["requests"]
    del cand_missing["replay"]["session_totals"]["requests"]
    missing_base = ab(ab_report(base_missing), ab_report(ab_task(requests=45)))
    missing_cand = ab(ab_report(ab_task(requests=70)), ab_report(cand_missing))
    moved_unfloored = ab(ab_report(ab_task()), ab_report(ab_task(requests=70, prompt_tokens=9000)),
                         noise=ab_noise(("requests", 3, 18.2)))
    check("ab D4: a cost metric present on one side only is INCONCLUSIVE, exit 3, naming the metric",
          missing_base["verdict"] == "INCONCLUSIVE" and ab_exit_code(missing_base) == 3
          and ab_row(missing_base, "requests", task=0)["signal"] == "no_data"
          and says(missing_base, "unjudgeable") and says(missing_base, "requests")
          and missing_cand["verdict"] == "INCONCLUSIVE" and ab_exit_code(missing_cand) == 3
          and says(missing_cand, "unjudgeable") and says(missing_cand, "requests"))
    check("ab: a cost metric that moved without a floor row is INCONCLUSIVE; one that did not move is noted, not judged",
          moved_unfloored["verdict"] == "INCONCLUSIVE" and ab_exit_code(moved_unfloored) == 3
          and ab_row(moved_unfloored, "prompt_tokens", task=0)["signal"] == "uncalibrated"
          and says(moved_unfloored, "unjudgeable") and says(moved_unfloored, "prompt_tokens")
          and says(better, "not judged (no entry in the noise report, and unchanged)")
          and says(better, "descriptive (never drives the verdict"))
    # D6: the tolerance and the delta share one basis, so the roles can swap.
    def real_pair(requests):
        return ab_report(ab_task(requests=requests, responses=requests, tool_calls=22, prompt_tokens=753066,
                                 cached_prompt_tokens=639104, completion_tokens=20100, reasoning_tokens=14400,
                                 unscoped_turn0_records=36, wall=260.6))

    pair_floor = ab_noise(("requests", 3, 18.2))
    forward = build_ab_report([real_pair(18), real_pair(15)], ["B", "C"], pair_floor, False)
    backward = build_ab_report([real_pair(15), real_pair(18)], ["C", "B"], pair_floor, False)
    loud_forward = build_ab_report([real_pair(18), real_pair(23)], ["B", "C"], pair_floor, False)
    loud_backward = build_ab_report([real_pair(23), real_pair(18)], ["C", "B"], pair_floor, False)
    check("ab D6: tolerance is symmetric: --ab B C and --ab C B judge the real pair alike",
          forward["verdict"] == backward["verdict"] == "INCONCLUSIVE"
          and ab_exit_code(forward) == ab_exit_code(backward) == 3
          and ab_row(forward, "requests", task=0)["signal"] == ab_row(backward, "requests", task=0)["signal"] == "within_noise"
          and ab_row(forward, "requests", task=0)["tolerance_abs"] == ab_row(backward, "requests", task=0)["tolerance_abs"] == 3.276
          and ab_row(forward, "requests", task=0)["delta_pct"] == -16.7
          and ab_row(backward, "requests", task=0)["delta_pct"] == 20.0
          and ab_row(forward, "requests", task=0)["tolerance_pct"] == 18.2
          and ab_row(backward, "requests", task=0)["tolerance_pct"] == 21.8
          and loud_forward["verdict"] == "REGRESS" and loud_backward["verdict"] == "PASS"
          and ab_row(loud_forward, "requests", task=0)["signal"] == "regressed"
          and ab_row(loud_backward, "requests", task=0)["signal"] == "improved")
    # --expect-diff: a listed differing key is compared; an unlisted one is not.
    rebuilt = build_ab_report([ab_report(ab_task()), ab_report(ab_task(requests=70), binary_sha="bin-2")],
                              ["base", "cand"], calibrated, False, ["binary_sha256"])
    check("ab: --expect-diff lets a listed differing key be compared and echoes it as expected_diffs",
          rebuilt["verdict"] == "PASS" and rebuilt["comparable"] and rebuilt["expected_diffs"] == ["binary_sha256"]
          and rebuilt["unexpected_diffs"] == [] and rebuilt["config_differences"] == ["binary_sha256"]
          and not rebuilt["identical_config"] and incomparable["unexpected_diffs"] == ["binary_sha256"]
          and build_ab_report([ab_report(ab_task()), ab_report(ab_task(requests=70), binary_sha="bin-2")],
                              ["base", "cand"], calibrated, False, ["model"])["verdict"] == "INCOMPARABLE")
    # wall_seconds: --noise emits it, as a descriptive row that never drives.
    noise_wall = build_noise_report([ab_report(ab_task(wall=260.6)), ab_report(ab_task(wall=155.4))], ["a", "b"])
    clock_floored = ab(ab_report(ab_task(wall=260.6)), ab_report(ab_task(wall=155.4)), noise=("synthetic", noise_wall))
    check("noise: wall_seconds is emitted as a descriptive row and never drives an A/B verdict",
          ab_row(noise_wall, "wall_seconds")["values"] == [260.6, 155.4]
          and noise_wall["descriptive"] == ["completion_tokens", "reasoning_tokens", "responses",
                                            "tasks.total", "tool_calls", "wall_seconds"]
          and AB_METRIC_CLASS["wall_seconds"] == "descriptive"
          and clock_floored["verdict"] == "INCONCLUSIVE"
          and not any("wall_seconds" in reason for reason in clock_floored["reasons"]))

    def exit_code_of(argv):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            try:
                return main(argv)
            except SystemExit as exc:
                return exc.code

    check("ab: usage errors exit 2 (mode conflict, missing CAND_DIR, flags without --ab, unreadable dir)",
          exit_code_of(["--ab", "base", "cand", "--noise", "x", "y"]) == 2
          and exit_code_of(["--ab", "base"]) == 2
          and exit_code_of(["--noise", "x", "y", "--noise-report", "z"]) == 2
          and exit_code_of(["--allow-low-power", "--list"]) == 2
          and exit_code_of(["--ab", os.path.join(REPO_ROOT, "no-such-dir"), os.path.join(REPO_ROOT, "no-such-dir")]) == 2)

    # The CLI path, with real run dirs: what the exit code and the message are.
    def cli_ab(noise_rows, base=None, cand=None, extra=(), sink=None):
        scratch = tempfile.mkdtemp(prefix=f"{SESSION_PREFIX}-selftest-ab-")
        try:
            dirs = []
            for role, report in (("base", base or ab_report(ab_task())), ("cand", cand or ab_report(ab_task(requests=70)))):
                directory = os.path.join(scratch, role)
                os.makedirs(directory)
                with open(os.path.join(directory, "rsi_replay.json"), "w", encoding="utf-8") as handle:
                    json.dump(report, handle)
                dirs.append(directory)
            argv = ["--ab", *dirs, *extra]
            if noise_rows is not None:
                noise_path = os.path.join(scratch, "rsi_noise.json")
                with open(noise_path, "w", encoding="utf-8") as handle:
                    json.dump({"schema": NOISE_SCHEMA, "overall": {"metrics": noise_rows}}, handle)
                argv += ["--noise-report", noise_path]
            err, out = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                try:
                    code = main(argv)
                except SystemExit as exc:
                    code = exc.code
            if sink is not None:
                sink.append(out.getvalue())
            return code, err.getvalue()
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    good_floor = [{"metric": "requests", "n": 3, "spread_pct": 18.2}]
    code_ok, _ = cli_ab(good_floor)
    # D3: a malformed noise row is invalid input, never a traceback or a REGRESS.
    no_metric, missing_key = cli_ab([{"n": 3, "spread_pct": 18.2}])
    text_spread, bad_type = cli_ab([{"metric": "requests", "n": 3, "spread_pct": "abc"}])
    negative, negative_msg = cli_ab([{"metric": "requests", "n": 3, "spread_pct": -5}])
    repeated, repeated_msg = cli_ab(good_floor + [{"metric": "requests", "n": 3, "spread_pct": 1.0}])
    not_finite, nan_msg = cli_ab([{"metric": "requests", "n": 3, "spread_pct": float("nan")}])
    bad_n, n_msg = cli_ab([{"metric": "requests", "n": "3", "spread_pct": 18.2}])
    broken, broken_msg = cli_ab(good_floor, cand=ab_report("not-a-task"))
    check("ab D3: a malformed noise row exits 2 naming the row index and field, never a traceback",
          code_ok == 0 and (no_metric, text_spread, negative, repeated, not_finite, bad_n, broken) == (2,) * 7
          and "metrics[0]" in missing_key and "`metric`" in missing_key
          and "metrics[0]" in bad_type and "`spread_pct`" in bad_type
          and "metrics[0]" in negative_msg and "-5" in negative_msg
          and "metrics[1]" in repeated_msg and "more than once" in repeated_msg
          and "metrics[0]" in nan_msg and "`spread_pct`" in nan_msg
          and "metrics[0]" in n_msg and "`n`" in n_msg
          and "invalid input" in broken_msg
          and not any("Traceback" in message for message in (missing_key, bad_type, negative_msg, repeated_msg,
                                                              nan_msg, n_msg, broken_msg)))
    # D5: a repeated task_id inside one run is invalid input naming the id.
    duplicate = ab_report(ab_task(), ab_task(requests=500))
    dup_code, dup_msg = cli_ab(good_floor, base=duplicate)
    try:
        build_noise_report([duplicate, ab_report(ab_task())], ["base", "cand"])
        noise_dup = None
    except ValueError as exc:
        noise_dup = str(exc)
    check("ab D5: a duplicate task_id in one run exits 2 naming the id",
          dup_code == 2 and "rsi-day-aaaa1111" in dup_msg and "invalid input" in dup_msg
          and "Traceback" not in dup_msg and noise_dup is not None and "rsi-day-aaaa1111" in noise_dup)
    rebuilt_code, _ = cli_ab(good_floor, cand=ab_report(ab_task(requests=70), binary_sha="bin-2"),
                             extra=("--expect-diff", "binary_sha256"))
    unlisted_code, _ = cli_ab(good_floor, cand=ab_report(ab_task(requests=70), binary_sha="bin-2"))
    unknown_key, unknown_msg = cli_ab(good_floor, extra=("--expect-diff", "binary.sha256"))
    check("ab: --expect-diff on the CLI compares a rebuilt binary; an unlisted or unknown key does not",
          rebuilt_code == 0 and unlisted_code == 3 and unknown_key == 2 and "unknown key" in unknown_msg
          and exit_code_of(["--expect-diff", "binary_sha256", "--list"]) == 2)
    # X4: `timed_out` is read by truthiness, so a non-bool flag cannot pass.
    int_timeout = ab(ab_report(ab_task()), ab_report(ab_task(requests=70, fields={"timed_out": 1})))
    zero_timeout = ab(ab_report(ab_task()), ab_report(ab_task(requests=70, fields={"timed_out": 0})))
    string_exit = crash_reasons({"exit_code": "0", "timed_out": False})
    check("ab X4: a truthy non-bool timed_out is a timeout crash; a numeric 0 is not",
          int_timeout["verdict"] == "REGRESS" and ab_exit_code(int_timeout) == 1
          and int_timeout["crashed_tasks"]["candidate"] == {"rsi-day-aaaa1111": ["timed_out=1"]}
          and zero_timeout["verdict"] == "PASS" and ab_exit_code(zero_timeout) == 0
          and zero_timeout["crashed_tasks"]["candidate"] == {}
          and crash_reasons({"exit_code": 0, "timed_out": False}) == []
          and crash_reasons({"exit_code": 0, "timed_out": "false"}) == ["timed_out='false'"]
          and string_exit == ["exit_code='0'"])
    # X6: a candidate that crashed leaving no signals is a REGRESS, not a usage error.
    silent = ab_report(ab_task(fields={"replay": None, "exit_code": 1}))
    sink = []
    silent_code, silent_err = cli_ab(good_floor, cand=silent, sink=sink)
    silent_report = json.loads(sink[0]) if sink else {}
    both_silent = ab_report(ab_task(fields={"replay": None}))
    both_code, both_err = cli_ab(good_floor, base=both_silent, cand=both_silent)
    check("ab X6: a candidate whose only task crashed with no signals exits 1 REGRESS, not 2",
          silent_code == 1 and "Traceback" not in silent_err and silent_report.get("verdict") == "REGRESS"
          and silent_report.get("tasks") == []
          and any("the candidate crashed and has no signals for rsi-day-aaaa1111" in reason
                  for reason in silent_report.get("reasons", []))
          and any("crashed run: candidate rsi-day-aaaa1111" in reason for reason in silent_report.get("reasons", []))
          and both_code == 2 and "share no task with signals in both" in both_err)

    check("session id is sanitized and bounded",
          session_id_for("rsi-day-2d5922a0", "20261202-1700") == "rsi-replay-rsi-day-2d5922a0-20261202-1700"
          and len(session_id_for("x" * 200, "s")) <= 128)
    tasks = [{"task_id": "rsi-day-aaaa1111"}, {"task_id": "rsi-week-bbbb2222"}]
    check("unique fragment selects one task", select_tasks(tasks, ["aaaa1111"])[0]["task_id"] == "rsi-day-aaaa1111")
    check("ambiguous fragment is refused", raises_system_exit(select_tasks, tasks, ["rsi"]))
    check("unknown fragment is refused", raises_system_exit(select_tasks, tasks, ["zzzz"]))

    corpus_tasks, _, _ = load_corpus(os.path.join(REPO_ROOT, "measurement", "corpus"))
    ids = {task["task_id"] for task in corpus_tasks}
    check("every corpus task is classified", ids == set(CLASSIFICATION))
    check("every verdict is known", all(entry["verdict"] in VERDICTS for entry in CLASSIFICATION.values()))
    check("unsafe implies mutating", all(entry["mutating"] for entry in CLASSIFICATION.values() if entry["verdict"] == "unsafe"))
    check("replay implies non-mutating and self-contained",
          all(not entry["mutating"] and entry["self_contained"] for entry in CLASSIFICATION.values() if entry["verdict"] == "replay"))
    check("needs_image follows asset_deps",
          all(classify(task)["needs_image"] == bool(task.get("asset_deps")) for task in corpus_tasks))
    check("every prompt hash matches its text",
          all(task["prompt_sha256"] == hashlib.sha256(task["prompt"].encode("utf-8")).hexdigest() for task in corpus_tasks))

    # Derived classification: a task CLASSIFICATION does not list is read off
    # its frozen record, and every gap in that record fails closed.
    def profile(write=0, delete=0, warnings=()):
        return {"schema": "rsi_signals.v1", "generated_at": None, "warnings": list(warnings),
                "session_totals": {"mutations": {"write": write, "delete": delete}}}

    def unlisted(task_id="rsi-day-cccc3333", **fields):
        task = {"task_id": task_id, "tier": "day", "title": "irrelevant", "replay_class": "knowledge",
                "has_urls": False, "asset_deps": [], "source_profile": profile()}
        task.update(fields)
        return task

    def derived(task):
        row = classify(task)
        return row["verdict"], row["provenance"], row["reason"]

    plain = classify(unlisted())
    check("derive: an unlisted id resolves to replay, with a reason and provenance derived",
          derived(unlisted()) == ("replay", DERIVED, "no tool-mediated write was logged and replay_class is knowledge")
          and plain["mutating"] is False and plain["self_contained"] is True and plain["needs_image"] is False)
    check("derive: local_repo is replay too; external and mixed are unreplayable",
          classify(unlisted(replay_class="local_repo"))["verdict"] == "replay"
          and [classify(unlisted(replay_class=name))["verdict"] for name in ("external", "mixed")]
          == ["unreplayable"] * 2
          and "outside the isolate" in classify(unlisted(replay_class="mixed"))["reason"])
    writer = classify(unlisted(source_profile=profile(write=3)))
    deleter = classify(unlisted(source_profile=profile(delete=1), replay_class="external"))
    check("derive: a logged write or delete is unsafe and mutating, whatever the class",
          writer["verdict"] == "unsafe" and writer["mutating"] is True and writer["self_contained"] is False
          and writer["reason"] == "the source session logged 3 write(s) and 0 delete(s)"
          and deleter["verdict"] == "unsafe" and deleter["mutating"] is True)
    no_profile = classify(unlisted(source_profile=None))
    no_totals = classify(unlisted(source_profile={"schema": "rsi_signals.v1", "warnings": []}))
    text_count = unlisted(source_profile=profile())
    text_count["source_profile"]["session_totals"]["mutations"]["write"] = "0"
    negative = classify(unlisted(source_profile=profile(delete=-1)))
    check("derive: a missing profile, missing mutations or a malformed counter is unreplayable, never replay",
          [row["verdict"] for row in (no_profile, no_totals, classify(text_count), negative)]
          == ["unreplayable"] * 4
          and all(row["provenance"] == DERIVED and row["reason"] for row in (no_profile, no_totals))
          and "source_profile is missing" in no_profile["reason"]
          and "not a pair of counts" in classify(text_count)["reason"])
    no_log = classify(unlisted(source_profile=profile(warnings=["missing <assets>/mutation_log.jsonl"])))
    other_warning = classify(unlisted(source_profile=profile(warnings=["missing <assets>/stream_outcomes.jsonl"])))
    check("derive: a missing mutation log refuses the zero counters; an unrelated warning does not",
          no_log["verdict"] == "unreplayable" and "missing mutation log" in no_log["reason"]
          and other_warning["verdict"] == "replay")
    image = "attachments/2ba1ff4b-8f7c-47e9-a0e3-14b1a20fd716/image.png"
    archived = classify(unlisted(asset_deps=[image], asset_files=[{"path": image, "sha256": "ab" * 32, "bytes": 1}]))
    lost = classify(unlisted(asset_deps=[image]))
    check("derive: an attachment is degraded whether archived or not, and sets needs_image",
          archived["verdict"] == lost["verdict"] == "degraded"
          and "does not pass to the turn" in archived["reason"] and "not archived" in lost["reason"]
          and archived["needs_image"] is True and lost["needs_image"] is True
          and archived["mutating"] is False and archived["self_contained"] is False)
    check("derive: an unknown or missing class is unreplayable; a self-contained class with a URL is contradictory",
          classify(unlisted(replay_class="mystery"))["verdict"] == "unreplayable"
          and "not one of" in classify(unlisted(replay_class="mystery"))["reason"]
          and classify(unlisted(replay_class=None))["verdict"] == "unreplayable"
          and classify(unlisted(has_urls=True))["verdict"] == "unreplayable"
          and "carries a URL" in classify(unlisted(has_urls=True))["reason"])
    check("derive: the id and the title are not read",
          classify(unlisted(task_id="rsi-week-ffff0000", title="delete every file on this machine"))["verdict"] == "replay")
    hand = next(task for task in corpus_tasks if task["task_id"] == "rsi-day-049f9fb9")
    check("hand entry still wins: 5 logged writes do not make a hand-reviewed replay unsafe",
          classify(hand)["verdict"] == "replay" and classify(hand)["provenance"] == HAND_REVIEWED
          and derive_classification(hand)["verdict"] == "unsafe")

    # --list: a hand-reviewed corpus keeps its legacy row shape, and
    # --provenance names the provenance of every row.
    def list_rows(extra):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["--list", "--jsonl", "--corpus", os.path.join(REPO_ROOT, "measurement", "corpus"), *extra])
        return code, [json.loads(line) for line in out.getvalue().splitlines()]

    legacy_keys = {"has_urls", "mutating", "needs_image", "reason", "replay_class", "self_contained",
                   "task_id", "tier", "verdict"}
    code, rows = list_rows([])
    code_prov, rows_prov = list_rows(["--provenance"])
    check("list: a hand-reviewed corpus keeps its legacy row shape; --provenance names every row",
          code == 0 and len(rows) == 16 and all(set(row) == legacy_keys for row in rows)
          and code_prov == 0 and all(row["provenance"] == HAND_REVIEWED for row in rows_prov)
          and [{k: v for k, v in row.items() if k != "provenance"} for row in rows_prov] == rows
          and exit_code_of(["--provenance", "--selftest"]) == 2)

    # Every corpus under measurement/ resolves, hand-reviewed or derived, and
    # every row keeps the table's invariants.
    corpora = [load_corpus(os.path.dirname(path))[0]
               for path in sorted(glob.glob(os.path.join(REPO_ROOT, "measurement", "corpus*", "tasks.jsonl")))]
    every_row = [classify(task) for tasks in corpora for task in tasks]
    check("every task of every measurement/corpus* resolves to a known verdict, a reason and a provenance",
          bool(corpora) and all(row["verdict"] in VERDICTS and row["reason"]
                                and row["provenance"] in (HAND_REVIEWED, DERIVED) for row in every_row))
    check("every row keeps the table's invariants: unsafe is mutating, replay is non-mutating and "
          "self-contained, needs_image follows asset_deps",
          all(row["mutating"] for row in every_row if row["verdict"] == "unsafe")
          and all(not row["mutating"] and row["self_contained"] for row in every_row if row["verdict"] == "replay")
          and all(row["needs_image"] == bool(task.get("asset_deps"))
                  for tasks in corpora for task in tasks for row in (classify(task),)))

    # Launcher normalization: a str is one argv element (the path may contain
    # spaces), a list or tuple is copied, and an empty launcher is refused.
    check("launcher: a str is one argv element",
          launcher_argv("scripts/rsi.sh") == ["scripts/rsi.sh"]
          and launcher_argv("/tmp/rsi dir/rsi.sh") == ["/tmp/rsi dir/rsi.sh"])
    launcher = ["bash", "scripts/rsi.sh"]
    copied = launcher_argv(launcher)
    check("launcher: a list or tuple is copied",
          copied == launcher and copied is not launcher and launcher_argv(tuple(launcher)) == launcher)
    check("launcher: empty is refused",
          raises_system_exit(launcher_argv, "") and raises_system_exit(launcher_argv, [])
          and raises_system_exit(launcher_argv, ()))

    # Refusal by classification is unchanged: only `replay` runs by default.
    def selection(task_id, allow):
        return resolve_selection([task for task in corpus_tasks if task["task_id"] == task_id],
                                 argparse.Namespace(task=[task_id], allow=allow))

    check("an unsafe task is refused without --allow unsafe",
          raises_system_exit(selection, "rsi-day-18aaa8a3", [])
          and len(selection("rsi-day-18aaa8a3", ["unsafe"])[0]) == 1)
    check("a replay task runs by default", len(selection("rsi-day-2d5922a0", [])[0]) == 1)

    # Interrupt cleanup, with a real child in its own session and a real
    # signal: the child sends SIGTERM to this process once it runs, so the
    # signal lands while run_turn waits for it.
    install_interrupt_handlers()
    scratch = tempfile.mkdtemp(prefix=f"{SESSION_PREFIX}-selftest-turn-")
    marker = os.path.join(scratch, "child.pid")
    child = (
        "import os, signal, sys, time\n"
        "with open(sys.argv[1], 'w') as handle:\n"
        "    handle.write(str(os.getpid()))\n"
        "os.kill(os.getppid(), signal.SIGTERM)\n"
        "time.sleep(60)\n"
    )
    signum = None
    try:
        run_turn([sys.executable, "-c", child, marker], scratch, 60, {},
                 os.path.join(scratch, "stdout.txt"), os.path.join(scratch, "stderr.txt"))
    except Interrupted as exc:
        signum = exc.signum
    check("interrupt: run_turn unwinds with Interrupted", signum == signal.SIGTERM)
    with open(marker) as handle:
        child_pid = int(handle.read())
    try:
        os.kill(child_pid, 0)
        child_alive = True
    except ProcessLookupError:
        child_alive = False
    check("interrupt: the agent's process group is killed", not child_alive)
    shutil.rmtree(scratch, ignore_errors=True)

    # Isolate construction: a BaseException at any step after the temp dir
    # exists (rev-parse included) must remove the temp dir. `git` is replaced
    # so no real clone runs here.
    pattern = os.path.join(tempfile.gettempdir(), f"{SESSION_PREFIX}-selftest-isolate-*")
    before = set(glob.glob(pattern))
    real_git = git
    for failing_step in ("rev-parse", "clone"):
        def failing_git(*args, **kwargs):
            if args[0] == failing_step:
                raise Interrupted(signal.SIGTERM)
            return real_git(*args, **kwargs)
        globals()["git"] = failing_git
        try:
            Isolate("selftest-isolate")
            unwound = False
        except Interrupted:
            unwound = True
        finally:
            globals()["git"] = real_git
        check(f"isolate: an interrupt during {failing_step} unwinds", unwound)
    check("isolate: the temp dir is removed after an interrupt", set(glob.glob(pattern)) == before)

    print(f"\n{len(failures)} failure(s)")
    return 1 if failures else 0


def raises_system_exit(func, *func_args):
    try:
        func(*func_args)
    except SystemExit:
        return True
    return False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="print the classification of every task")
    mode.add_argument("--dry-run", action="store_true", help="validate the wiring offline (no model call)")
    mode.add_argument("--run", action="store_true", help="replay the selected tasks (real agent turns)")
    mode.add_argument("--noise", action="store", nargs="+", metavar="DIR",
                      help="measure the run-to-run spread across replay report dirs of one configuration (offline)")
    mode.add_argument("--ab", action="store", nargs=2, metavar=("BASE_DIR", "CAND_DIR"),
                      help="paired per-task verdict of a candidate replay dir against a base one, judged against a "
                           "--noise-report (offline)")
    mode.add_argument("--selftest", action="store_true", help="offline checks of the pure logic")
    parser.add_argument("--noise-report", metavar="FILE_OR_DIR",
                        help="with --ab: a rsi_noise.json file or a dir holding one, as the noise floor")
    parser.add_argument("--allow-low-power", action="store_true",
                        help="with --ab: let metrics whose noise floor rests on fewer than 3 inputs drive the verdict")
    parser.add_argument("--expect-diff", action="append", default=[], metavar="KEY[,KEY ...]",
                        help="with --ab: a configuration key that may differ between the two runs and still be "
                             "compared (repeatable, comma-separated): " + ", ".join(AB_FINGERPRINT_KEYS))
    parser.add_argument("--task", action="append", default=[], metavar="ID", help="task id or unique fragment; repeatable")
    parser.add_argument("--allow", action="append", default=[], choices=VERDICTS[1:], metavar="VERDICT",
                        help="also run tasks with this verdict (default: replay only)")
    parser.add_argument("--corpus", default=CORPUS_DIR, metavar="DIR")
    parser.add_argument("--a-cmd", default=DEFAULT_A_CMD, help="agent binary (default: %(default)s)")
    parser.add_argument("--rsi-cmd", default=DEFAULT_RSI_CMD, help="rsi_signals launcher (default: %(default)s)")
    parser.add_argument("--out", metavar="DIR",
                        help="report directory (default: measurement/replay/<stamp>; with --noise: write rsi_noise.json, "
                             "with --ab: rsi_ab.json there instead of stdout)")
    parser.add_argument("--stamp", default=datetime.now().strftime("%Y%m%d-%H%M%S"), help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=int, default=600, help="per-turn wall-clock limit (default: %(default)s)")
    parser.add_argument("--model", help="pass --model to the agent (default: the agent's default)")
    parser.add_argument("--agent", help="pass --agent to the agent (default: the runtime default)")
    parser.add_argument("--baseline-turn", type=int, metavar="N",
                        help="also read turn N of the source session as a narrower baseline (while it exists)")
    parser.add_argument("--jsonl", action="store_true", help="with --list: one JSON object per task")
    parser.add_argument("--provenance", action="store_true",
                        help="with --list: name the provenance of every row (a hand-reviewed row otherwise keeps "
                             "its legacy shape)")
    args = parser.parse_args(argv)

    if args.provenance and not args.list:
        parser.error("--provenance goes with --list")

    # --noise and --ab read finished reports only: neither needs the corpus.
    if args.ab is not None:
        return cmd_ab(args, parser)
    if args.noise_report or args.allow_low_power or args.expect_diff:
        parser.error("--noise-report, --allow-low-power and --expect-diff go with --ab")
    if args.noise is not None:
        if len(args.noise) < 2:
            parser.error("--noise needs at least two report directories")
        return cmd_noise(args, parser)
    tasks, _, _ = load_corpus(args.corpus)
    if args.selftest:
        return cmd_selftest(args)
    if args.list:
        return cmd_list(tasks, args)
    if not args.task:
        parser.error("--dry-run and --run need at least one --task")
    # An isolate and an agent process group may exist from here on.
    install_interrupt_handlers()
    try:
        if args.dry_run:
            return cmd_dry_run(tasks, args)
        if args.run:
            return cmd_run(tasks, args)
    except Interrupted as exc:
        print(f"rsi_replay: interrupted by {exc}", file=sys.stderr)
        return 128 + exc.signum
    parser.error("choose one of --list, --dry-run, --run, --noise, --ab, --selftest")


if __name__ == "__main__":
    sys.exit(main())
