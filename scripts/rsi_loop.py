#!/usr/bin/env python3
"""Autonomous RSI loop driver: one complete iteration, no human in the loop.

Purpose
-------
Run one recursion step of recursive self-improvement (RSI) end to end and
leave an auditable record behind: take a candidate change (a unified diff
and/or a commit, or with --propose one the agent writes itself), build it in
isolation, measure it against the current binary with `scripts/rsi_replay.py`,
decide KEEP / REJECT / INVALID / INCONCLUSIVE from the `--ab` exit code, and
append the decision to `measurement/loop/ledger.jsonl`. Nothing is ever
committed, pushed or checked out in the main tree.

The ledger is also read back on every run: the decided patches are refused as
duplicates (--allow-repeat overrides) and the newest ones are shown to the
proposer, so a rerun cannot silently re-measure what was already judged. A
--propose iteration also records what its proposer said last and which files
it touched (proposal_record), and the next prompt shows an excerpt of each:
the outcome alone never says what the attempt was about, which is how a rerun
repeats an idea instead of choosing another.

State machine (one iteration)
-----------------------------
  PREFLIGHT   read-only; fails closed (see below)
  BASELINE    the baseline binary must be attributable to HEAD: one that
              predates HEAD is INVALID here (exit 2, aborted_in baseline)
              unless --rebuild-baseline rebuilds it from the main tree or
              --allow-stale-baseline accepts it (recorded as stale_baseline)
  PROPOSE     only with --propose: the agent binary itself (--proposer-cmd)
              writes the candidate. It runs non-interactively inside the
              isolate clone (cwd = isolate, own session, --propose-timeout,
              --propose-model / --propose-agent, else the replay's --model /
              --agent) with scripts/rsi_proposer_prompt.md as its instruction,
              rendered from the replayed tasks and the metric classes. Its
              uncommitted change is the candidate: CANDIDATE captures it
              exactly as an external patch. A proposer that exits non-zero, times out or
              changes nothing is INVALID here (exit 2, aborted_in propose): no
              candidate was captured, so nothing is built, replayed or compared.
              Right after the proposer stops, whatever the outcome, the paths
              `git status` lists in the isolate and its last reply are captured
              for the record (proposal_record)
  CANDIDATE   isolated clone under measurement/loop/<stamp>/isolate,
              patch applied there, full candidate delta saved as
              candidate.diff (`git diff --cached --binary <main HEAD>`);
              an empty candidate.diff from an external candidate ends the
              iteration here as INCONCLUSIVE (exit 3, aborted_in candidate):
              both sides are the same source, so nothing is built, replayed
              or compared
  BUILD       `cargo build --release` inside the isolate; log in build.log
  MEASURE     two replays with identical corpus, timeout, model and agent:
              baseline (main tree binary) and candidate (isolated binary)
  DECIDE      `rsi_replay.py --ab BASE CAND --noise-report FLOOR
              --expect-diff binary_sha256,head`
              exit 0 KEEP, 1 REJECT, 2 INVALID, 3 INCONCLUSIVE
  RAISE       only on INCONCLUSIVE with --raise-power: rerun each side up to
              --max-rounds rounds, rebuild the floor from the BASELINE rounds
              only, re-decide per round and aggregate (any INVALID wins, then
              any REJECT, KEEP only when every round passes, else INCONCLUSIVE)
  RECORD      one JSON line in measurement/loop/ledger.jsonl and
              measurement/loop/<stamp>/decision.json
  APPLY       only with --apply-on-keep (default OFF) and only on KEEP:
              `git apply` candidate.diff to the main tree, refused when the
              main tree is dirty; the paths it changed are printed and
              recorded (applied_paths). A failed apply is an ABORT (exit 2)
              with the record kept, never a silent exit 0

Exit codes of this driver mirror the decision: 0 KEEP, 1 REJECT, 2 INVALID or
ABORT (preflight, baseline, build, guardrail) or usage, 3 INCONCLUSIVE. `--dry-run`
exits 0 when every preflight check passes and 2 otherwise; it writes nothing.

Guardrails (enforced in code, each pinned by a --selftest check)
----------------------------------------------------------------
- git: `commit`, `push`, `reset`, `stash`, `rebase`, `merge`, `revert`,
  `restore`, `switch`, `clean`, `worktree`, `fetch`, `pull`, `branch`, `tag`,
  `add`, `rm`, `mv` are refused everywhere. `checkout` is refused unless it is
  `checkout --detach` run inside the isolate. `apply`, `add`, `remote` and
  `clone` are refused outside the isolate; the only `apply` on the main tree
  is the gated APPLY step. Anything not explicitly allowed is refused.
- writes: every file this driver creates goes through `guard_write`, which
  only accepts paths under measurement/loop/.
- main tree: `git status --porcelain -uall` is snapshotted at preflight and
  re-checked after every phase; any change outside measurement/loop/ aborts
  the iteration. HEAD is re-checked at the end.
- decisions: derived from the `--ab` exit code alone; 2 and 3 (and any
  unknown code) are never KEEP. A replay run that exits non-zero makes the
  iteration INVALID before `--ab` is consulted. Source identity is judged
  by the source delta (HEAD + candidate.diff sha + rsi_replay.py sha +
  corpus tasks sha, recorded as `source_identity`), never by binary bytes:
  an empty candidate.diff is INCONCLUSIVE before any build or replay, and
  the binary shas are recorded but never compared. A baseline binary that
  predates HEAD is INVALID at the baseline stage: the A/B would not be HEAD
  against HEAD+candidate. Only --allow-stale-baseline overrides it, and then
  the record says so (stale_baseline plus both binary identities).
- baseline rebuild: only with --rebuild-baseline and a stale binary; cargo
  builds target/release/a in the main tree with the candidate's own build
  argv. The gitignored target/ is the one place outside measurement/loop/
  anything is written, by cargo itself; the driver writes only the log.
- proposer: runs only inside the isolate, in its own process group with
  CARGO_TARGET_DIR inside the isolate, so a cargo it may run writes there
  only; the main tree is re-checked right after it. Its output goes to
  proposer.log under the stamp dir. The loop never runs the workspace's tests
  itself: the prompt requires the proposer to keep them passing, and the
  build and the A/B are the only gates a proposal passes.
- apply: off by default; refused unless the decision is KEEP and the main
  tree has no change at all outside measurement/loop/.

Preflight (read-only, fails closed)
------------------------------------
- HEAD and `scripts/rsi_replay.py` sha256 are recorded.
- The main tree is clean enough to attribute a build: no tracked change
  (staged or unstaged) under src/, crates/, Cargo.toml, build.rs, .cargo/ or
  rust-toolchain*. Untracked files and changes elsewhere are recorded, not
  refused. With --candidate-commit or --propose a build-input change is
  recorded and not refused either (dirty_build_inputs_ignored): the candidate
  is built in the isolate, a git clone (checked out from the commit, or
  written there by the proposer), so the edits cannot enter it. The baseline
  binary is still the main tree's target/release/a, attributed to HEAD by its
  mtime alone, so a --rebuild-baseline that would compile those edits is
  refused. Its sha256, mtime and attribution to HEAD are recorded (see
  BASELINE).
- The corpus exists and tasks.jsonl matches manifest.tasks_sha256. No task
  this iteration replays comes from a self-referential session (a proposer
  session, or one named by --exclude-self): such a task can never be a stable
  replay task, so the iteration aborts here and names the rebuild.
- The noise floor exists (`--noise-report`, default measurement/noise). When
  it is missing the exact command to create it is printed. It must also have
  a per-task row for at least one task this iteration replays: a floor that
  covers none of them was measured on other tasks, so the iteration aborts
  here and names the repairs (--allow-floor-gap overrides it, recorded as
  floor_gap_allowed). A partial floor proceeds: the selected tasks it has no
  row for are recorded as floor_uncovered.
- The candidate patch exists and `git apply --check` succeeds against the
  target tree (checked through a temporary index, so the main tree is not
  touched); `--candidate-commit` resolves to a commit.
- With --propose no external candidate is required. The proposer command
  exists and is executable, and the prompt template exists and renders with
  no placeholder left (which needs the corpus tasks and the noise floor's
  overall rows: the concrete metrics and their spread).

Honest limits
-------------
- The baseline binary is whatever target/release/a is and it embeds no
  commit, so the driver cannot prove it was built from HEAD. It refuses a
  binary whose mtime predates HEAD's commit time and attributes any other
  binary to HEAD on that mtime evidence alone (built_from_basis in the
  record); a binary built later from another source cannot be detected.
- `rsi_replay.py --run` replays each prompt in its own clone of the main HEAD
  and runs the binary by absolute path, so the candidate is measured through
  its binary alone: files the agent reads from its cwd come from main HEAD.
- `rsi_replay.py --run` launches `scripts/rsi.sh` for the signals, which
  builds `rsi_signals` incrementally into the gitignored target/debug of the
  main tree. Pass `--rsi-cmd target/debug/rsi_signals` to avoid that write.
- Cargo.lock is gitignored here; it is copied into the isolate so the
  candidate resolves the same dependency versions as the main tree.
- The raised floor rests on the baseline rounds only: pooling the candidate
  rounds would fold the treatment effect into the tolerance and could hide a
  real regression.
- `rsi_replay.py --ab` judges every task, and the overall scope, against the
  floor's `overall` rows, never per task: a selected task the floor has no row
  for is judged against a spread measured on other tasks, not INCONCLUSIVE by
  itself. The coverage preflight is what refuses a floor that saw none of the
  selected tasks; a partial gap is recorded (floor_uncovered), not refused.
- `--expect-diff` names the fingerprint keys the hardened `rsi_replay.py`
  accepts (`binary_sha256,head` by default: the candidate is built in
  another target dir, so the same source yields other bytes, and it may sit
  on another commit). This driver never reads the A/B report's internals to
  decide; the exit code alone is the verdict.
- The proposer is asked to keep the workspace's tests passing; nothing in the
  loop runs them. KEEP means "cheaper on the replayed corpus, with no guard
  or cost regression", not "tests pass".
- The proposer's session is written by the agent itself, in its own session
  store outside the repository; the loop records only its id. That id starts
  with rsi_corpus.PROPOSER_SESSION_PREFIX, the one constant both scripts read,
  so the corpus builder excludes every proposer session without a flag.
- proposal_record.reply_text is read from proposer.log, the agent's terminal
  transcript, not from the session store: the text after the last request's
  header, thinking block and tool call, with the runtime's status lines and
  the colouring removed. It is a reading of a rendering, so a reply that
  itself opens a line with `●` is cut there, and a run that stopped inside a
  tool call or a thought records its whole last request instead.
- The loop cannot know the id of the session it runs in: the runtime exports
  no session id to the commands an agent runs, except the serve turn child's
  A_SERVE_TITLE_SESSION, and only under a non-legacy title policy. So the
  session is named for it: `scripts/rsi.sh run` passes RSI_SELF_SESSION, else
  that variable, as `--exclude-self UUID` and warns once when neither is set;
  the loop records what it gets and refuses a corpus task that still comes
  from it. The corpus builder needs the same id at dump time
  (`rsi_corpus.py --dump --exclude-self <id>`). Nothing detects a forgotten id.
- The metric classes the prompt renders are this file's METRIC_CLASSES table,
  pinned to rsi_replay.py's AB_CLASSES by a --selftest check rather than read
  from the harness at run time.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime

# The corpus builder (scripts/rsi_corpus.py) is a sibling script, not a
# package: its directory is sys.path[0] when the loop runs as a program and is
# added here for any other entry point. The loop takes the self-reference rule
# from it, so the proposer prefix cannot drift between the two.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import rsi_corpus  # noqa: E402

REPO_ROOT = os.path.dirname(SCRIPT_DIR)
REPLAY = os.path.join(SCRIPT_DIR, "rsi_replay.py")
LOOP_REL = "measurement/loop"
# Overridden by --selftest so its writes land in a temp dir.
LOOP_DIR = os.path.join(REPO_ROOT, LOOP_REL)
CORPUS_DIR = os.path.join(REPO_ROOT, "measurement", "corpus")
NOISE_DEFAULT = os.path.join(REPO_ROOT, "measurement", "noise")
BASELINE_BINARY = "target/release/a"
RSI_CMD_DEFAULT = "scripts/rsi.sh"
DEFAULT_FEATURES = "serve"
# Fingerprint keys `rsi_replay.py --ab --expect-diff` accepts: the candidate
# necessarily has another binary and may sit on another commit. (The task brief
# spelled this list `binary.sha256,binary.mtime_ms,isolate.head,git.head`; the
# hardened CLI compares fingerprint keys and refuses the dotted names with
# exit 2, so the equivalent accepted keys are the default and --expect-diff
# overrides them.)
EXPECT_DIFF = "binary_sha256,head"
SCHEMA = "rsi_loop.v1"
# The proposer's instruction, rendered per iteration (see render_proposer_prompt).
PROPOSER_PROMPT = os.path.join(SCRIPT_DIR, "rsi_proposer_prompt.md")
# Wall-clock budget of one proposer run (--propose-timeout): long enough for
# the agent to read the repository, make a change and check it.
PROPOSE_TIMEOUT = 7200
# The proposer runs under this agent when neither --propose-agent nor --agent
# names one: an advisory-only proposer leaves the patch empty, and an empty
# patch measures nothing.
DEFAULT_PROPOSE_AGENT = "build"
# How many past iterations the proposer is shown, and how far back the
# duplicate check looks (the ledger is read back, never appended blindly).
ATTEMPT_HISTORY = 5
# What the ledger keeps of a proposer's last reply (proposal_record.reply_text)
# and how much of it the next prompt quotes: enough to recognise the attempt.
REPLY_CHARS = 4000
REPLY_EXCERPT_CHARS = 300
# Runner-owned session id prefix of the proposer: rsi_corpus.PROPOSER_SESSION_PREFIX
# is the single source (the corpus builder excludes every session that carries
# it); the runtime allows only [A-Za-z0-9_-] and 128 bytes (the rule
# rsi_replay.py applies to its replays).
# How `rsi_replay.py --ab` reads each metric (its AB_CLASSES). The proposer
# prompt is rendered from this table, never from prose about metrics; a
# --selftest check pins it to the harness so the two cannot drift apart.
METRIC_CLASSES = {
    "cost": ("requests", "prompt_tokens", "cached_prompt_tokens", "unscoped_turn0_records"),
    "progress": ("checks.success", "tasks.integrated"),
    "guard": ("request_errors", "request_failures", "checks.failure", "mutations.delete",
              "mutations.write", "crashed_runs"),
    "descriptive": ("tool_calls", "tasks.total", "responses", "wall_seconds",
                    "completion_tokens", "reasoning_tokens"),
}
# Tracked changes under these cannot be attributed to HEAD, so the baseline
# binary built from the main tree cannot be attributed either.
BUILD_INPUT_PREFIXES = ("src/", "crates/", "Cargo.toml", "build.rs", ".cargo/", "rust-toolchain")
# The candidate modes under which those changes are recorded, not refused:
# each builds the candidate in the isolate that build_plan creates with
# `git clone --local --no-hardlinks --no-checkout` + `git checkout --detach
# <base>`, which copies the repository's objects and never the main worktree,
# so a tracked edit there can reach neither the checked-out commit nor the
# proposer's patch. The baseline binary is still the main tree's, which is
# what the --rebuild-baseline check is about. argparse dest -> how the record
# names the mode.
ISOLATED_CANDIDATE_MODES = (
    ("candidate_commit", lambda args: f"--candidate-commit {args.candidate_commit}: the candidate is checked out "
                                      "from that commit in a git clone"),
    ("propose", lambda args: "--propose: the agent writes the candidate inside the isolate, a git clone"),
)
DECISIONS = {0: "KEEP", 1: "REJECT", 2: "INVALID", 3: "INCONCLUSIVE"}
EXIT_CODES = {"KEEP": 0, "REJECT": 1, "INVALID": 2, "INCONCLUSIVE": 3, "ABORT": 2}
# sha256 of zero bytes: a candidate.diff of this digest carries no source delta.
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

# git subcommands this driver refuses everywhere, whatever the cwd.
GIT_NEVER = {"commit", "push", "reset", "stash", "rebase", "merge", "revert", "restore", "switch",
             "clean", "worktree", "fetch", "pull", "branch", "tag", "rm", "mv"}
# Read-only on the main tree; `apply` is read-only only with --check.
GIT_MAIN_READ = {"rev-parse", "status", "rev-list", "cat-file", "log", "show", "diff", "merge-base",
                 "ls-files", "describe"}
# Mutating: allowed only with the cwd inside the isolate (under LOOP_DIR).
GIT_ISOLATE_ONLY = {"checkout", "apply", "add", "remote", "clone"}


class GuardError(RuntimeError):
    """A guardrail refused an operation; the iteration aborts with it."""


class Interrupted(BaseException):
    """SIGINT, SIGTERM or SIGHUP delivered to the driver (a BaseException so
    no `except Exception` files it as a phase failure and `finally` runs)."""

    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


class Abort(Exception):
    """A phase failed; `execute` records the iteration with `decision`
    (ABORT unless the phase makes the measurement INVALID)."""

    def __init__(self, phase, reason, decision="ABORT"):
        super().__init__(reason)
        self.phase = phase
        self.reason = reason
        self.decision = decision


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------

def under(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def guard_write(path):
    """Refuse any write outside measurement/loop/; returns the path."""
    if not under(path, LOOP_DIR):
        raise GuardError(f"refused to write outside {LOOP_REL}/: {path}")
    return path


def guard_git(args, cwd, main_apply=False, env=None):
    """Refuse every git invocation the guardrails forbid (see the docstring).

    `main_apply` is set only by the gated APPLY step and only unlocks
    `apply` on the main tree. `env` is the child's extra environment; the
    dry-run patch check uses it to point GIT_INDEX_FILE outside the repo.
    """
    if not args:
        raise GuardError("refused empty git command")
    sub = args[0]
    if sub in GIT_NEVER:
        raise GuardError(f"refused git {sub} (never run by the loop driver)")
    in_isolate = cwd is not None and under(cwd, LOOP_DIR)
    if sub == "apply":
        if "--check" in args:
            return
        if main_apply and under(cwd, REPO_ROOT):
            return
        if in_isolate:
            return
        raise GuardError("refused git apply on the main tree without the --apply-on-keep gate")
    if sub in GIT_ISOLATE_ONLY:
        if sub == "clone":
            # Reads the main repo, writes only its destination.
            dest = args[-1]
            if not under(dest, LOOP_DIR):
                raise GuardError(f"refused git clone destination outside {LOOP_REL}/: {dest}")
            return
        if not in_isolate:
            raise GuardError(f"refused git {sub} outside the isolate (cwd={cwd})")
        if sub == "checkout" and "--detach" not in args:
            raise GuardError("refused git checkout without --detach")
        if sub == "remote" and args[1:3] != ["remove", "origin"]:
            raise GuardError("refused git remote other than `remove origin`")
        return
    if sub == "read-tree":
        # Only the dry-run patch check, through a temporary index outside the repo.
        index = (env or {}).get("GIT_INDEX_FILE") or os.environ.get("GIT_INDEX_FILE") or ""
        if index and not under(index, REPO_ROOT):
            return
        raise GuardError("refused git read-tree without a temporary index outside the repo")
    if sub in GIT_MAIN_READ:
        return
    raise GuardError(f"refused git {sub}: not an allowed subcommand")


def install_interrupt_handlers():
    unwinding = []

    def raise_interrupted(signum, frame):
        if unwinding:
            return
        unwinding.append(signum)
        raise Interrupted(signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, raise_interrupted)


def kill_group(proc):
    """SIGTERM then SIGKILL the child's own process group (cargo, the agent)."""
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        if not grace:
            continue
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def run(argv, cwd=None, env=None, log_path=None, timeout=None):
    """Run one child in its own session; returns a CompletedProcess-like object.

    With `log_path` the child's stdout and stderr go to that file (builds);
    otherwise both are captured. An interrupt kills the child's process group
    before it unwinds, so nothing outlives the driver.
    """
    full_env = dict(os.environ)
    full_env.update(env or {})
    full_env.setdefault("GIT_OPTIONAL_LOCKS", "0")
    if log_path:
        with open(guard_write(log_path), "ab") as log:
            proc = subprocess.Popen(argv, cwd=cwd, env=full_env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=log, start_new_session=True)
            try:
                proc.wait(timeout=timeout)
            except BaseException:
                kill_group(proc)
                raise
        return subprocess.CompletedProcess(argv, proc.returncode, "", "")
    proc = subprocess.Popen(argv, cwd=cwd, env=full_env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException:
        kill_group(proc)
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def git(*args, cwd=None, env=None, main_apply=False, check=True):
    """Guarded git: returns stdout; raises GuardError before running a refused
    command and RuntimeError when the command fails under `check`."""
    guard_git(list(args), cwd, main_apply=main_apply, env=env)
    result = run(["git", *args], cwd=cwd, env=env)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def git_code(*args, cwd=None, env=None):
    """Guarded git: returns the exit code (for `--is-ancestor` style probes)."""
    guard_git(list(args), cwd, env=env)
    return run(["git", *args], cwd=cwd, env=env).returncode


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def rel(path):
    path = os.path.abspath(path)
    return os.path.relpath(path, REPO_ROOT) if under(path, REPO_ROOT) else path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def porcelain_paths(line):
    """Paths of one `git status --porcelain` line: both sides of a rename."""
    body = line[3:] if len(line) > 3 else ""
    if "->" in body:
        left, right = body.split("->", 1)
        return [left.strip().strip('"'), right.strip().strip('"')]
    return [body.strip().strip('"')]


def outside_loop(lines):
    """Status lines that are not under measurement/loop/."""
    kept = []
    for line in lines:
        if not line.strip():
            continue
        if all(under(os.path.join(REPO_ROOT, path), os.path.join(REPO_ROOT, LOOP_REL))
               for path in porcelain_paths(line)):
            continue
        kept.append(line)
    return kept


def dirty_build_inputs(lines):
    """Tracked changes (anything but `??`) under the build inputs."""
    found = []
    for line in outside_loop(lines):
        if line.startswith("??"):
            continue
        if any(path.startswith(BUILD_INPUT_PREFIXES) for path in porcelain_paths(line)):
            found.append(line)
    return found


def isolated_candidate(args):
    """The isolated-candidate modes in effect (ISOLATED_CANDIDATE_MODES) as the
    text the record names them by; empty, so falsy, for a worktree-patch
    candidate, whose build-input guard stays."""
    return "; also ".join(describe(args) for flag, describe in ISOLATED_CANDIDATE_MODES if getattr(args, flag))


def decision_for(exit_code):
    """The decision that follows an `--ab` exit code; anything unknown is INVALID."""
    return DECISIONS.get(exit_code, "INVALID")


def aggregate_verdicts(exit_codes):
    """Decision over the per-round `--ab` exit codes after --raise-power."""
    decisions = [decision_for(code) for code in exit_codes]
    if not decisions or "INVALID" in decisions:
        return "INVALID"
    if "REJECT" in decisions:
        return "REJECT"
    if all(decision == "KEEP" for decision in decisions):
        return "KEEP"
    return "INCONCLUSIVE"


def empty_candidate_diff(diff_sha256):
    """True when candidate.diff is zero bytes: the candidate carries no source
    delta over HEAD, whatever bytes its binary has."""
    return diff_sha256 == EMPTY_SHA256


def empty_diff_reason(diff_sha256, head):
    """Why an empty candidate.diff is INCONCLUSIVE and not a verdict."""
    return (f"candidate.diff is empty (0 bytes, sha256 {diff_sha256}): the candidate carries no source delta "
            f"over HEAD {head[:12]}, so both sides are the same source and any measured difference would be "
            "run-to-run noise with no change to attribute; stopped before the build and the replays, no A/B was run")


def source_identity(head, diff_sha256, replay_sha256, corpus_tasks_sha256):
    """What decides whether the two sides are the same source: the delta the
    candidate carries over HEAD, plus the harness and the corpus (hence the
    prompts) that shape a replay.

    Binary bytes are deliberately absent: the same source built in another
    target dir yields other bytes, so they are recorded
    (baseline_binary_sha256, candidate_binary_sha256) and never judged.
    `same_source` is None until candidate.diff exists.
    """
    return {"head": head, "candidate_diff_sha256": diff_sha256, "rsi_replay_sha256": replay_sha256,
            "corpus_tasks_sha256": corpus_tasks_sha256,
            "same_source": None if diff_sha256 is None else empty_candidate_diff(diff_sha256)}


def noise_floor_path(target):
    """The rsi_noise.json behind a file or dir argument; None when missing."""
    if os.path.isfile(target):
        return target
    candidate = os.path.join(target, "rsi_noise.json")
    return candidate if os.path.isfile(candidate) else None


def floor_recipe(task_ids, floor_arg):
    """The commands that measure a noise floor over `task_ids` with full power
    (n >= 3): three replays of one configuration, then --noise over them."""
    tasks = " ".join(f"--task {task_id}" for task_id in task_ids) or "--task <task-id>"
    lines = [f"  python3 scripts/rsi_replay.py --run {tasks} --out measurement/replay/noise-{index}"
             for index in (1, 2, 3)]
    lines.append(f"  python3 scripts/rsi_replay.py --noise measurement/replay/noise-1 measurement/replay/noise-2 "
                 f"measurement/replay/noise-3 --out {floor_arg}")
    return lines


def noise_hint(floor_arg, replay_dirs, task_ids):
    """The exact commands that create a noise floor with full power (n >= 3)."""
    lines = [f"noise floor missing: {floor_arg}",
             "create it from at least 3 replays of ONE configuration (same binary, corpus, model, agent):"]
    if len(replay_dirs) >= 2:
        lines.append(f"  python3 scripts/rsi_replay.py --noise {' '.join(replay_dirs)} --out {floor_arg}"
                     + ("  (only n=%d: low power, add more replays)" % len(replay_dirs) if len(replay_dirs) < 3 else ""))
    lines += floor_recipe(task_ids, floor_arg)
    return "\n".join(lines)


def floor_task_ids(floor_path):
    """The task ids the noise floor has a per-task row for (rsi_noise.v1
    `tasks`, the rows rsi_replay.py --noise writes); a floor that carries no
    such list covers nothing. ValueError / OSError when it cannot be read."""
    with open(floor_path, encoding="utf-8") as handle:
        rows = (json.load(handle) or {}).get("tasks")
    if not isinstance(rows, list):
        return []
    return [row["task_id"] for row in rows if isinstance(row, dict) and isinstance(row.get("task_id"), str)]


def floor_gap_reason(floor_arg, selected_ids, covered_ids):
    """Why a noise floor with no row for any selected task aborts the iteration
    before anything is built: --ab judges every task against the floor's
    overall spread, which was measured without any of them, so no verdict could
    be attributed to the candidate. Names both repairs and the opt-out."""
    # Widening keeps the tasks the floor already covers: other runs use them.
    widen = list(selected_ids) + [task_id for task_id in covered_ids if task_id not in selected_ids]
    lines = [f"noise floor {floor_arg} covers none of the {len(selected_ids)} task(s) selected for this iteration "
             f"(it has rows for {len(covered_ids)} other task(s): {', '.join(covered_ids[:10]) or 'none'}); --ab "
             "would judge every selected task against a spread measured without any of them, so no KEEP or REJECT "
             "could be attributed to the candidate; stopped before the build and the replays, nothing was built "
             "or replayed",
             "widen the floor: replay these tasks with ONE configuration (same binary, corpus, model, agent), "
             "at least 3 times, then rebuild it over those replays:"]
    lines += floor_recipe(widen, floor_arg)
    if covered_ids:
        lines.append(f"or narrow the run to a task the floor covers: --task {covered_ids[0]}")
    lines.append("or pass --allow-floor-gap to measure anyway (recorded as floor_gap_allowed: true)")
    return "\n".join(lines)


def floor_gap_warning(floor_arg, selected_ids, uncovered):
    """A floor gap that does not abort: the selected tasks the floor has no row
    for, which --ab judges against its overall spread. Said aloud, and recorded."""
    if len(uncovered) == len(selected_ids):
        return (f"noise floor {floor_arg} covers none of the {len(selected_ids)} selected task(s); measuring "
                "anyway because of --allow-floor-gap (recorded as floor_gap_allowed: true)")
    return (f"noise floor {floor_arg} has no row for {len(uncovered)} of the {len(selected_ids)} selected task(s): "
            f"{', '.join(uncovered[:10])}; --ab judges them against the floor's overall spread, measured on other "
            "tasks (recorded as floor_uncovered)")


def check_patch_against_tree(patch, rev):
    """`git apply --check` of `patch` against the tree of `rev` through a
    temporary index, so the main tree and its index are never touched.
    Returns (ok, message)."""
    with tempfile.TemporaryDirectory(prefix="rsi-loop-check-") as scratch:
        index = os.path.join(scratch, "index")
        env = {"GIT_INDEX_FILE": index}
        git("read-tree", rev, env=env)
        result = run(["git", "apply", "--cached", "--check", os.path.abspath(patch)], env=env)
    if result.returncode == 0:
        return True, "ok"
    return False, (result.stderr or result.stdout).strip()[-800:]


def resolve_default_tasks(corpus):
    """Task ids `rsi_replay.py` classifies `replay` (its own default set),
    read through `--list --jsonl`; the loop never imports its internals."""
    result = run([sys.executable, REPLAY, "--list", "--jsonl", "--corpus", corpus])
    if result.returncode != 0:
        raise Abort("preflight", f"rsi_replay.py --list failed ({result.returncode}): {result.stderr.strip()[-400:]}")
    ids = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("verdict") == "replay":
            ids.append(row["task_id"])
    return ids


def resolve_command(cmd):
    """Absolute path of a command argument, relative to the repo root (the
    rule rsi_replay.py applies to --a-cmd)."""
    return os.path.abspath(cmd if os.path.isabs(cmd) else os.path.join(REPO_ROOT, cmd))


def proposer_session_id(stamp):
    """Runner-owned session id of the proposer (see rsi_corpus.PROPOSER_SESSION_PREFIX)."""
    return re.sub(r"[^A-Za-z0-9_-]", "-",
                  f"{rsi_corpus.PROPOSER_SESSION_PREFIX}-{stamp}")[:128]


def proposer_identity(args):
    """The model and agent the proposer runs with: --propose-model /
    --propose-agent when given, else the replay's --model / --agent, and
    DEFAULT_PROPOSE_AGENT when neither names an agent: a proposer that only
    advises never writes the patch the loop measures, so it must run under an
    agent that edits. Recorded with the proposal and used for its argv, so the
    record names what actually proposed."""
    return {"model": args.propose_model or args.model,
            "agent": args.propose_agent or args.agent or DEFAULT_PROPOSE_AGENT}


def floor_rows(floor_path):
    """`{metric: {spread_pct, n}}` from the noise floor's overall rows: the
    concrete metrics the A/B judges for this corpus and their run-to-run
    spread. ValueError when the file carries no such rows: the prompt would
    not know what is measured, and --ab refuses such a floor later anyway."""
    with open(floor_path, encoding="utf-8") as handle:
        rows = (json.load(handle) or {}).get("overall", {}).get("metrics")
    if not isinstance(rows, list):
        raise ValueError("noise report: overall.metrics is not a list")
    return {row["metric"]: {"spread_pct": row.get("spread_pct"), "n": row.get("n")}
            for row in rows if isinstance(row, dict) and "metric" in row}


def corpus_tasks(corpus, fragments):
    """The corpus tasks the iteration replays, in --task order, with the
    verbatim first prompt. A fragment must match exactly one task id, as
    rsi_replay.py resolves it."""
    with open(os.path.join(corpus, "tasks.jsonl"), encoding="utf-8") as handle:
        tasks = [json.loads(line) for line in handle if line.strip()]
    selected = []
    for fragment in fragments:
        hits = [task for task in tasks if fragment in task.get("task_id", "")]
        if len(hits) != 1:
            names = ", ".join(task.get("task_id", "?") for task in hits) or "none"
            raise ValueError(f"--task {fragment!r} matches {len(hits)} tasks ({names}); use a unique fragment")
        if hits[0] not in selected:
            selected.append(hits[0])
    return selected


def render_proposer_prompt(template, head, timeout, tasks, classes, floor, attempts=()):
    """Fill scripts/rsi_proposer_prompt.md with this iteration's data: the
    commit, the time budget, the replayed tasks and the metrics of every
    class (the floor's spread where it has a row), plus the patches earlier
    iterations already had judged so the proposer does not repeat them.
    Plain placeholder substitution; returns (text, placeholders the loop
    could not fill)."""
    task_lines = []
    for task in tasks:
        # One line per task: the prompt's wording, its line breaks collapsed.
        prompt = " ".join((task.get("prompt") or "").split())
        task_lines.append(f"- `{task.get('task_id', '?')}` (tier {task.get('tier', '?')}, replay class "
                          f"{task.get('replay_class', '?')}): {prompt}")
    metric_lines = []
    for kind, metrics in classes.items():
        parts = []
        for metric in metrics:
            row = floor.get(metric)
            if row is None:
                note = "no floor row"
            elif row.get("spread_pct") is None:
                note = f"n={row.get('n')}, spread n/a"
            else:
                note = f"noise +/-{row['spread_pct']}%, n={row.get('n')}"
            parts.append(f"{metric} ({note})")
        metric_lines.append(f"- {kind}: " + ", ".join(parts))
    values = {"HEAD": head, "TIMEOUT": str(timeout), "TASK_COUNT": str(len(tasks)),
              "TASKS": "\n".join(task_lines), "METRICS": "\n".join(metric_lines),
              "ATTEMPTS": "\n".join(attempts) or "- none yet: this is the first measured attempt"}
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text, sorted(set(re.findall(r"\{\{([A-Z_]+)\}\}", text)))


def empty_proposal_reason(diff_sha256, head, log, timeout):
    """Why an empty proposal is INVALID (a failed proposal), where an empty
    external candidate is INCONCLUSIVE (nothing to measure)."""
    return (f"the proposer changed nothing: candidate.diff is empty (0 bytes, sha256 {diff_sha256}) over HEAD "
            f"{head[:12]}, so there is no candidate to build or measure; stopped before the build and the replays, "
            f"no A/B was run. Read {rel(log)} to see why the agent made no change, then rerun with a larger "
            f"--propose-timeout (now {timeout}s) or another --model / --agent, or pass a candidate with "
            "--candidate-patch PATH / --candidate-commit REV")


def proposer_failed_reason(code, cmd, log):
    """Why a proposer that exited non-zero is INVALID."""
    return (f"the proposer exited {code} before any candidate was captured; nothing was built, replayed or compared. "
            f"Read {rel(log)} for its output, check that {rel(cmd)} runs non-interactively (--session ID <prompt>), "
            "or pass --proposer-cmd CMD / --candidate-patch PATH")


def proposer_timeout_reason(timeout, log):
    """Why a proposer that ran out of time is INVALID."""
    return (f"the proposer exceeded --propose-timeout {timeout}s and was killed with its whole process group; no "
            f"candidate was captured, nothing was built, replayed or compared. Read {rel(log)} for how far it got, "
            "then rerun with a larger --propose-timeout or pass --candidate-patch PATH / --candidate-commit REV")


def format_step(step):
    argv = list(step["argv"])
    if step.get("prompt") is not None:
        # The prompt stands in the plan as its hash (as rsi_replay.py reports
        # it); its text is in plan.json and preflight.json.
        argv[-1] = f"<prompt sha256 {hashlib.sha256(step['prompt'].encode('utf-8')).hexdigest()[:16]}>"
    cwd = f"    # cwd={rel(step['cwd'])}" if step.get("cwd") else ""
    note = f"    # {step['note']}" if step.get("note") else ""
    return f"[{step['phase']}] {shlex.join(argv)}{cwd}{note}"


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

def baseline_provenance(binary, head, rebuilt=False):
    """Identity of the baseline binary and what the driver can attribute it to.

    The binary embeds no commit, so the only evidence is its mtime against the
    committer time of HEAD. A binary that predates HEAD cannot have been built
    from it: `built_from` is unknown and it is stale. Any other binary is
    attributed to HEAD on that evidence alone (`built_from_basis`
    "mtime_at_or_after_head"), which does not prove it. `rebuilt` marks a
    binary this driver has just built from the main tree with
    --rebuild-baseline.
    """
    mtime = os.path.getmtime(binary)
    committed = int(git("log", "-1", "--format=%ct", head).strip() or 0)
    if rebuilt:
        basis, built_from, stale = "rebuilt", head, False
    elif committed and mtime < committed:
        basis, built_from, stale = "mtime_predates_head", "unknown", True
    else:
        basis, built_from, stale = "mtime_at_or_after_head", head, False
    return {"path": BASELINE_BINARY, "sha256": sha256_file(binary),
            "mtime": datetime.fromtimestamp(mtime).isoformat(),
            "built_from": built_from, "built_from_basis": basis, "stale": stale,
            "head": head, "head_committed": datetime.fromtimestamp(committed).isoformat() if committed else None}


def stale_baseline_reason(pre):
    """Why a stale baseline is INVALID, with both remedies and the opt-out."""
    baseline = pre["baseline_binary"]
    return (f"baseline binary {BASELINE_BINARY} (sha256 {baseline['sha256'][:12]}, mtime {baseline['mtime']}) predates "
            f"HEAD {pre['head'][:12]} (committed {baseline['head_committed']}): it was built from an older source, so "
            "the A/B would not be HEAD against HEAD+candidate and no measured delta could be attributed to the "
            "candidate; stopped before the build and the replays, no A/B was run. Rebuild it with `make install-all`, "
            "or rerun with `--rebuild-baseline` to rebuild it from HEAD here; to accept the stale baseline knowingly, "
            "rerun with `--allow-stale-baseline` (the decision is then recorded with stale_baseline: true)")


def preflight(args, stamp):
    """Read-only checks; returns a record with `problems` (empty when ok)."""
    record = {"problems": [], "warnings": []}
    record["head"] = git("rev-parse", "HEAD").strip()
    status = git("status", "--porcelain", "-uall").splitlines()
    record["status_outside_loop"] = outside_loop(status)
    dirty = dirty_build_inputs(status)
    record["dirty_build_inputs"] = dirty
    # Under an isolated-candidate mode (ISOLATED_CANDIDATE_MODES: the candidate
    # is checked out from a commit, or written by the proposer, inside the
    # isolate clone) the worktree edits cannot enter the candidate, so the
    # guard is skipped and the record says so. The baseline binary is still
    # the main tree's, attributed to HEAD by its mtime alone; whether that is
    # only a warning or a refusal is decided with the baseline check below,
    # once it is known whether --rebuild-baseline would compile these edits.
    isolated = isolated_candidate(args)
    record["dirty_build_inputs_ignored"] = bool(dirty and isolated)
    if dirty and not record["dirty_build_inputs_ignored"]:
        record["problems"].append(
            "main tree has tracked changes under the build inputs, so target/release/a cannot be "
            "attributed to HEAD; commit or move them first:\n  " + "\n  ".join(dirty[:20]))
    record["rsi_replay_sha256"] = sha256_file(REPLAY)

    # The sessions the caller names as self-referential (--exclude-self): the
    # loop cannot know the id of the session it runs in.
    self_ids = {session.lower() for session in args.exclude_self}
    record["self_sessions"] = sorted(self_ids)
    # The tasks this iteration replays, None until the corpus yields them.
    selected = None
    tasks_path = os.path.join(args.corpus, "tasks.jsonl")
    manifest_path = os.path.join(args.corpus, "manifest.json")
    if not (os.path.isfile(tasks_path) and os.path.isfile(manifest_path)):
        record["problems"].append(f"corpus missing: {args.corpus} (expected tasks.jsonl and manifest.json)")
    else:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        record["corpus"] = {"dir": rel(args.corpus), "tasks_sha256": sha256_file(tasks_path)}
        if record["corpus"]["tasks_sha256"] != manifest.get("tasks_sha256"):
            record["problems"].append("corpus integrity: tasks.jsonl does not match manifest.tasks_sha256")
        # A task that refers to the loop itself can never be a stable replay
        # task. The corpus builder excludes such sessions, so one that is still
        # a task means the corpus predates the rule or was dumped without
        # --exclude-self; only the tasks this iteration replays are checked.
        try:
            selected = corpus_tasks(args.corpus, args.task)
            self_tasks = [(task.get("task_id", "?"), task.get("source_session") or "")
                          for task in selected
                          if rsi_corpus.self_reference_reason(task.get("source_session") or "", self_ids)]
        except (ValueError, OSError, KeyError, TypeError) as exc:
            selected = None
            record["problems"].append(f"corpus tasks cannot be read: {type(exc).__name__}: {exc}")
        else:
            for task_id, session in self_tasks:
                record["problems"].append(
                    f"corpus contains a self-referential task: {task_id} (source session {session}): "
                    f"{rsi_corpus.self_reference_reason(session, self_ids)}. Replay other tasks with --task, or "
                    "rebuild the corpus into a fresh dump with rsi_corpus.py --dump --exclude-self <id>")

    floor = noise_floor_path(args.noise_report)
    if floor is None:
        replay_root = os.path.join(REPO_ROOT, "measurement", "replay")
        replay_dirs = sorted(os.path.join("measurement", "replay", name) for name in os.listdir(replay_root)
                             if os.path.isdir(os.path.join(replay_root, name))) if os.path.isdir(replay_root) else []
        record["problems"].append(noise_hint(rel(args.noise_report), replay_dirs, args.task or []))
    else:
        record["noise"] = {"path": rel(floor), "abs": os.path.abspath(floor), "sha256": sha256_file(floor)}
        # Floor coverage: --ab judges every replayed task against the floor's
        # overall spread, whichever tasks that spread was measured on. A floor
        # with no row for any selected task says nothing about them, so the
        # iteration stops here unless --allow-floor-gap; a partial one proceeds
        # and the gap is recorded.
        if selected is not None:
            try:
                covered = floor_task_ids(record["noise"]["abs"])
            except (OSError, ValueError) as exc:
                record["problems"].append(f"noise floor cannot be read: {rel(floor)}: {type(exc).__name__}: {exc}")
            else:
                selected_ids = [task.get("task_id") for task in selected]
                uncovered = [task_id for task_id in selected_ids if task_id not in covered]
                record["floor_uncovered"] = uncovered
                record["floor_gap_allowed"] = bool(args.allow_floor_gap)
                if uncovered and len(uncovered) == len(selected_ids) and not args.allow_floor_gap:
                    record["problems"].append(floor_gap_reason(record["noise"]["path"], selected_ids, covered))
                elif uncovered:
                    record["warnings"].append(floor_gap_warning(record["noise"]["path"], selected_ids, uncovered))

    binary = os.path.join(REPO_ROOT, BASELINE_BINARY)
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        record["problems"].append(f"baseline binary not found or not executable: {BASELINE_BINARY} (build it with `make install-all`)")
    else:
        record["baseline_binary"] = baseline_provenance(binary, record["head"])
        if record["baseline_binary"]["stale"] and args.allow_stale_baseline:
            record["warnings"].append(f"baseline binary predates HEAD ({record['head'][:12]}); rebuild it with "
                                      "`make install-all` or the A/B is not HEAD against HEAD+candidate")
    if record["dirty_build_inputs_ignored"]:
        if args.rebuild_baseline and record.get("baseline_binary", {}).get("stale"):
            # The rebuild compiles the main tree as it stands, edits included,
            # and would be recorded as built from HEAD: the one path where the
            # edits reach the A/B, so the guard stays.
            record["dirty_build_inputs_ignored"] = False
            record["problems"].append(
                "--rebuild-baseline refused: the main tree has tracked changes under the build inputs, so "
                "target/release/a rebuilt from it would not be HEAD's; drop --rebuild-baseline (the candidate "
                "still comes from the isolate) or commit or move them first:\n  "
                + "\n  ".join(record["dirty_build_inputs"][:20]))
        else:
            record["warnings"].append(
                f"main tree has {len(dirty)} tracked change(s) under the build inputs; not refused with "
                f"{isolated}, so they cannot enter it (recorded as dirty_build_inputs_ignored). The baseline binary "
                "is still the main tree's target/release/a, attributed to HEAD by its mtime alone: one built from "
                "these edits makes the A/B something other than HEAD against the candidate")

    record["proposal"] = None
    if args.propose:
        record["proposal"] = proposal = {"cmd": args.proposer_cmd, "path": resolve_command(args.proposer_cmd),
                                         "timeout": args.propose_timeout, "session_id": proposer_session_id(stamp),
                                         **proposer_identity(args)}
        if not (os.path.isfile(proposal["path"]) and os.access(proposal["path"], os.X_OK)):
            record["problems"].append(f"proposer command not found or not executable: {proposal['path']} "
                                      f"(--proposer-cmd; the default is {BASELINE_BINARY}, build it with `make install-all`)")
        if not os.path.isfile(PROPOSER_PROMPT):
            record["problems"].append(f"proposer prompt template not found: {rel(PROPOSER_PROMPT)}")
        elif record.get("corpus") and record.get("noise"):
            # The prompt is rendered from the tasks and the floor rows; when
            # either is missing that is already a problem above.
            try:
                with open(PROPOSER_PROMPT, encoding="utf-8") as handle:
                    template = handle.read()
                text, unresolved = render_proposer_prompt(
                    template, record["head"], args.propose_timeout, corpus_tasks(args.corpus, args.task),
                    METRIC_CLASSES, floor_rows(record["noise"]["abs"]),
                    # Older iterations, so the proposer can avoid re-proposing
                    # what the loop already judged.
                    prior_attempts(read_ledger()))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                record["problems"].append(f"proposer prompt cannot be rendered: {type(exc).__name__}: {exc}")
            else:
                if unresolved:
                    record["problems"].append("proposer prompt template: placeholders the loop cannot fill: "
                                              + ", ".join(unresolved))
                proposal.update(prompt=text, prompt_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                prompt_chars=len(text), template=rel(PROPOSER_PROMPT),
                                template_sha256=sha256_file(PROPOSER_PROMPT))

    record["candidate"] = {"patch": None, "commit": None}
    if args.candidate_patch:
        if not os.path.isfile(args.candidate_patch):
            record["problems"].append(f"candidate patch not found: {args.candidate_patch}")
        else:
            record["candidate"]["patch"] = {"path": rel(args.candidate_patch), "sha256": sha256_file(args.candidate_patch)}
    if args.candidate_commit:
        resolved = git("rev-parse", "--verify", "--quiet", f"{args.candidate_commit}^{{commit}}", check=False).strip()
        if not resolved:
            record["problems"].append(f"candidate commit not found locally: {args.candidate_commit}")
        else:
            record["candidate"]["commit"] = {"rev": args.candidate_commit, "sha": resolved}
            if git_code("merge-base", "--is-ancestor", record["head"], resolved) != 0:
                record["warnings"].append(f"candidate commit {resolved[:12]} is not based on HEAD; --apply-on-keep "
                                          "will be refused")
    if not args.candidate_patch and not args.candidate_commit and not args.propose:
        record["problems"].append("no candidate given: pass --candidate-patch PATH and/or --candidate-commit REV, "
                                  "or --propose to have the agent write the candidate")
    target = record["candidate"]["commit"]["sha"] if record["candidate"]["commit"] else record["head"]
    record["candidate"]["base"] = target
    if record["candidate"]["patch"] and not record["problems"]:
        ok, message = check_patch_against_tree(args.candidate_patch, target)
        record["candidate"]["apply_check"] = "ok" if ok else f"failed: {message}"
        if not ok:
            record["problems"].append(f"candidate patch does not apply to {target[:12]}: {message}")
    if args.apply_on_keep and record["status_outside_loop"]:
        record["problems"].append("--apply-on-keep refused: the main tree is dirty (changes outside "
                                  "measurement/loop/):\n  " + "\n  ".join(record["status_outside_loop"][:20]))
    return record


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def replay_run_cmd(args, side, round_index, a_cmd, out_dir):
    command = [sys.executable, REPLAY, "--run"]
    for task_id in args.task:
        command += ["--task", task_id]
    command += ["--corpus", args.corpus, "--timeout", str(args.timeout), "--rsi-cmd", args.rsi_cmd]
    if args.model:
        command += ["--model", args.model]
    if args.agent:
        command += ["--agent", args.agent]
    command += ["--a-cmd", a_cmd, "--out", out_dir, "--stamp", f"{args.stamp}-{side}-r{round_index}"]
    return command


def ab_cmd(base_dir, cand_dir, floor, out_dir, expect_diff=EXPECT_DIFF):
    return [sys.executable, REPLAY, "--ab", base_dir, cand_dir, "--noise-report", floor,
            "--expect-diff", expect_diff, "--out", out_dir]


def cargo_build_argv(args):
    """The release build of `a`, the same for the candidate (in the isolate)
    and the --rebuild-baseline step (in the main tree), so both sides are
    built with the same features."""
    features = [f"rust_tools/{name}" for name in args.features.split(",") if name.strip()]
    return ["cargo", "build", "--release", "-p", "rust_tools", "--bin", "a"] + (
        ["--features", ",".join(features)] if features else [])


def build_plan(args, pre):
    """Every command the iteration may run, in order, as
    {phase, kind, argv, cwd, note[, side, out]}."""
    stamp_dir = os.path.join(LOOP_DIR, args.stamp)
    isolate = os.path.join(stamp_dir, "isolate")
    candidate_bin = os.path.join(isolate, "target", "release", "a")
    base = pre["candidate"]["base"]
    steps = []

    def add(phase, kind, argv, cwd=None, note=None, **extra):
        steps.append({"phase": phase, "kind": kind, "argv": argv, "cwd": cwd, "note": note, **extra})

    if pre.get("baseline_binary", {}).get("stale") and args.rebuild_baseline:
        add("baseline", "rebuild-baseline", cargo_build_argv(args), REPO_ROOT,
            f"stale baseline: rebuild {BASELINE_BINARY} from HEAD; stdout+stderr -> "
            f"{rel(os.path.join(stamp_dir, 'baseline-build.log'))}")
    add("candidate", "clone", ["git", "clone", "--quiet", "--local", "--no-hardlinks", "--no-checkout", REPO_ROOT, isolate], REPO_ROOT)
    add("candidate", "checkout", ["git", "checkout", "--quiet", "--detach", base], isolate)
    add("candidate", "remote", ["git", "remote", "remove", "origin"], isolate)
    lock = os.path.join(REPO_ROOT, "Cargo.lock")
    if os.path.isfile(lock):
        add("candidate", "lockfile", ["cp", lock, guard_write(os.path.join(isolate, "Cargo.lock"))], None,
            "pin dependency versions to the main tree's (gitignored) lockfile")
    if pre["candidate"]["patch"]:
        patch = os.path.abspath(args.candidate_patch)
        add("candidate", "apply-check", ["git", "apply", "--check", patch], isolate, "abort when it fails")
        add("candidate", "apply", ["git", "apply", patch], isolate)
    if pre.get("proposal"):
        proposal = pre["proposal"]
        # The argv shape of a replay turn (rsi_replay.py): --session, the
        # optional --model / --agent, then the prompt. The model and agent
        # are the ones preflight recorded for the proposer (--propose-model /
        # --propose-agent, else the replay's).
        argv = [proposal["path"], "--session", proposal["session_id"]]
        if proposal.get("model"):
            argv += ["--model", proposal["model"]]
        if proposal.get("agent"):
            argv += ["--agent", proposal["agent"]]
        argv.append(proposal.get("prompt") or "<proposer prompt: not rendered, preflight failed>")
        add("propose", "propose", argv, isolate,
            f"the agent writes the candidate inside the isolate; timeout {args.propose_timeout}s; stdout+stderr -> "
            f"{rel(os.path.join(stamp_dir, 'proposer.log'))}", prompt=argv[-1])
    add("candidate", "add", ["git", "add", "-A"], isolate, "stage so new files enter the delta")
    add("candidate", "candidate-diff", ["git", "diff", "--cached", "--binary", pre["head"]], isolate,
        "saved as candidate.diff")
    add("build", "build", cargo_build_argv(args),
        isolate, f"stdout+stderr -> {rel(os.path.join(stamp_dir, 'build.log'))}")
    for side, a_cmd in (("baseline", BASELINE_BINARY), ("candidate", candidate_bin)):
        out_dir = os.path.join(stamp_dir, side)
        add("measure", "replay-run", replay_run_cmd(args, side, 1, a_cmd, out_dir), REPO_ROOT,
            "real agent turns" if side == "baseline" else "real agent turns, isolated binary", side=side, out=out_dir)
    # The floor is the recorded file, or the argument as given when preflight
    # found none (the plan is still shown so the command is visible).
    floor = pre.get("noise", {}).get("abs") or os.path.abspath(args.noise_report)
    add("decide", "ab", ab_cmd(os.path.join(stamp_dir, "baseline"), os.path.join(stamp_dir, "candidate"),
                               floor, os.path.join(stamp_dir, "ab"), args.expect_diff), REPO_ROOT,
        "exit 0 KEEP, 1 REJECT, 2 INVALID, 3 INCONCLUSIVE")
    if args.raise_power and args.max_rounds >= 2:
        base_dirs = [os.path.join(stamp_dir, "baseline")]
        for index in range(2, args.max_rounds + 1):
            for side, a_cmd in (("baseline", BASELINE_BINARY), ("candidate", candidate_bin)):
                out_dir = os.path.join(stamp_dir, f"{side}-r{index}")
                add("raise", "replay-run", replay_run_cmd(args, side, index, a_cmd, out_dir), REPO_ROOT,
                    "only if round 1 is INCONCLUSIVE", side=side, out=out_dir)
            base_dirs.append(os.path.join(stamp_dir, f"baseline-r{index}"))
        raised = os.path.join(stamp_dir, "noise-raised")
        add("raise", "noise", [sys.executable, REPLAY, "--noise", *base_dirs, "--out", raised], REPO_ROOT,
            "floor from the baseline rounds only")
        for index in range(1, args.max_rounds + 1):
            suffix = "" if index == 1 else f"-r{index}"
            add("raise", "ab", ab_cmd(os.path.join(stamp_dir, f"baseline{suffix}"), os.path.join(stamp_dir, f"candidate{suffix}"),
                                      raised, os.path.join(stamp_dir, f"ab{suffix}"), args.expect_diff), REPO_ROOT,
                "re-decide per round, then aggregate")
    if args.apply_on_keep:
        add("apply", "apply-check", ["git", "apply", "--check", os.path.join(stamp_dir, "candidate.diff")], REPO_ROOT,
            "only on KEEP and a clean main tree")
        add("apply", "apply", ["git", "apply", os.path.join(stamp_dir, "candidate.diff")], REPO_ROOT)
    return steps


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def write_json(path, document):
    guard_write(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def append_ledger(line):
    guard_write(os.path.join(LOOP_DIR, "ledger.jsonl"))
    os.makedirs(LOOP_DIR, exist_ok=True)
    with open(os.path.join(LOOP_DIR, "ledger.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")


def read_ledger():
    """Every finished iteration appended so far, oldest first.

    The ledger is the loop's only memory: without reading it back, a rerun
    re-proposes the same patch forever. An unreadable line is skipped rather
    than fatal, so one truncated write cannot block the loop."""
    path = os.path.join(LOOP_DIR, "ledger.jsonl")
    if not os.path.isfile(path):
        return []
    entries = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                entries.append(entry)
    return entries


# ANSI escape sequences (CSI, OSC and the two-character kinds): the agent's
# terminal transcript is painted with them.
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
# A line of the transcript that never belongs to the reply: a tool call
# (`● name`, closed by `✓ name`) or the edge of a thinking block (`╭─ thinking`
# opens it, `╰─ done thinking` closes it, glued to the last thought).
TRANSCRIPT_BOUNDARY_RE = re.compile(r"^\s*●\s|\S*╭─ thinking|\S*╰─")
# The runtime's own lines around a reply: speed / cache notes, tool output
# (`│ …`), a closed tool call, and bracketed notices (`[Info] …`, `[history] …`).
RUNTIME_STATUS_RE = re.compile(r"^\s*(?:↳|│|[✓✗✘]\s\S+\s*$|\[[A-Za-z]+\])")
# The rule the terminal draws under a heading: rendering, not reply text.
HEADING_RULE_RE = re.compile(r"^\s*[─━═]{3,}\s*$")


def is_turn_header(line):
    """Whether a transcript line is the header the runtime prints per request
    (`[model (effort: …) · topic]`): the rule serve/chat.rs applies to the
    same line (is_turn_header_row)."""
    trimmed = line.lstrip()
    return trimmed.startswith("[") and "(effort:" in trimmed and "(remote)" not in trimmed


def trim_status(lines):
    """A reply without the runtime's status lines and blank lines at either end."""
    while lines and (RUNTIME_STATUS_RE.match(lines[0]) or not lines[0].strip()):
        lines = lines[1:]
    while lines and (RUNTIME_STATUS_RE.match(lines[-1]) or not lines[-1].strip()):
        lines = lines[:-1]
    return lines


def clip(text, limit):
    """`text` cut to at most `limit` characters, ending with an ellipsis when
    it was cut, so a reader can tell a capped reply from a whole one."""
    return text if len(text) <= limit else text[:limit - 1] + "…"


def final_reply(log_text):
    """The proposer's last reply, read from its transcript (proposer.log).

    The agent prints one header per request, then optionally a thinking
    block, then its text, then its tool calls. The reply is what follows the
    last of those in the last request, without the runtime's status lines,
    the rules under headings, the colouring and the line breaks, capped at
    REPLY_CHARS. A transcript that stops inside a tool call or a thought (a
    timeout, a crash) has no final reply: its whole last request stands in,
    so the record still says what the proposer was doing. A proposer that is
    not the agent (no marker at all) is recorded as it printed."""
    lines = ANSI_RE.sub("", log_text).splitlines()
    headers = [index for index, line in enumerate(lines) if is_turn_header(line)]
    segment = lines[headers[-1] + 1:] if headers else lines
    start = 0
    for index, line in enumerate(segment):
        if TRANSCRIPT_BOUNDARY_RE.search(line):
            start = index + 1
    body = trim_status([line for line in segment[start:] if not HEADING_RULE_RE.match(line)])
    if not body:
        body = trim_status(segment)
    return clip(" ".join("\n".join(body).split()), REPLY_CHARS)


def prior_attempts(entries, limit=ATTEMPT_HISTORY):
    """The newest attempts, as prompt bullets: what was proposed, what the
    loop decided, and which files it touched. An entry that carries a
    proposal_record is a block: the size of its delta, the paths it touched
    and an excerpt of what its proposer said last. Any other entry (a ledger
    written before the record existed, an external candidate) keeps its one
    line, so nothing in the ledger is hidden from the proposer."""
    lines = []
    for entry in entries[-limit:]:
        sha = (entry.get("candidate_diff_sha256") or "?")[:12]
        reasons = entry.get("reasons") or []
        why = " ".join(str(reasons[0]).split())[:160] if reasons else "no reason recorded"
        head = (f"{entry.get('stamp', '?')}: {entry.get('decision', '?')} "
                f"(exit {entry.get('exit_code', '?')}, aborted in {entry.get('aborted_in') or 'n/a'})")
        proposal = entry.get("proposal_record")
        if not isinstance(proposal, dict):
            paths = ", ".join(entry.get("candidate_paths") or []) or "no files"
            lines.append(f"- {head}; patch {sha}; files {paths}. {why}")
            continue
        size = proposal.get("diff_bytes")
        size_note = f"{size} bytes" if isinstance(size, int) else "size not captured"
        paths = proposal.get("touched_paths")
        paths_note = ", ".join(paths) if paths else ("no files" if paths is not None else "unknown")
        reply = clip(" ".join(str(proposal.get("reply_text") or "").split()), REPLY_EXCERPT_CHARS)
        lines.append(f"- {head}; diff {size_note} (sha256 {sha}); files {paths_note}.\n"
                     f"  said: {reply or 'nothing'}\n"
                     f"  outcome: {why}")
    return lines


def duplicate_attempt(entries, diff_sha256):
    """The earlier iteration that produced this exact patch, if any."""
    for entry in reversed(entries):
        if entry.get("candidate_diff_sha256") == diff_sha256:
            return entry
    return None


def duplicate_patch_reason(entry, diff_sha256):
    """Why a patch the loop already judged is not measured again: the same
    bytes cannot produce a new decision, so the replays would only add noise."""
    paths = ", ".join(entry.get("candidate_paths") or []) or "no files"
    reasons = entry.get("reasons") or [entry.get("decision", "?")]
    return (f"duplicate patch: {diff_sha256[:12]} was already measured in "
            f"{entry.get('stamp', '?')} and decided {entry.get('decision', '?')} "
            f"({paths}); first reason: {' '.join(str(reasons[0]).split())[:200]}. "
            f"Pass --allow-repeat to measure the same patch again.")


def proposal_record(record):
    """The proposal_record of a ledger line: what a --propose iteration's
    proposer did, next to `proposal`, its provenance. The reply and the
    touched paths are captured right after the proposer stops
    (capture_proposal); the delta's sha256 and size come from the capture
    step, None when nothing got that far. An empty diff keeps the reply and
    the paths: that is the attempt a rerun is most likely to repeat. None
    without --propose, or when the proposer never ran."""
    captured = record.get("proposal_record")
    if captured is None:
        return None
    candidate = record.get("candidate") or {}
    return {**captured, "diff_sha256": candidate.get("diff_sha256"), "diff_bytes": candidate.get("diff_bytes")}


def unquote_path(token):
    """Undo git's C-style quoting of a path in a `diff --git` header
    (`"a/\\346\\226\\207.txt"`): its escapes are a subset of Python's string
    escapes, and each octal one is a raw byte of a UTF-8 name."""
    if not (token.startswith('"') and token.endswith('"') and len(token) >= 2):
        return token
    try:
        # literal_eval yields one code point per escaped byte: back to bytes, then UTF-8.
        return ast.literal_eval(token).encode("latin-1").decode("utf-8", "replace")
    except (ValueError, SyntaxError, UnicodeEncodeError):
        return token.strip('"')


def diff_paths(patch_text):
    """Paths a unified diff touches, read from its `diff --git a/x b/y`
    headers: both sides of a rename, new and deleted files included. Git
    quotes a path with special characters C-style and never quotes a plain
    space, so an unquoted header splits at the last ` b/`."""
    paths = []
    for line in patch_text.splitlines():
        if not line.startswith("diff --git "):
            continue
        body = line[len("diff --git "):]
        if body.startswith('"'):
            # A quoted a-side ends at its closing quote; the b-side follows.
            left, _, right = body[1:].partition('" ')
            sides = '"' + left + '"', right
        else:
            left, sep, right = body.rpartition(" b/")
            sides = (left, right) if sep else (body, body[2:])
        for side, prefix in zip(sides, ("a/", "b/")):
            path = unquote_path(side)
            path = path[len(prefix):] if path.startswith(prefix) else path
            if path and path not in paths:
                paths.append(path)
    return paths


def capture_proposal(isolate, log):
    """What the proposer left behind, read right after it exited, failed or
    was killed: the paths `git status` lists in the isolate (before the delta
    is staged, so new files are listed too) and its last reply. Best effort:
    a status or a log that cannot be read is recorded as None, never raised,
    so it cannot mask the proposer's own outcome."""
    try:
        status = git("status", "--porcelain", "-uall", cwd=isolate)
    except (GuardError, RuntimeError, OSError):
        paths = None
    else:
        paths = sorted({path for line in status.splitlines() for path in porcelain_paths(line)})
    try:
        with open(log, "rb") as handle:
            reply = final_reply(handle.read().decode("utf-8", "replace"))
    except OSError:
        reply = None
    return {"reply_text": reply, "touched_paths": paths}


def run_proposer(args, step, stamp_dir, record):
    """Run the proposer once inside the isolate; fills record["proposal"].

    Own process group, stdin closed, stdout+stderr -> proposer.log, killed
    whole at --propose-timeout. CARGO_TARGET_DIR keeps a cargo the agent may
    run writing inside the isolate. A non-zero exit or a timeout is INVALID
    here: no candidate was captured, so nothing is built or replayed."""
    proposal = record["proposal"]
    log = os.path.join(stamp_dir, "proposer.log")
    proposal["attempts"] += 1
    started = time.monotonic()
    try:
        code = run(step["argv"], cwd=step["cwd"], env={"CARGO_TARGET_DIR": os.path.join(step["cwd"], "target")},
                   log_path=log, timeout=args.propose_timeout).returncode
    except subprocess.TimeoutExpired:
        proposal.update(timed_out=True, wall_seconds=round(time.monotonic() - started, 1))
        raise Abort("propose", proposer_timeout_reason(args.propose_timeout, log), decision="INVALID")
    proposal.update(exit_code=code, wall_seconds=round(time.monotonic() - started, 1))
    if code != 0:
        raise Abort("propose", proposer_failed_reason(code, step["argv"][0], log), decision="INVALID")


def execute(args, pre, plan, record):
    """Run the plan; fills `record`; returns the decision name."""
    started = time.monotonic()
    stamp_dir = os.path.join(LOOP_DIR, args.stamp)
    isolate = os.path.join(stamp_dir, "isolate")
    candidate_bin = os.path.join(isolate, "target", "release", "a")
    os.makedirs(guard_write(stamp_dir), exist_ok=False)
    # The floor gap travels with the plan: what --ab will judge without a row.
    # So does the proposer's model and agent (None without --propose).
    write_json(os.path.join(stamp_dir, "plan.json"),
               {"schema": SCHEMA, "stamp": args.stamp, "steps": plan,
                "floor_uncovered": pre.get("floor_uncovered", []), "floor_gap_allowed": bool(pre.get("floor_gap_allowed")),
                "proposal": proposer_identity(args) if args.propose else None})
    write_json(os.path.join(stamp_dir, "preflight.json"), pre)
    record["plan"] = [format_step(step) for step in plan]
    record["candidate"] = dict(pre["candidate"])
    record["noise"] = dict(pre["noise"])

    def check_tree(phase):
        now = outside_loop(git("status", "--porcelain", "-uall").splitlines())
        if now != pre["status_outside_loop"]:
            added = [line for line in now if line not in pre["status_outside_loop"]]
            removed = [line for line in pre["status_outside_loop"] if line not in now]
            raise Abort(phase, "main tree changed outside measurement/loop/ during the iteration; "
                         f"added={added[:10]} removed={removed[:10]}")
        if git("rev-parse", "HEAD").strip() != pre["head"]:
            raise Abort(phase, "HEAD moved during the iteration")

    def run_step(step):
        print(f"+ {format_step(step)}", file=sys.stderr, flush=True)
        argv = step["argv"]
        if argv[0] == "git":
            git(*argv[1:], cwd=step["cwd"], main_apply=step["phase"] == "apply")
            return 0
        if argv[0] == "cargo":
            return run(argv, cwd=step["cwd"], log_path=os.path.join(stamp_dir, "build.log")).returncode
        return run(argv, cwd=step["cwd"]).returncode

    def replay(side, index, a_cmd):
        out_dir = os.path.join(stamp_dir, side if index == 1 else f"{side}-r{index}")
        code = run(replay_run_cmd(args, side, index, a_cmd, out_dir), cwd=REPO_ROOT).returncode
        record["runs"][side].append(rel(out_dir))
        return code

    def ab(base_dir, cand_dir, floor, out_dir):
        code = run(ab_cmd(base_dir, cand_dir, floor, out_dir, args.expect_diff), cwd=REPO_ROOT).returncode
        record["ab"]["reports"].append(rel(os.path.join(out_dir, "rsi_ab.json")))
        record["ab"]["exit_codes"].append(code)
        record["ab"]["verdicts"].append(decision_for(code))
        return code

    record["ab"] = {"reports": [], "exit_codes": [], "verdicts": []}
    try:
        # BASELINE: a stale binary cannot be attributed to HEAD, so the A/B
        # would not be HEAD against HEAD+candidate. Rebuild it, accept it
        # knowingly, or stop here; it is never measured against silently.
        if pre.get("baseline_binary", {}).get("stale"):
            record["stale_baseline"] = True
            if args.rebuild_baseline:
                step = next(step for step in plan if step["kind"] == "rebuild-baseline")
                print(f"+ {format_step(step)}", file=sys.stderr, flush=True)
                before = pre["baseline_binary"]
                log = os.path.join(stamp_dir, "baseline-build.log")
                code = run(step["argv"], cwd=step["cwd"], log_path=log).returncode
                check_tree("baseline")
                binary = os.path.join(REPO_ROOT, BASELINE_BINARY)
                if code != 0 or not os.path.isfile(binary):
                    raise Abort("baseline", f"cargo build exited {code} (see {rel(log)})", decision="INVALID")
                pre["baseline_binary"] = baseline_provenance(binary, pre["head"], rebuilt=True)
                record["baseline_rebuild"] = {"exit_code": code, "sha256_before": before["sha256"],
                                              "sha256_after": pre["baseline_binary"]["sha256"],
                                              "relinked": pre["baseline_binary"]["mtime"] != before["mtime"]}
                record["stale_baseline"] = False
            elif not args.allow_stale_baseline:
                raise Abort("baseline", stale_baseline_reason(pre), decision="INVALID")

        for step in plan:
            if step["phase"] == "baseline":
                continue
            if step["phase"] not in ("candidate", "propose", "build"):
                break
            if step["kind"] == "propose":
                try:
                    run_proposer(args, step, stamp_dir, record)
                finally:
                    # Exit 0, non-zero or timeout: what the proposer touched
                    # and said last belongs to the record either way.
                    record["proposal_record"] = capture_proposal(isolate, os.path.join(stamp_dir, "proposer.log"))
                check_tree("propose")
                continue
            if step["kind"] == "candidate-diff":
                text = git(*step["argv"][1:], cwd=step["cwd"])
                diff_path = os.path.join(stamp_dir, "candidate.diff")
                with open(guard_write(diff_path), "w", encoding="utf-8") as handle:
                    handle.write(text)
                record["candidate"]["diff_sha256"] = sha256_file(diff_path)
                record["candidate"]["diff_bytes"] = os.path.getsize(diff_path)
                record["candidate"]["diff_paths"] = diff_paths(text)
                print(f"+ {format_step(step)}    # -> {rel(diff_path)}", file=sys.stderr, flush=True)
                if args.propose:
                    # The same capture as for an external patch: the delta of
                    # the isolate over HEAD, new files included.
                    record["proposal"].update(patch_sha256=record["candidate"]["diff_sha256"],
                                              empty=empty_candidate_diff(record["candidate"]["diff_sha256"]))
                if empty_candidate_diff(record["candidate"]["diff_sha256"]):
                    # No source delta: both sides are the same source, so any
                    # measured difference would be run-to-run noise. Stop here,
                    # before the build and the replays spend anything.
                    check_tree("candidate")
                    if args.propose:
                        # A proposal that changed nothing is a failed proposal,
                        # not an empty measurement.
                        raise Abort("propose", empty_proposal_reason(
                            record["candidate"]["diff_sha256"], pre["head"],
                            os.path.join(stamp_dir, "proposer.log"), args.propose_timeout), decision="INVALID")
                    raise Abort("candidate", empty_diff_reason(record["candidate"]["diff_sha256"], pre["head"]),
                                decision="INCONCLUSIVE")
                if not getattr(args, "allow_repeat", False):
                    # The ledger is the loop's memory. A patch it already judged
                    # cannot yield a new decision, so re-measuring it spends a
                    # build and two replays to reproduce the same verdict.
                    earlier = duplicate_attempt(read_ledger(), record["candidate"]["diff_sha256"])
                    if earlier is not None:
                        raise Abort("propose" if args.propose else "candidate",
                                    duplicate_patch_reason(earlier, record["candidate"]["diff_sha256"]),
                                    decision="INVALID")
                continue
            code = run_step(step)
            if step["phase"] == "build":
                check_tree("build")
                if code != 0 or not os.path.isfile(candidate_bin):
                    raise Abort("build", f"cargo build exited {code} (see {rel(os.path.join(stamp_dir, 'build.log'))})")
                record["candidate_binary"] = {"path": rel(candidate_bin), "sha256": sha256_file(candidate_bin)}
        check_tree("candidate")

        # MEASURE: identical corpus, timeout, model and agent on both sides.
        for step in plan:
            if step["phase"] != "measure":
                continue
            record["run_exit_codes"][step["side"]] = replay(step["side"], 1, step["argv"][step["argv"].index("--a-cmd") + 1])
        check_tree("measure")
        if not (record["runs"]["baseline"] and record["runs"]["candidate"]):
            raise Abort("measure", "both sides must be replayed before any decision")
        bad = {side: code for side, code in record["run_exit_codes"].items() if code != 0}
        if bad:
            raise Abort("measure", f"replay run exited non-zero (a task produced no signals): {bad}", decision="INVALID")

        # DECIDE
        decision = decision_for(ab(os.path.join(stamp_dir, "baseline"), os.path.join(stamp_dir, "candidate"),
                                   pre["noise"]["abs"], os.path.join(stamp_dir, "ab")))
        check_tree("decide")

        # RAISE
        if decision == "INCONCLUSIVE" and args.raise_power and args.max_rounds >= 2:
            base_dirs = [os.path.join(stamp_dir, "baseline")]
            for index in range(2, args.max_rounds + 1):
                for side, a_cmd in (("baseline", BASELINE_BINARY), ("candidate", candidate_bin)):
                    code = replay(side, index, a_cmd)
                    if code != 0:
                        raise Abort("raise", f"replay run {side}-r{index} exited {code}")
                    if side == "baseline":
                        base_dirs.append(os.path.join(stamp_dir, f"baseline-r{index}"))
            raised = os.path.join(stamp_dir, "noise-raised")
            code_n = run([sys.executable, REPLAY, "--noise", *base_dirs, "--out", raised], cwd=REPO_ROOT).returncode
            if code_n != 0:
                raise Abort("raise", f"--noise over the baseline rounds exited {code_n} (configurations differ)")
            record["noise"]["raised_path"] = rel(os.path.join(raised, "rsi_noise.json"))
            record["noise"]["raised_sha256"] = sha256_file(os.path.join(raised, "rsi_noise.json"))
            record["ab"] = {"reports": [], "exit_codes": [], "verdicts": []}
            for index in range(1, args.max_rounds + 1):
                suffix = "" if index == 1 else f"-r{index}"
                ab(os.path.join(stamp_dir, f"baseline{suffix}"), os.path.join(stamp_dir, f"candidate{suffix}"),
                   raised, os.path.join(stamp_dir, f"ab{suffix}"))
            decision = aggregate_verdicts(record["ab"]["exit_codes"])
            check_tree("raise")

        record["decision"] = decision
        record["exit_code"] = EXIT_CODES[decision]
        record["reasons"] = [f"--ab exit {code}: {decision_for(code)}" for code in record["ab"]["exit_codes"]]

        # APPLY: the only write to the main tree, gated twice.
        if args.apply_on_keep and decision == "KEEP":
            if outside_loop(git("status", "--porcelain", "-uall").splitlines()):
                raise Abort("apply", "--apply-on-keep refused: the main tree is dirty")
            commit = pre["candidate"]["commit"]
            if commit and git_code("merge-base", "--is-ancestor", pre["head"], commit["sha"]) != 0:
                raise Abort("apply", "--apply-on-keep refused: the candidate commit is not based on HEAD")
            patch = os.path.join(stamp_dir, "candidate.diff")
            try:
                git("apply", "--check", patch, cwd=REPO_ROOT, main_apply=True)
                git("apply", patch, cwd=REPO_ROOT, main_apply=True)
            except RuntimeError as exc:
                # A failed apply must keep its record and must not read as a
                # KEEP: git apply checks the whole patch before it writes, so
                # the tree is as it was, and exit 0 would say "applied".
                raise Abort("apply", f"--apply-on-keep: the A/B verdict was KEEP but candidate.diff was not applied "
                                     f"to the main tree: {exc}") from exc
            if git("rev-parse", "HEAD").strip() != pre["head"]:
                raise Abort("apply", "HEAD moved during the iteration")
            after = outside_loop(git("status", "--porcelain", "-uall").splitlines())
            changed = [line for line in after if line not in pre["status_outside_loop"]]
            touched = set(record["candidate"].get("diff_paths") or [])
            stray = [line for line in changed if not all(path in touched for path in porcelain_paths(line))]
            record["applied"] = True
            record["applied_status"] = changed
            record["applied_paths"] = sorted({path for line in changed for path in porcelain_paths(line)})
            record["apply_stray_paths"] = stray
            if stray:
                record["reasons"].append(f"apply: paths changed that candidate.diff does not touch: {stray[:10]}")
        else:
            check_tree("record")
    except Abort as exc:
        record["decision"] = exc.decision
        record["exit_code"] = EXIT_CODES[exc.decision]
        record["aborted_in"] = exc.phase
        record["reasons"] = [exc.reason]
    finally:
        if under(isolate, LOOP_DIR) and os.path.isdir(isolate):
            shutil.rmtree(guard_write(isolate), ignore_errors=True)
        record["wall_seconds"] = round(time.monotonic() - started, 1)
    return record["decision"]


def binary_identity(path, sha256, built_from, basis, **extra):
    """One side's binary: its path, its bytes and the commit it is attributed
    to (`unknown` when none can be), never a lone boolean."""
    return {"path": path, "sha256": sha256, "built_from": built_from, "built_from_basis": basis, **extra}


def ledger_line(args, pre, record):
    """The one JSON line appended to the ledger (see the docstring for the fields)."""
    candidate = record.get("candidate") or pre["candidate"]
    baseline = pre.get("baseline_binary") or {}
    built = record.get("candidate_binary") or {}
    return {
        "schema": SCHEMA, "stamp": args.stamp,
        "candidate_patch_sha256": (candidate.get("patch") or {}).get("sha256"),
        "candidate_commit": (candidate.get("commit") or {}).get("sha"),
        "candidate_diff_sha256": candidate.get("diff_sha256"),
        "head": pre["head"], "rsi_replay_sha256": pre["rsi_replay_sha256"],
        "source_identity": source_identity(pre["head"], candidate.get("diff_sha256"), pre["rsi_replay_sha256"],
                                           (pre.get("corpus") or {}).get("tasks_sha256")),
        "baseline_binary_sha256": baseline.get("sha256"),
        "candidate_binary_sha256": built.get("sha256"),
        "stale_baseline": bool(record.get("stale_baseline")),
        "baseline_binary": binary_identity(baseline.get("path", BASELINE_BINARY), baseline.get("sha256"),
                                           baseline.get("built_from", "unknown"),
                                           baseline.get("built_from_basis", "missing"),
                                           mtime=baseline.get("mtime"), head=pre["head"],
                                           head_committed=baseline.get("head_committed")),
        "candidate_binary": binary_identity(
            built.get("path") or rel(os.path.join(LOOP_DIR, args.stamp, "isolate", "target", "release", "a")),
            built.get("sha256"), pre["candidate"]["base"], "built" if built else "not_built",
            candidate_diff_sha256=candidate.get("diff_sha256")),
        "baseline_rebuild": record.get("baseline_rebuild"),
        "baseline_run_dirs": record.get("runs", {}).get("baseline", []),
        "candidate_run_dirs": record.get("runs", {}).get("candidate", []),
        "noise_report_path": (record.get("noise") or pre.get("noise") or {}).get("path"),
        "noise_report_sha256": (record.get("noise") or pre.get("noise") or {}).get("sha256"),
        # Selected tasks the noise floor has no row for (None when the selection
        # or the floor could not be read), and whether --allow-floor-gap let an
        # empty intersection proceed.
        "floor_uncovered": pre.get("floor_uncovered"),
        "floor_gap_allowed": bool(pre.get("floor_gap_allowed")),
        # True when an isolated-candidate mode (--candidate-commit, --propose)
        # let tracked build-input changes in the main tree through: the
        # candidate came from the isolate, the baseline binary is still the
        # main tree's (preflight.json lists the paths).
        "dirty_build_inputs_ignored": bool(pre.get("dirty_build_inputs_ignored")),
        "ab_report_paths": (record.get("ab") or {}).get("reports", []),
        "decision": record.get("decision"), "exit_code": record.get("exit_code"),
        "aborted_in": record.get("aborted_in"),
        "reasons": record.get("reasons", []), "wall_seconds": record.get("wall_seconds"),
        "applied": bool(record.get("applied")),
        # Paths git apply changed in the main tree (None unless applied).
        "applied_paths": record.get("applied_paths"),
        # Provenance of a --propose candidate (None for an external one): the
        # producer, its budget, how many times it ran, whether it exited or
        # timed out, and the sha256 and emptiness of the patch it produced.
        "proposal": record.get("proposal"),
        # What that proposer said last, the paths it touched in the isolate
        # and the delta it produced (sha256 and size; None until captured).
        # Kept for an empty diff too: the next prompt quotes it.
        "proposal_record": proposal_record(record),
    }


def finish(args, pre, record, dry_run):
    """Record the iteration (ledger + decision.json) and print the summary."""
    line = ledger_line(args, pre, record)
    if not dry_run:
        append_ledger(line)
        write_json(os.path.join(LOOP_DIR, args.stamp, "decision.json"), line)
    if args.json:
        document = dict(line)
        if dry_run:
            document["mode"] = "dry-run"
            document["plan"] = record.get("plan", [])
            document["preflight_problems"] = pre["problems"]
        print(json.dumps(document, indent=2, ensure_ascii=False, sort_keys=True))
        return record.get("exit_code", 2)
    print(f"decision: {record.get('decision')} (exit {record.get('exit_code')})", file=sys.stderr)
    for reason in record.get("reasons", []):
        print(f"  - {reason}", file=sys.stderr)
    if record.get("applied"):
        # Exactly what changed in the main tree, as git reports it.
        print(f"applied: candidate.diff -> main tree, nothing committed; {len(record.get('applied_status') or [])} "
              "change(s):", file=sys.stderr)
        for line in record.get("applied_status") or []:
            print(f"  {line}", file=sys.stderr)
    if not dry_run:
        print(f"ledger: {LOOP_REL}/ledger.jsonl", file=sys.stderr)
        print(f"record: {rel(os.path.join(LOOP_DIR, args.stamp, 'decision.json'))}", file=sys.stderr)
    return record.get("exit_code", 2)


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------

# What the fake answers to `git diff --cached --binary <head>`: a non-empty
# delta, so an iteration reaches the build and the replays unless a test
# passes diff_text="" to pin the empty-diff path.
FAKE_DIFF = "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-a\n+b\n"


class FakeRun:
    """Stand-in for `run`: records every call, answers git / cargo / cp /
    rsi_replay.py from canned results and creates the files the driver later
    reads (candidate binary, rsi_ab.json, rsi_noise.json). No model call, no
    build, no real git."""

    def __init__(self, status=None, statuses=None, ab_codes=(0,), run_codes=None, build_code=0, noise_code=0,
                 diff_text=FAKE_DIFF, real=None, real_programs=(), apply_code=0):
        self.calls = []
        self.statuses = [list(statuses[0])] if statuses else [list(status or [])]
        if statuses:
            self.statuses = [list(entry) for entry in statuses]
        self.ab_codes = list(ab_codes)
        self.run_codes = dict(run_codes or {})
        self.build_code = build_code
        self.noise_code = noise_code
        self.diff_text = diff_text
        self.head = "h" * 40
        # Programs run for real through `real` (the original run): a fake
        # proposer script, or git over a throwaway repository.
        self.real, self.real_programs = real, tuple(real_programs)
        # What `git apply --check` on the main tree exits (the APPLY gate).
        self.apply_code = apply_code

    def status(self):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def __call__(self, argv, cwd=None, env=None, log_path=None, timeout=None):
        self.calls.append((list(argv), cwd))
        program = argv[0]
        if self.real and program in self.real_programs:
            return self.real(argv, cwd=cwd, env=env, log_path=log_path, timeout=timeout)
        if program == "git":
            sub = argv[1]
            if sub == "status":
                lines = self.status()
                return subprocess.CompletedProcess(argv, 0, "".join(line + "\n" for line in lines), "")
            if sub == "rev-parse":
                return subprocess.CompletedProcess(argv, 0, ("c" * 40 if "--verify" in argv else self.head) + "\n", "")
            if sub == "log":
                return subprocess.CompletedProcess(argv, 0, "0\n", "")
            if sub == "diff":
                return subprocess.CompletedProcess(argv, 0, self.diff_text, "")
            if sub == "clone":
                os.makedirs(argv[-1], exist_ok=True)
            if sub == "apply" and "--check" in argv and cwd == REPO_ROOT and self.apply_code:
                return subprocess.CompletedProcess(argv, self.apply_code, "", "error: patch failed: src/x.rs:1\n")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if program == "cp":
            shutil.copy(argv[1], argv[2])
            return subprocess.CompletedProcess(argv, 0, "", "")
        if program == "cargo":
            if self.build_code == 0:
                binary = os.path.join(cwd, "target", "release", "a")
                os.makedirs(os.path.dirname(binary), exist_ok=True)
                with open(binary, "wb") as handle:
                    handle.write(b"candidate-binary")
            return subprocess.CompletedProcess(argv, self.build_code, "", "")
        if program == sys.executable and len(argv) > 1 and argv[1].endswith("rsi_replay.py"):
            rest = argv[2:]
            if "--list" in rest:
                rows = [{"task_id": "rsi-day-aaaa1111", "verdict": "replay"},
                        {"task_id": "rsi-week-bbbb2222", "verdict": "unsafe"}]
                return subprocess.CompletedProcess(argv, 0, "".join(json.dumps(row) + "\n" for row in rows), "")
            if "--run" in rest:
                out_dir = rest[rest.index("--out") + 1]
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "rsi_replay.json"), "w", encoding="utf-8") as handle:
                    handle.write("{}\n")
                side = "baseline" if rest[rest.index("--a-cmd") + 1] == BASELINE_BINARY else "candidate"
                return subprocess.CompletedProcess(argv, self.run_codes.get(side, 0), "", "")
            if "--ab" in rest:
                out_dir = rest[rest.index("--out") + 1]
                os.makedirs(out_dir, exist_ok=True)
                code = self.ab_codes.pop(0) if self.ab_codes else 3
                with open(os.path.join(out_dir, "rsi_ab.json"), "w", encoding="utf-8") as handle:
                    json.dump({"verdict": decision_for(code)}, handle)
                return subprocess.CompletedProcess(argv, code, "", "")
            if "--noise" in rest:
                out_dir = rest[rest.index("--out") + 1]
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "rsi_noise.json"), "w", encoding="utf-8") as handle:
                    handle.write("{}\n")
                return subprocess.CompletedProcess(argv, self.noise_code, "", "")
        return subprocess.CompletedProcess(argv, 1, "", f"unexpected command {argv}")


class FakeRunStale(FakeRun):
    """FakeRun whose HEAD was committed long after the real baseline binary was
    written, so target/release/a is stale. Its cargo never writes into the main
    tree: the --rebuild-baseline step must leave REPO_ROOT's target/ as it is
    (the base fake answers cargo by writing cwd/target/release/a)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rebuild_log = None

    def __call__(self, argv, cwd=None, env=None, log_path=None, timeout=None):
        if argv[0] == "git" and argv[1] == "log":
            self.calls.append((list(argv), cwd))
            return subprocess.CompletedProcess(argv, 0, "9999999999\n", "")
        if argv[0] == "cargo" and cwd == REPO_ROOT:
            self.calls.append((list(argv), cwd))
            self.rebuild_log = log_path
            return subprocess.CompletedProcess(argv, self.build_code, "", "")
        return super().__call__(argv, cwd, env, log_path, timeout)


def cmd_selftest():
    failures = []

    def check(name, condition):
        print(f"  {'ok  ' if condition else 'FAIL'} {name}")
        if not condition:
            failures.append(name)

    def raises_guard(func, *func_args, **kwargs):
        try:
            func(*func_args, **kwargs)
        except GuardError:
            return True
        return False

    # ---- Pure logic -------------------------------------------------------
    check("decision: --ab exit codes map to KEEP/REJECT/INVALID/INCONCLUSIVE",
          [decision_for(code) for code in (0, 1, 2, 3)] == ["KEEP", "REJECT", "INVALID", "INCONCLUSIVE"])
    check("decision: an unknown exit code is INVALID, never KEEP",
          decision_for(4) == "INVALID" and decision_for(-9) == "INVALID" and decision_for(None) == "INVALID")
    check("aggregate: KEEP only when every round passes",
          aggregate_verdicts([0, 0, 0]) == "KEEP" and aggregate_verdicts([0, 3]) == "INCONCLUSIVE"
          and aggregate_verdicts([3, 3]) == "INCONCLUSIVE" and aggregate_verdicts([]) == "INVALID")
    check("aggregate: any REJECT wins over INCONCLUSIVE, any INVALID wins over REJECT",
          aggregate_verdicts([0, 1]) == "REJECT" and aggregate_verdicts([1, 3]) == "REJECT"
          and aggregate_verdicts([1, 2]) == "INVALID" and aggregate_verdicts([0, 2]) == "INVALID")
    check("empty diff: only the sha256 of zero bytes is an empty candidate.diff",
          empty_candidate_diff(EMPTY_SHA256) and not empty_candidate_diff("ab" * 32) and not empty_candidate_diff(None)
          and hashlib.sha256(b"").hexdigest() == EMPTY_SHA256)
    check("source identity: same_source follows the delta alone, None until the diff exists; no binary key",
          source_identity("h", EMPTY_SHA256, "r", "p")["same_source"] is True
          and source_identity("h", "ab" * 32, "r", "p")["same_source"] is False
          and source_identity("h", None, "r", "p")["same_source"] is None
          and set(source_identity("h", EMPTY_SHA256, "r", "p"))
          == {"head", "candidate_diff_sha256", "rsi_replay_sha256", "corpus_tasks_sha256", "same_source"})
    check("expect-diff: the default names fingerprint keys (no dotted form the CLI refuses)",
          EXPECT_DIFF == "binary_sha256,head" and "." not in EXPECT_DIFF)
    check("diff paths: read from diff --git headers",
          diff_paths("diff --git a/x.rs b/x.rs\n--- a/x.rs\n+++ b/x.rs\ndiff --git a/y b/y\n") == ["x.rs", "y"])
    hint = noise_hint("measurement/noise", ["measurement/replay/a", "measurement/replay/b"], ["rsi-day-1"])
    check("noise hint: names the floor and the exact --noise command over the existing replays",
          "noise floor missing: measurement/noise" in hint
          and "--noise measurement/replay/a measurement/replay/b --out measurement/noise" in hint and "n=2" in hint)
    check("noise hint: three replays are spelled out for full power",
          all(f"noise-{index}" in hint for index in (1, 2, 3)) and "--task rsi-day-1" in hint)

    # ---- Proposer prompt --------------------------------------------------
    # The mirror must equal the harness's own table: rsi_replay.py is read as
    # data here (ast), never imported.
    with open(REPLAY, encoding="utf-8") as handle:
        harness_classes = [ast.literal_eval(node.value) for node in ast.parse(handle.read()).body
                           if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == "AB_CLASSES" for target in node.targets)]
    check("metric classes: METRIC_CLASSES mirrors rsi_replay.py AB_CLASSES exactly",
          harness_classes == [METRIC_CLASSES] and set(METRIC_CLASSES) == {"cost", "progress", "guard", "descriptive"}
          and "requests" in METRIC_CLASSES["cost"] and "request_errors" in METRIC_CLASSES["guard"])
    with open(PROPOSER_PROMPT, encoding="utf-8") as handle:
        template = handle.read()
    text, unresolved = render_proposer_prompt(
        template, "h" * 40, 900,
        [{"task_id": "rsi-day-aaaa1111", "tier": "day", "replay_class": "local_repo", "prompt": "a\nb"}],
        METRIC_CLASSES, {"requests": {"spread_pct": 22.2, "n": 3}})
    check("proposer prompt: every placeholder is filled from the tasks, the classes and the floor; none is left",
          unresolved == [] and "{{" not in text and "h" * 40 in text and "at most 900 seconds" in text
          and "`rsi-day-aaaa1111` (tier day, replay class local_repo): a b" in text
          and "- cost: requests (noise +/-22.2%, n=3), prompt_tokens (no floor row)" in text
          and "- guard: request_errors (no floor row)" in text and "1 total" in text)
    check("proposer prompt: states the objective (a measured cost metric, no behaviour change), the tests and the clone boundary",
          all(phrase in text for phrase in ("Reduce a measured **cost** metric", "without changing behaviour",
                                            "keep the workspace's own tests passing", "Edit only files inside this clone",
                                            "uncommitted", "INVALID")))
    # The deliverable, pinned sentence by sentence on whitespace-collapsed text
    # (rewrapping the template cannot loosen it): the reply is ignored, the
    # diff is the candidate, an unwritten turn is discarded, and the failure
    # this wording exists to prevent (options plus a closing next step) is
    # named as forbidden.
    flat = " ".join(text.split())
    cost_list = ", ".join(f"`{metric}`" for metric in METRIC_CLASSES["cost"][:-1]) + f" and `{METRIC_CLASSES['cost'][-1]}`"
    check("proposer prompt: the template carries exactly the six placeholders the loop fills, no more and none missing",
          set(re.findall(r"\{\{([A-Z_]+)\}\}", template))
          == {"HEAD", "TIMEOUT", "TASK_COUNT", "TASKS", "METRICS", "ATTEMPTS"})
    check("proposer prompt: the only accepted output is an applied edit: the reply is ignored, git diff is the "
          "candidate, an unwritten turn is discarded, and a described change scores nothing",
          all(phrase in flat for phrase in (
              "Your reply text is ignored.", "the loop runs `git diff` in this clone and takes that as the candidate",
              "A turn that writes no file is a discarded attempt",
              "A proposal that describes a change instead of making it scores nothing")))
    check("proposer prompt: plans, options and a closing next step are forbidden by name",
          all(phrase in flat for phrase in (
              "Do not reply with a plan, a list of options, a recommendation",
              "closing \"suggested next step\" / \"next iteration\" section",
              "option 1 / option 2 / option 3", "stop and make the edit instead")))
    check("proposer prompt: the budget is explicit: at most 2 files, the smallest input-side edit, only the cost "
          "class decides and completion / reasoning tokens cannot earn a PASS",
          "Touch at most 2 files" in flat and "the smallest edit that reduces input-side cost" in flat
          and f"the `cost` class: {cost_list}" in flat
          and "`completion_tokens` and `reasoning_tokens` are `descriptive`" in flat
          and "can never earn a PASS" in flat
          and not {"completion_tokens", "reasoning_tokens"} & set(METRIC_CLASSES["cost"]))
    check("proposer prompt: the exit hatch is one line and no plan: write nothing and say so",
          "Write nothing and say so in one line" in flat and "Do not dump a plan" in flat
          and "that is an acceptable outcome, a plan is not" in flat)
    check("proposer prompt: earlier attempts are shown with what they said and touched, and repeating one is "
          "named as a wasted attempt",
          all(phrase in flat for phrase in (
              "Each entry shows what that proposer said last, which files it touched",
              "Repeating one of them wastes the attempt: the judge has already seen every patch listed here",
              "an entry with a 0-byte diff is an idea an earlier proposer already worked through",
              "Make a different change, or decline.")))
    check("proposer prompt: a placeholder the loop cannot fill is reported, never rendered silently",
          render_proposer_prompt("x {{NOPE}} {{HEAD}}", "h", 1, [], METRIC_CLASSES, {})[1] == ["NOPE"]
          and render_proposer_prompt("no placeholders", "h", 1, [], METRIC_CLASSES, {})[1] == [])
    check("proposer session id: the prefix and the stamp, only [A-Za-z0-9_-], at most 128 bytes",
          proposer_session_id("20261203-121435") == "rsi-propose-20261203-121435"
          and re.fullmatch(r"[A-Za-z0-9_-]+", proposer_session_id("a.b c")) and len(proposer_session_id("x" * 200)) == 128)
    check("self-reference rule: taken from the corpus builder, so every proposer id the loop derives is excluded there",
          rsi_corpus.self_reference_reason(proposer_session_id("20261203-121435"), set()) is not None
          and rsi_corpus.self_reference_reason(proposer_session_id("a.b c"), set()) is not None
          and rsi_corpus.self_reference_reason(proposer_session_id("x" * 200), set()) is not None
          and rsi_corpus.self_reference_reason("aaaaaaaa-0000-4000-8000-000000000000", set()) is None
          and rsi_corpus.self_reference_reason("aaaaaaaa-0000-4000-8000-000000000000",
                                               {"aaaaaaaa-0000-4000-8000-000000000000"}) is not None)
    check("diff paths: both sides of a rename, a quoted non-ASCII name and a plain space are read exactly",
          diff_paths("diff --git a/docs/a.txt b/docs/renamed.txt\n") == ["docs/a.txt", "docs/renamed.txt"]
          and diff_paths('diff --git "a/\\346\\226\\207.txt" "b/\\346\\226\\207.txt"\n') == ["文.txt"]
          and diff_paths("diff --git a/docs/with space.txt b/docs/with space.txt\n") == ["docs/with space.txt"]
          and unquote_path("plain") == "plain")

    # ---- Proposal memory --------------------------------------------------
    # An `a` turn as proposer.log holds it: one header per request, a thinking
    # block, the text, then the tool calls; the runtime's status lines around
    # them; ANSI colouring and a cursor return before a closed tool call.
    header = "[m (effort: low) · # RSI proposal]"
    transcript = "\n".join([
        "[Info] 第 1 次请求 10s 内未返回响应头",
        f"\x1b[38;2;166;166;146m[\x1b[38;2;166;226;46m{header}\x1b[0m",
        "\x1b[38;2;215;215;201mI'll start by reading.\x1b[0m",
        "\x1b[38;2;102;217;239m●\x1b[0m \x1b[38;2;248;248;242mread_file\x1b[0m",
        "\r\x1b[2K  \x1b[38;2;166;226;46m✓\x1b[0m read_file",
        f"[{header}]", "╭─ thinking", "cut off",
        f"[{header}]", "╭─ thinking", "wrap up", "Keep it short.╰─ done thinking",
        "  ↳ speed · reasoning 9 tok @ 3 tok/s",
        "[Info] ⌛ Validating final response…",
        "\x1b[38;2;215;215;201mNo safe small edit found:\x1b[0m",
        "\x1b[38;2;215;215;201mthe  dedup  window\x1b[0m",
        "\x1b[38;2;215;215;201mis risky.\x1b[0m",
        "What is missing", "───────────────",
        "\x1b[38;2;215;215;201mA safe way to shrink the prompt.\x1b[0m",
        "[history] persisted context-budget compaction: 1 -> 2 chars",
    ])
    check("final reply: the text after the last request's thinking block, without colouring, status lines, "
          "heading rules or line breaks; a proposer that prints no marker is recorded as it printed",
          final_reply(transcript)
          == "No safe small edit found: the dedup window is risky. What is missing A safe way to shrink the prompt."
          and final_reply("proposer: nothing to change\n") == "proposer: nothing to change"
          and final_reply("") == ""
          and final_reply(f"[{header}]\n  ↳ speed · output 5 tok\nDone: edited x.rs\n") == "Done: edited x.rs")
    check("final reply: a run that stopped inside a tool call or a thought records its last request instead, "
          "and the cap ends in an ellipsis",
          final_reply(f"[{header}]\n╭─ thinking\nstill looking\n● execute_command\n│ $ grep -rn x src\n")
          == "╭─ thinking still looking ● execute_command"
          and final_reply(f"[{header}]\n╭─ thinking\nLet me check dedup.rs next\n") == "Let me check dedup.rs next"
          and final_reply("x" * 5000) == "x" * 3999 + "…" and len(final_reply("x" * 5000)) == REPLY_CHARS)
    recorded = {"stamp": "20261203-172050", "decision": "INVALID", "exit_code": 2, "aborted_in": "propose",
                "candidate_diff_sha256": EMPTY_SHA256,
                "reasons": ["the proposer changed nothing:  candidate.diff\nis empty"],
                "proposal_record": {"reply_text": "No safe small edit found:\n  the  dedup  window\nis risky.",
                                    "touched_paths": [], "diff_sha256": EMPTY_SHA256, "diff_bytes": 0}}
    block = prior_attempts([recorded])[0]
    check("prior attempts: an entry with a proposal_record renders a block: stamp, decision, diff bytes, touched "
          "paths and an excerpt of the reply with its whitespace collapsed",
          block == "- 20261203-172050: INVALID (exit 2, aborted in propose); diff 0 bytes (sha256 e3b0c44298fc); "
          "files no files.\n  said: No safe small edit found: the dedup window is risky.\n"
          "  outcome: the proposer changed nothing: candidate.diff is empty")
    sized = dict(recorded, proposal_record={**recorded["proposal_record"], "reply_text": "y" * 1000,
                                            "touched_paths": ["src/a.rs", "src/b.rs"], "diff_bytes": 1234})
    check("prior attempts: the excerpt is the first REPLY_EXCERPT_CHARS characters, the paths are listed and "
          "the size is the diff's",
          prior_attempts([sized])[0].split("\n")[1] == "  said: " + "y" * (REPLY_EXCERPT_CHARS - 1) + "…"
          and prior_attempts([sized])[0].startswith(
              "- 20261203-172050: INVALID (exit 2, aborted in propose); diff 1234 bytes (sha256 e3b0c44298fc); "
              "files src/a.rs, src/b.rs."))
    legacy = {"stamp": "20261203-170007", "decision": "KEEP", "exit_code": 0, "aborted_in": None,
              "candidate_diff_sha256": "abc123def4567890", "reasons": ["--ab exit 0: KEEP"]}
    one_line = "- 20261203-170007: KEEP (exit 0, aborted in n/a); patch abc123def456; files no files. --ab exit 0: KEEP"
    check("prior attempts: an entry written before the record existed keeps its one line, with or without a "
          "null proposal_record, and still lists candidate_paths",
          prior_attempts([legacy]) == [one_line] and prior_attempts([dict(legacy, proposal_record=None)]) == [one_line]
          and prior_attempts([dict(legacy, candidate_paths=["src/x.rs"])])
          == [one_line.replace("files no files", "files src/x.rs")])
    window = [dict(legacy, stamp=f"s{index}") for index in range(3)] + [recorded, dict(legacy, stamp="s9"), sized]
    check("prior attempts: the newest ATTEMPT_HISTORY entries are shown in order, each in its own form",
          [line.split("\n")[0] for line in prior_attempts(window)]
          == [one_line.replace("20261203-170007", "s1"), one_line.replace("20261203-170007", "s2"),
              block.split("\n")[0], one_line.replace("20261203-170007", "s9"), prior_attempts([sized])[0].split("\n")[0]]
          and len(prior_attempts(window)) == ATTEMPT_HISTORY)
    check("proposal record: the captured reply and paths plus the delta's sha256 and size; None without a capture",
          proposal_record({}) is None and proposal_record({"proposal": {"attempts": 0}}) is None
          and proposal_record({"proposal_record": {"reply_text": "r", "touched_paths": []}})
          == {"reply_text": "r", "touched_paths": [], "diff_sha256": None, "diff_bytes": None}
          and proposal_record({"proposal_record": {"reply_text": "r", "touched_paths": ["x.rs"]},
                               "candidate": {"diff_sha256": EMPTY_SHA256, "diff_bytes": 0}})
          == {"reply_text": "r", "touched_paths": ["x.rs"], "diff_sha256": EMPTY_SHA256, "diff_bytes": 0})
    rendered, _ = render_proposer_prompt(template, "h" * 40, 900, [], METRIC_CLASSES, {},
                                         prior_attempts([legacy, recorded]))
    check("proposer prompt: the attempt blocks land where {{ATTEMPTS}} stood, ahead of the budget",
          f"{one_line}\n{block}\n" in rendered and "none yet" not in rendered
          and rendered.index(block) < rendered.index("## Budget"))

    # ---- Guards (real functions, no subprocess) ---------------------------
    scratch = tempfile.mkdtemp(prefix="rsi-loop-selftest-")
    real_run, real_loop_dir = run, LOOP_DIR
    globals()["LOOP_DIR"] = scratch
    isolate = os.path.join(scratch, "stamp", "isolate")
    try:
        check("git guard: commit/push/reset/stash are refused everywhere",
              all(raises_guard(guard_git, [sub], isolate) and raises_guard(guard_git, [sub], REPO_ROOT)
                  for sub in ("commit", "push", "reset", "stash")))
        check("git guard: checkout of the main tree is refused; only --detach inside the isolate passes",
              raises_guard(guard_git, ["checkout", "main"], REPO_ROOT)
              and raises_guard(guard_git, ["checkout", "--detach", "abc"], REPO_ROOT)
              and raises_guard(guard_git, ["checkout", "main"], isolate)
              and not raises_guard(guard_git, ["checkout", "--detach", "abc"], isolate))
        check("git guard: apply/add/remote are isolate-only and remote is `remove origin` only",
              raises_guard(guard_git, ["apply", "p"], REPO_ROOT) and raises_guard(guard_git, ["add", "-A"], REPO_ROOT)
              and raises_guard(guard_git, ["remote", "remove", "origin"], REPO_ROOT)
              and not raises_guard(guard_git, ["add", "-A"], isolate)
              and not raises_guard(guard_git, ["remote", "remove", "origin"], isolate)
              and raises_guard(guard_git, ["remote", "add", "x", "y"], isolate))
        check("git guard: apply on the main tree needs the gate; --check is read-only",
              not raises_guard(guard_git, ["apply", "--check", "p"], REPO_ROOT)
              and raises_guard(guard_git, ["apply", "p"], REPO_ROOT)
              and not raises_guard(guard_git, ["apply", "p"], REPO_ROOT, main_apply=True)
              and not raises_guard(guard_git, ["apply", "p"], isolate))
        check("git guard: clone destination must be under measurement/loop/",
              raises_guard(guard_git, ["clone", "--local", "x", "/tmp/elsewhere"], REPO_ROOT)
              and not raises_guard(guard_git, ["clone", "--local", "x", isolate], REPO_ROOT))
        check("git guard: read-tree needs a temporary index outside the repo",
              raises_guard(guard_git, ["read-tree", "HEAD"], REPO_ROOT)
              and raises_guard(guard_git, ["read-tree", "HEAD"], REPO_ROOT,
                               env={"GIT_INDEX_FILE": os.path.join(REPO_ROOT, ".git", "index")})
              and not raises_guard(guard_git, ["read-tree", "HEAD"], REPO_ROOT,
                                   env={"GIT_INDEX_FILE": os.path.join(tempfile.gettempdir(), "idx")}))
        check("git guard: an unlisted subcommand is refused, read-only ones pass on the main tree",
              raises_guard(guard_git, ["gc"], REPO_ROOT) and raises_guard(guard_git, ["reflog"], REPO_ROOT)
              and not raises_guard(guard_git, ["rev-parse", "HEAD"], REPO_ROOT)
              and not raises_guard(guard_git, ["status", "--porcelain"], REPO_ROOT)
              and not raises_guard(guard_git, ["diff", "--cached"], REPO_ROOT))

        def write_refused(path):
            return raises_guard(guard_write, path)

        check("write guard: only measurement/loop/ is writable",
              write_refused(os.path.join(REPO_ROOT, "Makefile"))
              and write_refused(os.path.join(REPO_ROOT, "measurement", "replay", "x"))
              and write_refused("/etc/passwd")
              and not write_refused(os.path.join(scratch, "stamp", "decision.json")))
        check("status: lines under measurement/loop/ are ignored, others kept",
              outside_loop(["?? measurement/loop/", " M src/x.rs", "?? measurement/loop/s/ab/rsi_ab.json"]) == [" M src/x.rs"])
        check("status: a rename is ignored only when both sides are under measurement/loop/",
              outside_loop(["R  measurement/loop/a -> measurement/loop/b"]) == []
              and outside_loop(["R  src/a -> measurement/loop/b"]) != [])
        check("preflight: tracked changes under the build inputs are dirty; untracked and other paths are not",
              dirty_build_inputs(["M  src/bin/ai/mod.rs", " M crates/x/src/lib.rs", "?? src/new.rs",
                                  "M  docs/readme.md", "?? measurement/loop/x"])
              == ["M  src/bin/ai/mod.rs", " M crates/x/src/lib.rs"])

        def modes(**kw):
            fields = {"candidate_commit": None, "propose": False}
            fields.update(kw)
            return isolated_candidate(argparse.Namespace(**fields))
        check("preflight: the isolated-candidate predicate is falsy for a worktree patch and names every mode "
              "in effect otherwise",
              modes() == "" and modes(candidate_commit="HEAD~1").startswith("--candidate-commit HEAD~1")
              and modes(propose=True).startswith("--propose")
              and "--candidate-commit HEAD~1" in modes(candidate_commit="HEAD~1", propose=True)
              and "--propose" in modes(candidate_commit="HEAD~1", propose=True))

        # ---- Fixtures -----------------------------------------------------
        corpus = os.path.join(scratch, "corpus")
        os.makedirs(corpus)
        tasks_bytes = b'{"task_id": "rsi-day-aaaa1111"}\n'
        with open(os.path.join(corpus, "tasks.jsonl"), "wb") as handle:
            handle.write(tasks_bytes)
        with open(os.path.join(corpus, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest()}, handle)
        def write_floor(path, task_ids, overall=None):
            # A rsi_noise.v1 file as rsi_replay.py --noise writes it: one row
            # per task it covers (what the coverage preflight reads) and, with
            # --propose, the overall rows the prompt is rendered from.
            document = {"schema": "rsi_noise.v1", "common_tasks": list(task_ids),
                        "tasks": [{"task_id": task_id, "metrics": []} for task_id in task_ids]}
            if overall is not None:
                document["overall"] = {"tasks": len(task_ids), "metrics": overall}
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            return path

        # No overall rows: --propose must refuse it.
        floor = write_floor(os.path.join(scratch, "floor", "rsi_noise.json"), ["rsi-day-aaaa1111"])
        patch = os.path.join(scratch, "noop.patch")
        with open(patch, "w", encoding="utf-8") as handle:
            handle.write("diff --git a/README.md b/README.md\n")

        # A floor with overall rows: --propose renders the prompt from them.
        rich_floor = write_floor(os.path.join(scratch, "floor-rich", "rsi_noise.json"), ["rsi-day-aaaa1111"],
                                 overall=[{"metric": "requests", "n": 3, "spread_pct": 22.2},
                                          {"metric": "request_errors", "n": 3, "spread_pct": None}])

        # Fake proposers: real scripts, run for real inside the isolate, each
        # standing for one way a proposer run can end.
        proposers = os.path.join(scratch, "proposers")
        os.makedirs(proposers)

        def script(name, body):
            path = os.path.join(proposers, name)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/sh\n" + body)
            os.chmod(path, 0o755)
            return path

        def read_text(path):
            with open(path, encoding="utf-8") as handle:
                return handle.read()

        def raises(exc_class, func, *func_args):
            try:
                func(*func_args)
            except exc_class:
                return True
            return False

        writer = script("writer", 'echo "proposer: wrote PROPOSED.md"\necho proposed > PROPOSED.md\n')
        nothing = script("nothing", 'echo "proposer: nothing to change"\n')
        failing = script("failing", 'echo "proposer: boom" >&2\nexit 3\n')
        slow = script("slow", 'echo "proposer: starting"\nsleep 30\n')
        # A real change for the real-git cases: one modified file, one new file.
        git_writer = script("git_writer", "printf 'fn main() { println!(\"proposed\"); }\\n' > src/lib.rs\n"
                                          "printf 'pub fn new() {}\\n' > src/new_file.rs\necho \"proposer: done\"\n")

        check("floor rows: the overall metrics with their spread and n; a floor without rows is refused",
              floor_rows(rich_floor) == {"requests": {"spread_pct": 22.2, "n": 3},
                                         "request_errors": {"spread_pct": None, "n": 3}}
              and raises(ValueError, floor_rows, floor))
        check("corpus tasks: a unique fragment selects its task; no or several hits are refused",
              corpus_tasks(corpus, ["aaaa"]) == [{"task_id": "rsi-day-aaaa1111"}]
              and raises(ValueError, corpus_tasks, corpus, ["zzz"]))

        def iterate(extra, fake, stamp, with_task=True, floor_path=floor, allow_repeat=True,
                    corpus_path=corpus, task="rsi-day-aaaa1111"):
            # Every case below measures the same fixture patch to exercise the
            # decision mapping, so the duplicate guard is waived by default
            # here; the duplicate cases pass allow_repeat=False to pin it.
            globals()["run"] = fake
            out, err = io.StringIO(), io.StringIO()
            argv = ["--stamp", stamp, "--noise-report", floor_path, "--corpus", corpus_path]
            if with_task:
                argv += ["--task", task]
            if allow_repeat:
                argv += ["--allow-repeat"]
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main([*argv, *extra])
            # LOOP_DIR, not scratch: the real-git cases move it into their repo.
            ledger_path = os.path.join(LOOP_DIR, "ledger.jsonl")
            lines = []
            if os.path.isfile(ledger_path):
                with open(ledger_path, encoding="utf-8") as handle:
                    lines = [json.loads(line) for line in handle if line.strip()]
            return code, fake, [line for line in lines if line["stamp"] == stamp], out.getvalue(), err.getvalue()

        def calls_with(fake, flag):
            return [argv for argv, _ in fake.calls if flag in argv]

        def main_applies(fake):
            return [argv for argv, cwd in fake.calls if argv[:2] == ["git", "apply"] and cwd == REPO_ROOT]

        def no_clone(fake):
            return not [a for a, _ in fake.calls if a[1:2] == ["clone"]]

        required = {"stamp", "candidate_patch_sha256", "candidate_commit", "head", "baseline_binary_sha256",
                    "candidate_binary_sha256", "baseline_run_dirs", "candidate_run_dirs", "noise_report_path",
                    "noise_report_sha256", "ab_report_paths", "decision", "exit_code", "reasons", "wall_seconds",
                    "floor_uncovered", "floor_gap_allowed", "dirty_build_inputs_ignored"}

        # ---- Guard reaches the real call path -----------------------------
        fake = FakeRun()
        globals()["run"] = fake
        check("git(): a refused command raises GuardError before any subprocess runs",
              raises_guard(git, "commit", "-m", "x", cwd=isolate)
              and raises_guard(git, "checkout", "main", cwd=REPO_ROOT)
              and not [argv for argv, _ in fake.calls if argv[0] == "git"])

        # ---- KEEP, no apply ------------------------------------------------
        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "keep")
        line = ledger[-1] if ledger else {}
        stamp_dir = os.path.join(scratch, "keep")
        check("iteration: --ab exit 0 is KEEP, driver exit 0, nothing applied",
              code == 0 and line.get("decision") == "KEEP" and line.get("exit_code") == 0 and line.get("applied") is False)
        check("iteration: the ledger line carries every required field",
              required <= set(line) and line.get("candidate_patch_sha256") == hashlib.sha256(open(patch, "rb").read()).hexdigest()
              and line.get("head") == fake.head and line.get("candidate_commit") is None
              and line.get("baseline_run_dirs") == [os.path.join(stamp_dir, "baseline")]
              and line.get("candidate_run_dirs") == [os.path.join(stamp_dir, "candidate")]
              and line.get("ab_report_paths") == [os.path.join(stamp_dir, "ab", "rsi_ab.json")]
              and line.get("noise_report_path") == floor and line.get("noise_report_sha256") == sha256_file(floor))
        with open(os.path.join(stamp_dir, "decision.json"), encoding="utf-8") as handle:
            check("iteration: decision.json mirrors the ledger line", json.load(handle) == line)
        check("iteration: an external candidate records no proposal_record", line.get("proposal_record") is None)
        # ---- The ledger is read back: a patch already judged is refused ------
        dup_fake = FakeRun(ab_codes=[0])
        dup_code, dup_fake, dup_ledger, _, _ = iterate(["--candidate-patch", patch], dup_fake, "dup",
                                                       allow_repeat=False)
        dup = dup_ledger[-1] if dup_ledger else {}
        check("duplicate: a patch the ledger already judged is refused, exit 2, before any build or replay",
              dup_code == 2 and dup.get("decision") == "INVALID"
              and "duplicate patch" in (dup.get("reasons") or [""])[0]
              and dup.get("aborted_in") == "candidate"
              and not calls_with(dup_fake, "--run")
              and not [argv for argv, _ in dup_fake.calls if argv[:2] == ["cargo", "build"]])
        check("duplicate: --allow-repeat measures the very same patch again",
              iterate(["--candidate-patch", patch], FakeRun(ab_codes=[0]), "dup2")[0] == 0)
        runs = calls_with(fake, "--run")
        check("measure: two replays with identical corpus/timeout/model/agent, different --a-cmd, --out and --stamp",
              len(runs) == 2
              and [run[run.index("--a-cmd") + 1] for run in runs]
              == [BASELINE_BINARY, os.path.join(stamp_dir, "isolate", "target", "release", "a")]
              and [run[run.index("--out") + 1] for run in runs] == [os.path.join(stamp_dir, "baseline"), os.path.join(stamp_dir, "candidate")]
              and all(run[run.index("--corpus") + 1] == corpus and run[run.index("--timeout") + 1] == "600"
                      and "--model" not in run and "--agent" not in run for run in runs)
              and runs[0][runs[0].index("--stamp") + 1] != runs[1][runs[1].index("--stamp") + 1])
        ab = calls_with(fake, "--ab")
        check("decide: --ab carries the floor and --expect-diff and writes its report under the stamp dir",
              len(ab) == 1 and ab[0][ab[0].index("--noise-report") + 1] == floor
              and ab[0][ab[0].index("--expect-diff") + 1] == EXPECT_DIFF
              and ab[0][ab[0].index("--out") + 1] == os.path.join(stamp_dir, "ab"))
        isolate = os.path.join(stamp_dir, "isolate")
        git_calls = [(argv, cwd) for argv, cwd in fake.calls
                     if argv[0] == "git" and (cwd == isolate or argv[1] == "clone")]
        check("candidate: clone, detached checkout, remote removed, patch checked then applied inside the isolate, delta staged",
              [argv[1] for argv, _ in git_calls] == ["clone", "checkout", "remote", "apply", "apply", "add", "diff"]
              and "--check" in git_calls[3][0] and "--check" not in git_calls[4][0]
              and all(cwd == isolate for _, cwd in git_calls[1:])
              and git_calls[0][1] == REPO_ROOT and git_calls[1][0][-1] == fake.head and "--detach" in git_calls[1][0])
        check("candidate: the gitignored Cargo.lock is pinned into the isolate",
              any(argv[0] == "cp" and argv[1] == os.path.join(REPO_ROOT, "Cargo.lock")
                  and argv[2] == os.path.join(stamp_dir, "isolate", "Cargo.lock") for argv, _ in fake.calls))
        check("build: cargo runs inside the isolate with --release and the features; binary sha recorded",
              any(argv[:2] == ["cargo", "build"] and cwd == os.path.join(stamp_dir, "isolate")
                  and "--release" in argv and "rust_tools/serve" in argv for argv, cwd in fake.calls)
              and line.get("candidate_binary_sha256") == hashlib.sha256(b"candidate-binary").hexdigest())
        check("isolate: removed at the end of the iteration", not os.path.exists(os.path.join(stamp_dir, "isolate")))
        check("candidate.diff: saved under the stamp dir with its sha in the ledger",
              os.path.isfile(os.path.join(stamp_dir, "candidate.diff")) and line.get("candidate_diff_sha256"))

        # ---- Other verdicts ------------------------------------------------
        for ab_code, name, exit_code in ((1, "REJECT", 1), (2, "INVALID", 2), (3, "INCONCLUSIVE", 3)):
            fake = FakeRun(ab_codes=[ab_code])
            code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, name.lower())
            check(f"iteration: --ab exit {ab_code} is {name}, driver exit {exit_code}, never KEEP",
                  code == exit_code and ledger[-1]["decision"] == name and ledger[-1]["applied"] is False)

        # ---- Apply gate ----------------------------------------------------
        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--apply-on-keep"], fake, "apply")
        applies = main_applies(fake)
        check("apply: --apply-on-keep on KEEP applies candidate.diff to the main tree, --check first",
              code == 0 and ledger[-1]["applied"] is True and len(applies) == 2 and "--check" in applies[0]
              and applies[1] == ["git", "apply", os.path.join(scratch, "apply", "candidate.diff")])
        fake = FakeRun(ab_codes=[3])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--apply-on-keep"], fake, "apply3")
        check("apply: nothing is applied on INCONCLUSIVE even with the flag",
              code == 3 and ledger[-1]["applied"] is False and not main_applies(fake))
        fake = FakeRun(ab_codes=[0], status=[" M docs/x.md"])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--apply-on-keep"], fake, "applydirty")
        check("apply: refused at preflight when the main tree is dirty outside measurement/loop/",
              code == 2 and ledger[-1]["decision"] == "ABORT" and ledger[-1]["aborted_in"] == "preflight"
              and "dirty" in ledger[-1]["reasons"][0] and not main_applies(fake))
        fake = FakeRun(ab_codes=[0], status=[" M docs/x.md"])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "dirtyok")
        check("preflight: dirt outside the build inputs is recorded, not refused",
              code == 0 and ledger[-1]["decision"] == "KEEP")

        # ---- Preflight failures --------------------------------------------
        missing = os.path.join(scratch, "missing-floor")
        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--noise-report", missing], fake, "nofloor")
        check("preflight: a missing noise floor aborts and prints the exact command to create it",
              code == 2 and ledger[-1]["aborted_in"] == "preflight" and f"--out {missing}" in ledger[-1]["reasons"][0]
              and "--noise" in ledger[-1]["reasons"][0] and not calls_with(fake, "--run"))
        fake = FakeRun(status=["M  src/bin/ai/mod.rs"])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "dirty")
        check("preflight: a tracked change under src/ aborts (baseline not attributable) before any build",
              code == 2 and "build inputs" in ledger[-1]["reasons"][0] and not [a for a, _ in fake.calls if a[0] == "cargo"])
        fake = FakeRun(status=["M  src/bin/ai/mod.rs", " M crates/x/src/lib.rs"])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "dirty2")
        check("preflight: with neither --candidate-commit nor --propose the build-input guard still refuses, lists "
              "every offending path and records nothing as ignored",
              code == 2 and ledger[-1]["aborted_in"] == "preflight"
              and ledger[-1]["reasons"][0].startswith("main tree has tracked changes under the build inputs")
              and "M  src/bin/ai/mod.rs" in ledger[-1]["reasons"][0]
              and " M crates/x/src/lib.rs" in ledger[-1]["reasons"][0]
              and ledger[-1]["dirty_build_inputs_ignored"] is False and no_clone(fake))
        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--corpus", os.path.join(scratch, "nocorpus")], fake, "nocorpus")
        check("preflight: a missing corpus aborts", code == 2 and "corpus missing" in ledger[-1]["reasons"][0])
        fake = FakeRun()
        code, fake, ledger, _, _ = iterate([], fake, "nocand")
        check("preflight: no candidate aborts", code == 2 and "no candidate" in ledger[-1]["reasons"][0])
        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--candidate-patch", os.path.join(scratch, "nope.patch")], fake, "nopatch")
        check("preflight: a missing patch aborts", code == 2 and "not found" in ledger[-1]["reasons"][0])

        # ---- Floor coverage: the floor must have a row for a replayed task --
        # --ab judges every task against the floor's overall spread, so a floor
        # that never saw the selected tasks cannot back a verdict. The pair
        # corpus replays two tasks while `floor` has a row for the first only.
        pair_corpus = os.path.join(scratch, "corpus-pair")
        os.makedirs(pair_corpus)
        pair_bytes = "".join(json.dumps(task) + "\n" for task in (
            {"task_id": "rsi-day-aaaa1111"}, {"task_id": "rsi-day-ffff6666"})).encode("utf-8")
        with open(os.path.join(pair_corpus, "tasks.jsonl"), "wb") as handle:
            handle.write(pair_bytes)
        with open(os.path.join(pair_corpus, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"tasks_sha256": hashlib.sha256(pair_bytes).hexdigest()}, handle)

        def flag_values(argv, flag):
            return [argv[index + 1] for index, token in enumerate(argv) if token == flag]

        def read_json(path):
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)

        bare_floor = write_floor(os.path.join(scratch, "floor-bare", "rsi_noise.json"), [])
        check("floor coverage: the task ids the floor has per-task rows for; a floor without rows covers nothing",
              floor_task_ids(rich_floor) == ["rsi-day-aaaa1111"] and floor_task_ids(floor) == ["rsi-day-aaaa1111"]
              and floor_task_ids(bare_floor) == [])

        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch], fake, "floor-full")
        check("floor coverage: a floor with a row for every selected task records an empty floor_uncovered and warns nobody",
              code == 0 and ledger[-1]["decision"] == "KEEP" and ledger[-1]["floor_uncovered"] == []
              and ledger[-1]["floor_gap_allowed"] is False and "warning: noise floor" not in err
              and read_json(os.path.join(scratch, "floor-full", "plan.json"))["floor_uncovered"] == [])

        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--task", "rsi-day-ffff6666"], fake,
                                             "floor-partial", corpus_path=pair_corpus)
        line = ledger[-1] if ledger else {}
        plan_document = read_json(os.path.join(scratch, "floor-partial", "plan.json")) if code == 0 else {}
        runs = calls_with(fake, "--run")
        check("floor coverage: a partial floor does not abort; plan.json and the record name the uncovered task, "
              "every selected task is replayed, and the gap is said aloud",
              code == 0 and line.get("decision") == "KEEP" and line.get("aborted_in") is None
              and line.get("floor_uncovered") == ["rsi-day-ffff6666"] and line.get("floor_gap_allowed") is False
              and plan_document.get("floor_uncovered") == ["rsi-day-ffff6666"]
              and plan_document.get("floor_gap_allowed") is False and plan_document.get("steps")
              and len(runs) == 2
              and all(flag_values(run, "--task") == ["rsi-day-aaaa1111", "rsi-day-ffff6666"] for run in runs)
              and len(calls_with(fake, "--ab")) == 1
              and "warning: noise floor" in err and "no row for 1 of the 2 selected task(s): rsi-day-ffff6666" in err)

        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch], fake, "floor-empty",
                                             corpus_path=pair_corpus, task="rsi-day-ffff6666")
        line = ledger[-1] if ledger else {}
        reason = (line.get("reasons") or [""])[0]
        check("floor coverage: a floor with no row for any selected task aborts at preflight (exit 2) before any "
              "clone, build, replay or --ab; the stamp dir holds only the record",
              code == 2 and line.get("decision") == "ABORT" and line.get("aborted_in") == "preflight"
              and line.get("floor_uncovered") == ["rsi-day-ffff6666"] and line.get("floor_gap_allowed") is False
              and no_clone(fake) and not [a for a, _ in fake.calls if a[0] == "cargo"]
              and not calls_with(fake, "--run") and not calls_with(fake, "--ab")
              and os.path.isfile(os.path.join(scratch, "floor-empty", "decision.json"))
              and not os.path.exists(os.path.join(scratch, "floor-empty", "plan.json"))
              and "decision: ABORT (exit 2)" in err)
        check("floor coverage: the reason names both counts, the exact commands to widen the floor, the narrow "
              "alternative and the opt-out",
              "covers none of the 1 task(s) selected" in reason
              and "rows for 1 other task(s): rsi-day-aaaa1111" in reason
              and "--run --task rsi-day-ffff6666 --task rsi-day-aaaa1111 --out measurement/replay/noise-1" in reason
              and f"--noise measurement/replay/noise-1 measurement/replay/noise-2 measurement/replay/noise-3 --out {floor}" in reason
              and "or narrow the run to a task the floor covers: --task rsi-day-aaaa1111" in reason
              and "--allow-floor-gap" in reason)

        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--allow-floor-gap"], fake, "floor-allowed",
                                             corpus_path=pair_corpus, task="rsi-day-ffff6666")
        line = ledger[-1] if ledger else {}
        plan_document = read_json(os.path.join(scratch, "floor-allowed", "plan.json")) if code == 0 else {}
        check("--allow-floor-gap: the empty intersection proceeds through the clone, the build, both replays and --ab; "
              "the record and plan.json say the gap was allowed",
              code == 0 and line.get("decision") == "KEEP" and line.get("aborted_in") is None
              and line.get("floor_gap_allowed") is True and line.get("floor_uncovered") == ["rsi-day-ffff6666"]
              and plan_document.get("floor_gap_allowed") is True
              and plan_document.get("floor_uncovered") == ["rsi-day-ffff6666"]
              and [a for a, _ in fake.calls if a[:2] == ["git", "clone"]]
              and len(calls_with(fake, "--run")) == 2 and len(calls_with(fake, "--ab")) == 1
              and "warning: noise floor" in err and "covers none of the 1 selected task(s)" in err
              and "--allow-floor-gap" in err)

        fake = FakeRun()
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--dry-run"], fake, "floor-dry",
                                             corpus_path=pair_corpus, task="rsi-day-ffff6666")
        check("dry-run: the empty intersection exits 2 with the reason and still writes nothing",
              code == 2 and not os.path.exists(os.path.join(scratch, "floor-dry")) and not ledger
              and "preflight: the iteration would abort here" in err
              and "covers none of the 1 task(s) selected" in err and no_clone(fake) and not calls_with(fake, "--run"))
        fake = FakeRun()
        code, fake, ledger, out, err = iterate(["--candidate-patch", patch, "--dry-run", "--json", "--allow-floor-gap"],
                                               fake, "floor-dry2", corpus_path=pair_corpus, task="rsi-day-ffff6666")
        document = json.loads(out)
        check("dry-run: --allow-floor-gap passes (exit 0) and the document records the allowed gap; nothing runs or "
              "is written",
              code == 0 and document["decision"] == "DRY-RUN" and document["preflight_problems"] == []
              and document["floor_gap_allowed"] is True and document["floor_uncovered"] == ["rsi-day-ffff6666"]
              and not os.path.exists(os.path.join(scratch, "floor-dry2")) and no_clone(fake) and not calls_with(fake, "--run"))

        # The stamps differ from the floor directories above: a stamp dir that
        # already exists is refused before anything is recorded.
        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "barefloor", floor_path=bare_floor)
        check("floor coverage: a floor without per-task rows covers nothing and aborts (fail closed), with no task "
              "to narrow the run to",
              code == 2 and ledger[-1]["aborted_in"] == "preflight"
              and "covers none of the 1 task(s) selected" in ledger[-1]["reasons"][0]
              and "rows for 0 other task(s): none" in ledger[-1]["reasons"][0]
              and "narrow the run" not in ledger[-1]["reasons"][0] and no_clone(fake))
        bad_floor = os.path.join(scratch, "floor-bad", "rsi_noise.json")
        os.makedirs(os.path.dirname(bad_floor))
        with open(bad_floor, "w", encoding="utf-8") as handle:
            handle.write("not json\n")
        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "badfloor", floor_path=bad_floor)
        check("floor coverage: a floor that cannot be read aborts at preflight as a recorded problem, not a crashed driver",
              code == 2 and ledger[-1]["decision"] == "ABORT" and ledger[-1]["aborted_in"] == "preflight"
              and "noise floor cannot be read" in ledger[-1]["reasons"][0]
              and ledger[-1].get("floor_uncovered") is None and no_clone(fake))

        # ---- Self-referential corpus tasks -----------------------------------
        # The loop cannot know its own session id: a plain UUID task is
        # refused only when --exclude-self names it, a proposer-prefixed one
        # always (the prefix is the corpus builder's own constant).
        sid_live = "99999999-1111-4111-8111-111111111111"
        sid_proposer = proposer_session_id("20261203-125503")
        self_corpus = os.path.join(scratch, "corpus-self")
        os.makedirs(self_corpus)
        self_tasks_bytes = "".join(json.dumps(task) + "\n" for task in (
            {"task_id": "rsi-day-cccc3333", "source_session": sid_proposer},
            {"task_id": "rsi-day-dddd4444", "source_session": sid_live},
            {"task_id": "rsi-day-eeee5555", "source_session": "aaaaaaaa-0000-4000-8000-000000000000"})).encode("utf-8")
        with open(os.path.join(self_corpus, "tasks.jsonl"), "wb") as handle:
            handle.write(self_tasks_bytes)
        with open(os.path.join(self_corpus, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"tasks_sha256": hashlib.sha256(self_tasks_bytes).hexdigest()}, handle)
        # These cases replay other tasks, so their floor covers those.
        self_floor = write_floor(os.path.join(scratch, "floor-self", "rsi_noise.json"),
                                 ["rsi-day-cccc3333", "rsi-day-dddd4444", "rsi-day-eeee5555"])

        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "self-propose",
                                           corpus_path=self_corpus, task="rsi-day-cccc3333", floor_path=self_floor)
        check("preflight: a replayed task from a proposer session aborts before any clone, with no flag",
              code == 2 and ledger[-1]["decision"] == "ABORT" and ledger[-1]["aborted_in"] == "preflight"
              and "self-referential task: rsi-day-cccc3333" in ledger[-1]["reasons"][0]
              and sid_proposer in ledger[-1]["reasons"][0]
              and rsi_corpus.PROPOSER_SESSION_PREFIX in ledger[-1]["reasons"][0]
              and "--exclude-self" in ledger[-1]["reasons"][0]
              and no_clone(fake) and not calls_with(fake, "--run"))
        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "self-unnamed",
                                           corpus_path=self_corpus, task="rsi-day-dddd4444", floor_path=self_floor)
        check("preflight: a plain UUID task is not refused when the loop was not told it is its own session",
              code == 0 and ledger[-1]["decision"] == "KEEP" and ledger[-1].get("aborted_in") is None)
        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--exclude-self", sid_live], fake, "self-named",
                                           corpus_path=self_corpus, task="rsi-day-dddd4444", floor_path=self_floor)
        check("preflight: --exclude-self makes the loop refuse the task that comes from that session",
              code == 2 and ledger[-1]["aborted_in"] == "preflight"
              and "self-referential task: rsi-day-dddd4444" in ledger[-1]["reasons"][0]
              and f"source session {sid_live}" in ledger[-1]["reasons"][0]
              and "named by --exclude-self" in ledger[-1]["reasons"][0]
              and no_clone(fake) and not calls_with(fake, "--run"))
        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--exclude-self", sid_live], fake, "self-other",
                                           corpus_path=self_corpus, task="rsi-day-eeee5555", floor_path=self_floor)
        preflight = {}
        preflight_path = os.path.join(scratch, "self-other", "preflight.json")
        if os.path.isfile(preflight_path):
            with open(preflight_path, encoding="utf-8") as handle:
                preflight = json.load(handle)
        check("preflight: --exclude-self alone blocks nothing; only replayed tasks are checked, and the id is recorded",
              code == 0 and ledger[-1]["decision"] == "KEEP" and preflight.get("self_sessions") == [sid_live]
              and len(calls_with(fake, "--run")) == 2)

        # ---- Stale baseline: INVALID unless rebuilt or explicitly accepted --
        real_binary = os.path.join(REPO_ROOT, BASELINE_BINARY)
        globals()["run"] = fake = FakeRunStale()
        provenance = baseline_provenance(real_binary, fake.head)
        check("stale baseline: a binary older than HEAD's commit time is stale and attributed to no commit",
              provenance["stale"] is True and provenance["built_from"] == "unknown"
              and provenance["built_from_basis"] == "mtime_predates_head"
              and provenance["sha256"] == sha256_file(real_binary) and provenance["head_committed"])
        globals()["run"] = fake = FakeRun()
        provenance = baseline_provenance(real_binary, fake.head)
        check("stale baseline: a binary written at or after HEAD's commit time is attributed to HEAD on mtime evidence alone",
              provenance["stale"] is False and provenance["built_from"] == fake.head
              and provenance["built_from_basis"] == "mtime_at_or_after_head")

        fake = FakeRunStale()
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch], fake, "stale")
        line = ledger[-1] if ledger else {}
        stamp_dir = os.path.join(scratch, "stale")
        check("stale baseline: INVALID (exit 2) at the baseline stage with no clone, build, replay or --ab, nothing applied",
              code == 2 and line.get("decision") == "INVALID" and line.get("exit_code") == 2
              and line.get("aborted_in") == "baseline" and line.get("applied") is False
              and not [a for a, _ in fake.calls if a[0] == "cargo"]
              and not [a for a, _ in fake.calls if a[:2] == ["git", "clone"]]
              and not calls_with(fake, "--run") and not calls_with(fake, "--ab") and not main_applies(fake))
        check("stale baseline: the stamp dir holds only the record, no build.log / baseline / candidate / ab / isolate",
              os.path.isfile(os.path.join(stamp_dir, "decision.json"))
              and not any(os.path.exists(os.path.join(stamp_dir, name))
                          for name in ("build.log", "baseline-build.log", "baseline", "candidate", "ab", "isolate")))
        check("stale baseline: the reason names both remedies and the opt-out",
              line.get("reasons") and all(word in line["reasons"][0] for word in
                                          ("predates HEAD", fake.head[:12], "make install-all", "--rebuild-baseline",
                                           "--allow-stale-baseline"))
              and "decision: INVALID (exit 2)" in err)
        check("stale baseline: the record carries stale_baseline and both identities, never a lone boolean",
              line.get("stale_baseline") is True and line.get("baseline_rebuild") is None
              and line["baseline_binary"]["path"] == BASELINE_BINARY
              and line["baseline_binary"]["sha256"] == sha256_file(real_binary)
              and line["baseline_binary"]["built_from"] == "unknown"
              and line["baseline_binary"]["built_from_basis"] == "mtime_predates_head"
              and line["candidate_binary"]["sha256"] is None
              and line["candidate_binary"]["built_from"] == fake.head
              and line["candidate_binary"]["built_from_basis"] == "not_built"
              and line["baseline_run_dirs"] == [] and line["candidate_run_dirs"] == [] and line["ab_report_paths"] == [])

        fake = FakeRunStale(ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--allow-stale-baseline"], fake, "staleok")
        line = ledger[-1] if ledger else {}
        check("--allow-stale-baseline: the warning is kept, the iteration proceeds and the record says stale_baseline: true",
              code == 0 and line.get("decision") == "KEEP" and line.get("stale_baseline") is True
              and "warning: baseline binary predates HEAD" in err
              and len(calls_with(fake, "--run")) == 2 and len(calls_with(fake, "--ab")) == 1
              and line["baseline_binary"]["built_from"] == "unknown"
              and line["candidate_binary"]["sha256"] == hashlib.sha256(b"candidate-binary").hexdigest()
              and line["candidate_binary"]["built_from"] == fake.head
              and line["candidate_binary"]["candidate_diff_sha256"] == hashlib.sha256(FAKE_DIFF.encode()).hexdigest()
              and line["baseline_rebuild"] is None)

        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch], fake, "fresh")
        line = ledger[-1] if ledger else {}
        check("fresh baseline: unchanged behaviour, stale_baseline false, the binary attributed to HEAD on mtime evidence",
              code == 0 and line.get("decision") == "KEEP" and line.get("stale_baseline") is False
              and "predates HEAD" not in err and line.get("baseline_rebuild") is None
              and line["baseline_binary"]["built_from"] == fake.head
              and line["baseline_binary"]["built_from_basis"] == "mtime_at_or_after_head"
              and line["baseline_binary"]["sha256"] == line["baseline_binary_sha256"] == sha256_file(real_binary)
              and line["candidate_binary"]["built_from_basis"] == "built"
              and len(calls_with(fake, "--run")) == 2)

        fake = FakeRunStale(ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--rebuild-baseline"], fake, "stalebuild")
        line = ledger[-1] if ledger else {}
        order = [argv[1] if argv[0] == "git" else argv[0] for argv, _ in fake.calls]
        cargo_calls = [(argv, cwd) for argv, cwd in fake.calls if argv[0] == "cargo"]
        check("--rebuild-baseline: the stale binary is rebuilt in the main tree with the candidate's own cargo argv, first, then the iteration proceeds",
              code == 0 and line.get("decision") == "KEEP" and line.get("stale_baseline") is False
              and [cwd for _, cwd in cargo_calls] == [REPO_ROOT, os.path.join(scratch, "stalebuild", "isolate")]
              and cargo_calls[0][0] == cargo_calls[1][0] and order.index("cargo") < order.index("clone")
              and line["baseline_binary"]["built_from"] == fake.head
              and line["baseline_binary"]["built_from_basis"] == "rebuilt"
              and line["baseline_rebuild"] == {"exit_code": 0, "sha256_before": sha256_file(real_binary),
                                               "sha256_after": sha256_file(real_binary), "relinked": False}
              and fake.rebuild_log == os.path.join(scratch, "stalebuild", "baseline-build.log")
              and len(calls_with(fake, "--run")) == 2)
        fake = FakeRunStale(build_code=101)
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--rebuild-baseline"], fake, "stalebuildfail")
        check("--rebuild-baseline: a failed rebuild is INVALID at the baseline stage and never reaches the candidate",
              code == 2 and ledger[-1]["decision"] == "INVALID" and ledger[-1]["aborted_in"] == "baseline"
              and ledger[-1]["stale_baseline"] is True and "baseline-build.log" in ledger[-1]["reasons"][0]
              and not [a for a, _ in fake.calls if a[:2] == ["git", "clone"]] and not calls_with(fake, "--run"))

        fake = FakeRunStale()
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--dry-run"], fake, "staledry")
        check("dry-run: a stale baseline would abort at the baseline stage (exit 2) and still writes nothing",
              code == 2 and not os.path.exists(os.path.join(scratch, "staledry")) and not ledger
              and "baseline: the iteration would abort here" in err and "--rebuild-baseline" in err
              and not [a for a, _ in fake.calls if a[0] in ("cargo", "cp")])
        fake = FakeRunStale()
        code, fake, ledger, out, _ = iterate(["--candidate-patch", patch, "--dry-run", "--json", "--rebuild-baseline"], fake,
                                             "staledry2")
        document = json.loads(out)
        check("dry-run: --rebuild-baseline plans the rebuild first and passes",
              code == 0 and document["decision"] == "DRY-RUN" and document["stale_baseline"] is False
              and document["plan"][0].startswith("[baseline] cargo build --release")
              and not os.path.exists(os.path.join(scratch, "staledry2")))
        fake = FakeRunStale()
        code, fake, ledger, out, err = iterate(["--candidate-patch", patch, "--dry-run", "--json", "--allow-stale-baseline"],
                                               fake, "staledry3")
        document = json.loads(out)
        check("dry-run: --allow-stale-baseline keeps the warning and reports stale_baseline: true",
              code == 0 and document["decision"] == "DRY-RUN" and document["stale_baseline"] is True
              and "warning: baseline binary predates HEAD" in err
              and not any(step.startswith("[baseline]") for step in document["plan"])
              and not os.path.exists(os.path.join(scratch, "staledry3")))

        # ---- Dry run -------------------------------------------------------
        fake = FakeRun()
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--dry-run"], fake, "dry")
        check("dry-run: exit 0 on a passing preflight, prints the plan, runs nothing, writes nothing",
              code == 0 and "planned commands:" in err and "[decide]" in err and EXPECT_DIFF in err
              and not os.path.exists(os.path.join(scratch, "dry")) and not calls_with(fake, "--run")
              and not [a for a, _ in fake.calls if a[0] == "cargo"] and not ledger)
        fake = FakeRun()
        code, fake, ledger, out, _ = iterate(["--candidate-patch", patch, "--dry-run", "--json"], fake, "dry2")
        document = json.loads(out)
        check("dry-run --json: the plan and the preflight result are in the document",
              code == 0 and document["mode"] == "dry-run" and any("[decide]" in step for step in document["plan"])
              and document["preflight_problems"] == [])
        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--dry-run", "--noise-report", missing], fake, "dry3")
        check("dry-run: exit 2 when preflight fails, still writes nothing",
              code == 2 and not os.path.exists(os.path.join(scratch, "dry3")) and not ledger)
        fake = FakeRun()
        code, fake, ledger, _, err = iterate(["--candidate-patch", patch, "--dry-run", "--raise-power", "--apply-on-keep"], fake, "dryfull")
        check("dry-run: the plan shows the raise and apply steps",
              code == 0 and "[raise]" in err and "[apply]" in err and err.count("[measure]") == 2 and "noise-raised" in err)
        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "deftask", with_task=False)
        check("tasks: without --task the set is what rsi_replay.py classifies `replay` (--list --jsonl)",
              code == 0 and all(run[run.index("--task") + 1] == "rsi-day-aaaa1111" for run in calls_with(fake, "--run")))

        # ---- Build / measure failures --------------------------------------
        fake = FakeRun(build_code=101)
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "buildfail")
        check("build: a failed cargo build aborts with the log path and never reaches --run",
              code == 2 and ledger[-1]["decision"] == "ABORT" and ledger[-1]["aborted_in"] == "build"
              and "build.log" in ledger[-1]["reasons"][0] and not calls_with(fake, "--run"))
        fake = FakeRun(run_codes={"candidate": 1})
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "runfail")
        check("measure: a replay that exits non-zero is INVALID before --ab is consulted",
              code == 2 and ledger[-1]["decision"] == "INVALID" and ledger[-1]["aborted_in"] == "measure"
              and not calls_with(fake, "--ab"))

        # ---- Guardrail during the run --------------------------------------
        fake = FakeRun(statuses=[[], [" M src/other.rs"]])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "drift")
        check("guardrail: a change outside measurement/loop/ during the iteration aborts",
              code == 2 and ledger[-1]["decision"] == "ABORT" and "changed outside measurement/loop/" in ledger[-1]["reasons"][0]
              and not calls_with(fake, "--run"))
        fake = FakeRun(statuses=[[], []], ab_codes=[0])
        fake.head = "h" * 40
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "headsame")
        check("guardrail: an unchanged tree and HEAD let the iteration finish", code == 0 and ledger[-1]["decision"] == "KEEP")

        # ---- Raise power ---------------------------------------------------
        fake = FakeRun(ab_codes=[3, 0, 0, 0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--raise-power", "--max-rounds", "3"], fake, "raise")
        noises = calls_with(fake, "--noise")
        stamp_dir = os.path.join(scratch, "raise")
        check("raise: INCONCLUSIVE reruns each side to --max-rounds, floor from the baseline dirs only, re-decides per round",
              code == 0 and ledger[-1]["decision"] == "KEEP" and len(calls_with(fake, "--run")) == 6 and len(noises) == 1
              and noises[0][noises[0].index("--noise") + 1:noises[0].index("--out")]
              == [os.path.join(stamp_dir, "baseline"), os.path.join(stamp_dir, "baseline-r2"), os.path.join(stamp_dir, "baseline-r3")]
              and noises[0][noises[0].index("--out") + 1] == os.path.join(stamp_dir, "noise-raised")
              and ledger[-1]["ab_report_paths"] == [os.path.join(stamp_dir, name, "rsi_ab.json") for name in ("ab", "ab-r2", "ab-r3")]
              and len(calls_with(fake, "--ab")) == 4
              and all(ab[ab.index("--noise-report") + 1] == os.path.join(stamp_dir, "noise-raised")
                      for ab in calls_with(fake, "--ab")[1:]))
        fake = FakeRun(ab_codes=[3, 0, 3, 0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--raise-power"], fake, "raise2")
        check("raise: a mix of PASS and INCONCLUSIVE stays INCONCLUSIVE (exit 3)",
              code == 3 and ledger[-1]["decision"] == "INCONCLUSIVE")
        fake = FakeRun(ab_codes=[3, 0, 1, 0])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--raise-power"], fake, "raise3")
        check("raise: any REJECT round is REJECT", code == 1 and ledger[-1]["decision"] == "REJECT")
        fake = FakeRun(ab_codes=[3, 0, 0, 2])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--raise-power"], fake, "raise4")
        check("raise: any INVALID round is INVALID, never KEEP", code == 2 and ledger[-1]["decision"] == "INVALID")
        fake = FakeRun(ab_codes=[3])
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch], fake, "incon")
        check("without --raise-power an INCONCLUSIVE round 1 is recorded honestly (exit 3, two replays only)",
              code == 3 and len(calls_with(fake, "--run")) == 2 and not calls_with(fake, "--noise"))

        # ---- Candidate commit ----------------------------------------------
        fake = FakeRun(ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-commit", "HEAD~1"], fake, "commit")
        checkouts = [(argv, cwd) for argv, cwd in fake.calls if argv[:2] == ["git", "checkout"]]
        check("candidate: --candidate-commit is resolved, recorded, and checked out detached in the isolate",
              code == 0 and ledger[-1]["candidate_commit"] == "c" * 40 and len(checkouts) == 1
              and "--detach" in checkouts[0][0] and checkouts[0][0][-1] == "c" * 40
              and checkouts[0][1] == os.path.join(scratch, "commit", "isolate"))
        # The isolate is a git clone checked out at the commit, so tracked
        # build-input edits in the main tree cannot enter the candidate: with
        # --candidate-commit the guard steps aside and the record says so.
        fake = FakeRun(status=["M  src/bin/ai/mod.rs", " M crates/x/src/lib.rs"], ab_codes=[0])
        code, fake, ledger, _, err = iterate(["--candidate-commit", "HEAD~1"], fake, "dirtycommit")
        check("preflight: with --candidate-commit a tracked change under the build inputs does not abort: the "
              "iteration runs, the ledger says the edits were ignored and names the commit, and a warning says so",
              code == 0 and ledger[-1]["decision"] == "KEEP" and ledger[-1]["candidate_commit"] == "c" * 40
              and ledger[-1]["dirty_build_inputs_ignored"] is True
              and "warning: main tree has 2 tracked change(s) under the build inputs" in err
              and "--candidate-commit HEAD~1" in err
              and read_json(os.path.join(scratch, "dirtycommit", "preflight.json"))["dirty_build_inputs"]
              == ["M  src/bin/ai/mod.rs", " M crates/x/src/lib.rs"]
              and len(calls_with(fake, "--run")) == 2)
        fake = FakeRun(status=["M  src/bin/ai/mod.rs"], ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-commit", "HEAD~1", "--rebuild-baseline"], fake,
                                           "dirtyrebuildfresh")
        check("preflight: --candidate-commit with --rebuild-baseline on a fresh binary is not refused (nothing "
              "is rebuilt, so the edits cannot reach the baseline)",
              code == 0 and ledger[-1]["decision"] == "KEEP" and ledger[-1]["dirty_build_inputs_ignored"] is True
              and [cwd for a, cwd in fake.calls if a[0] == "cargo"]
              == [os.path.join(scratch, "dirtyrebuildfresh", "isolate")])
        fake = FakeRunStale(status=["M  src/bin/ai/mod.rs"], ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-commit", "HEAD~1", "--rebuild-baseline"], fake,
                                           "dirtyrebuild")
        check("preflight: --candidate-commit with --rebuild-baseline on a stale binary still refuses (the rebuild "
              "would compile the edits into the baseline), before any cargo",
              code == 2 and ledger[-1]["aborted_in"] == "preflight"
              and ledger[-1]["reasons"][0].startswith("--rebuild-baseline refused")
              and "M  src/bin/ai/mod.rs" in ledger[-1]["reasons"][0]
              and ledger[-1]["dirty_build_inputs_ignored"] is False
              and not [a for a, _ in fake.calls if a[0] == "cargo"] and no_clone(fake))

        # ---- Empty candidate diff: no source delta to attribute -----------
        fake = FakeRun(diff_text="", ab_codes=[1])
        code, fake, ledger, _, err = iterate(["--candidate-commit", "HEAD"], fake, "emptydiff")
        line = ledger[-1]
        check("empty diff: an empty candidate.diff is INCONCLUSIVE (exit 3) with no build, replay or --ab, nothing applied",
              code == 3 and line["decision"] == "INCONCLUSIVE" and line["exit_code"] == 3
              and line["aborted_in"] == "candidate" and line["applied"] is False
              and line["candidate_diff_sha256"] == EMPTY_SHA256
              and not [a for a, _ in fake.calls if a[0] == "cargo"]
              and not calls_with(fake, "--run") and not calls_with(fake, "--ab") and not main_applies(fake))
        check("empty diff: the record still carries the floor, the binary shas and the run lists as before",
              line["noise_report_path"] == floor and line["noise_report_sha256"] == sha256_file(floor)
              and line["baseline_binary_sha256"] == sha256_file(os.path.join(REPO_ROOT, BASELINE_BINARY))
              and line["candidate_binary_sha256"] is None and line["baseline_run_dirs"] == []
              and line["candidate_run_dirs"] == [] and line["ab_report_paths"] == []
              and line["candidate_commit"] == "c" * 40 and line["head"] == fake.head
              and os.path.isfile(os.path.join(scratch, "emptydiff", "candidate.diff"))
              and os.path.getsize(os.path.join(scratch, "emptydiff", "candidate.diff")) == 0)
        check("empty diff: the reason says the diff is empty, both sides are the same source and any delta is noise",
              line["reasons"] == [empty_diff_reason(EMPTY_SHA256, fake.head)]
              and "candidate.diff is empty" in line["reasons"][0] and "same source" in line["reasons"][0]
              and "noise" in line["reasons"][0] and "decision: INCONCLUSIVE (exit 3)" in err)
        check("empty diff: source identity is recorded from the delta, the harness and the corpus, never binary bytes",
              line.get("source_identity") == {"head": fake.head, "candidate_diff_sha256": EMPTY_SHA256,
                                              "rsi_replay_sha256": sha256_file(REPLAY),
                                              "corpus_tasks_sha256": sha256_file(os.path.join(corpus, "tasks.jsonl")),
                                              "same_source": True})
        fake = FakeRun(diff_text="", ab_codes=[0])
        code, fake, ledger, _, _ = iterate(["--candidate-commit", "HEAD", "--apply-on-keep", "--raise-power"], fake,
                                           "emptyfull")
        check("empty diff: --apply-on-keep and --raise-power change nothing (still exit 3, no replay, no apply)",
              code == 3 and ledger[-1]["decision"] == "INCONCLUSIVE" and ledger[-1]["applied"] is False
              and not calls_with(fake, "--run") and not calls_with(fake, "--ab") and not main_applies(fake))
        fake = FakeRun(ab_codes=[1])
        code, fake, ledger, _, _ = iterate(["--candidate-commit", "HEAD"], fake, "nonempty")
        check("empty diff: a non-empty candidate.diff still reaches --ab and its verdict is honoured",
              code == 1 and ledger[-1]["decision"] == "REJECT" and ledger[-1]["aborted_in"] is None
              and ledger[-1].get("source_identity", {}).get("same_source") is False
              and len(calls_with(fake, "--run")) == 2 and len(calls_with(fake, "--ab")) == 1)

        # ---- Propose: the agent writes the candidate ------------------------
        # The proposer is a real script run for real inside the isolate; git,
        # cargo and rsi_replay.py stay canned.
        real_calls = []

        def recording_run(argv, cwd=None, env=None, log_path=None, timeout=None):
            real_calls.append((list(argv), cwd, dict(env or {}), log_path, timeout))
            return real_run(argv, cwd=cwd, env=env, log_path=log_path, timeout=timeout)

        def proposer_calls(fake):
            return [(argv, cwd) for argv, cwd in fake.calls if os.path.dirname(argv[0]) == proposers]

        def no_spend(fake):
            # Nothing that costs a build or a model turn.
            return (not [a for a, _ in fake.calls if a[0] == "cargo"]
                    and not calls_with(fake, "--run") and not calls_with(fake, "--ab"))

        # A first attempt sees an empty ledger, so the prompt's attempt section
        # is the fixed "none yet" line and the expected render below needs no
        # per-case history.
        ledger_file = os.path.join(LOOP_DIR, "ledger.jsonl")
        if os.path.isfile(ledger_file):
            os.remove(ledger_file)
        fake = FakeRun(ab_codes=[0], real=recording_run, real_programs=(writer,))
        code, fake, ledger, _, err = iterate(["--propose", "--proposer-cmd", writer, "--model", "m1", "--agent", "a1"],
                                             fake, "propose", floor_path=rich_floor)
        line = ledger[-1] if ledger else {}
        stamp_dir = os.path.join(scratch, "propose")
        isolate = os.path.join(stamp_dir, "isolate")
        runs = proposer_calls(fake)
        order = [argv[0] if argv[0] != "git" else "git " + argv[1] for argv, _ in fake.calls]
        expected_prompt, _ = render_proposer_prompt(read_text(PROPOSER_PROMPT), fake.head, PROPOSE_TIMEOUT,
                                                    [{"task_id": "rsi-day-aaaa1111"}], METRIC_CLASSES,
                                                    floor_rows(rich_floor))
        check("propose: the proposer runs once inside the isolate with --session, --model, --agent and the rendered "
              "prompt, after the clone and before the delta is captured; then the existing pipeline judges it",
              code == 0 and line.get("decision") == "KEEP" and len(runs) == 1
              and runs[0][0] == [writer, "--session", "rsi-propose-propose", "--model", "m1", "--agent", "a1",
                                 expected_prompt]
              and runs[0][1] == isolate
              and order.index("git clone") < order.index(writer) < order.index("git add") < order.index("git diff")
              < order.index("cargo")
              and len(calls_with(fake, "--run")) == 2 and len(calls_with(fake, "--ab")) == 1)
        check("propose: the proposer's cwd, log, timeout and CARGO_TARGET_DIR are the isolate's",
              len(real_calls) == 1 and real_calls[0][1] == isolate
              and real_calls[0][2] == {"CARGO_TARGET_DIR": os.path.join(isolate, "target")}
              and real_calls[0][3] == os.path.join(stamp_dir, "proposer.log") and real_calls[0][4] == PROPOSE_TIMEOUT
              and "proposer: wrote PROPOSED.md" in read_text(os.path.join(stamp_dir, "proposer.log")))
        proposal = line.get("proposal") or {}
        check("propose: the ledger carries the proposal's provenance: producer, budget, session, the model and agent "
              "it ran with (the replay's, when no --propose-model / --propose-agent is given), prompt, attempts, "
              "outcome and the patch it produced",
              {key: proposal.get(key) for key in proposal if key != "wall_seconds"} == {
                  "cmd": writer, "path": writer, "timeout": PROPOSE_TIMEOUT, "session_id": "rsi-propose-propose",
                  "model": "m1", "agent": "a1",
                  "prompt": expected_prompt,
                  "prompt_sha256": hashlib.sha256(expected_prompt.encode("utf-8")).hexdigest(),
                  "prompt_chars": len(expected_prompt), "template": "scripts/rsi_proposer_prompt.md",
                  "template_sha256": sha256_file(PROPOSER_PROMPT),
                  "attempts": 1, "exit_code": 0, "timed_out": False, "empty": False,
                  "patch_sha256": hashlib.sha256(FAKE_DIFF.encode("utf-8")).hexdigest()}
              and isinstance(proposal.get("wall_seconds"), (int, float))
              and line.get("candidate_diff_sha256") == proposal.get("patch_sha256")
              and line.get("candidate_patch_sha256") is None and line.get("candidate_commit") is None
              and line.get("applied") is False)

        # The isolate makes a --propose candidate as independent of the main
        # worktree as a checked-out commit: the proposer edits the clone, so
        # tracked build-input edits in the main tree cannot enter the
        # candidate, and the guard steps aside for --propose as for
        # --candidate-commit. The --rebuild-baseline exception is unchanged: a
        # stale baseline would be rebuilt from those edits.
        fake = FakeRun(status=["M  src/bin/ai/mod.rs", " M crates/x/src/lib.rs"], ab_codes=[0],
                       real=real_run, real_programs=(writer,))
        code, fake, ledger, _, err = iterate(["--propose", "--proposer-cmd", writer], fake, "propose-dirty",
                                             floor_path=rich_floor)
        check("preflight: with --propose a tracked change under the build inputs does not abort either: the "
              "iteration runs, the ledger says the edits were ignored, and a warning names --propose",
              code == 0 and ledger[-1]["decision"] == "KEEP"
              and ledger[-1]["dirty_build_inputs_ignored"] is True
              and "warning: main tree has 2 tracked change(s) under the build inputs" in err
              and "not refused with --propose" in err
              and read_json(os.path.join(scratch, "propose-dirty", "preflight.json"))["dirty_build_inputs"]
              == ["M  src/bin/ai/mod.rs", " M crates/x/src/lib.rs"]
              and len(proposer_calls(fake)) == 1 and len(calls_with(fake, "--run")) == 2)
        fake = FakeRunStale(status=["M  src/bin/ai/mod.rs"], ab_codes=[0], real=real_run, real_programs=(writer,))
        code, fake, ledger, _, _ = iterate(["--propose", "--proposer-cmd", writer, "--rebuild-baseline"], fake,
                                           "propose-dirtyrebuild", floor_path=rich_floor)
        check("preflight: --propose with --rebuild-baseline on a stale binary still refuses (the rebuild would "
              "compile the edits into the baseline), before any cargo, clone or proposer",
              code == 2 and ledger[-1]["aborted_in"] == "preflight"
              and ledger[-1]["reasons"][0].startswith("--rebuild-baseline refused")
              and "M  src/bin/ai/mod.rs" in ledger[-1]["reasons"][0]
              and ledger[-1]["dirty_build_inputs_ignored"] is False
              and not [a for a, _ in fake.calls if a[0] == "cargo"] and no_clone(fake) and not proposer_calls(fake))

        # --propose-model / --propose-agent pin the proposer alone: its argv
        # carries them, the replays keep --model / --agent, and the record and
        # plan.json name the pair that actually proposed.
        fake = FakeRun(ab_codes=[0], real=recording_run, real_programs=(writer,))
        code, fake, ledger, _, _ = iterate(["--propose", "--proposer-cmd", writer, "--model", "m1", "--agent", "a1",
                                            "--propose-model", "pm", "--propose-agent", "pa"], fake,
                                           "propose-pinned", floor_path=rich_floor)
        line = ledger[-1] if ledger else {}
        runs = proposer_calls(fake)
        replays = calls_with(fake, "--run")
        plan_document = read_json(os.path.join(scratch, "propose-pinned", "plan.json")) if code == 0 else {}
        check("propose: --propose-model / --propose-agent reach the proposer's argv only: the replays keep --model / "
              "--agent, and the ledger and plan.json record the effective pair",
              code == 0 and len(runs) == 1
              and runs[0][0][:-1] == [writer, "--session", "rsi-propose-propose-pinned", "--model", "pm", "--agent", "pa"]
              and runs[0][0][-1] == (line.get("proposal") or {}).get("prompt")
              and len(replays) == 2
              and all(flag_values(run, "--model") == ["m1"] and flag_values(run, "--agent") == ["a1"] for run in replays)
              and {key: (line.get("proposal") or {}).get(key) for key in ("model", "agent")} == {"model": "pm", "agent": "pa"}
              and plan_document.get("proposal") == {"model": "pm", "agent": "pa"})

        # With no agent flags at all the proposer must still run under an agent
        # that edits: an advisory-only proposer leaves the patch empty, and an
        # empty patch is never measured.
        def identity(**kw):
            fields = {"propose_model": None, "model": None, "propose_agent": None, "agent": None}
            fields.update(kw)
            return proposer_identity(argparse.Namespace(**fields))
        check("propose: with no agent flags the proposer runs as DEFAULT_PROPOSE_AGENT, and an explicit "
              "--agent still wins",
              identity() == {"model": None, "agent": DEFAULT_PROPOSE_AGENT}
              and identity(agent="a1") == {"model": None, "agent": "a1"}
              and identity(propose_agent="pa") == {"model": None, "agent": "pa"}
              and identity(agent="a1", propose_agent="pa") == {"model": None, "agent": "pa"})

        fake = FakeRun(ab_codes=[0], diff_text="", real=real_run, real_programs=(nothing,))
        code, fake, ledger, _, err = iterate(["--propose", "--proposer-cmd", nothing], fake, "propose-empty",
                                             floor_path=rich_floor)
        line = ledger[-1] if ledger else {}
        check("propose: a proposer that changes nothing is INVALID (exit 2) at the propose stage, recorded, with no "
              "build, replay or --ab and nothing applied",
              code == 2 and line.get("decision") == "INVALID" and line.get("exit_code") == 2
              and line.get("aborted_in") == "propose" and line.get("applied") is False
              and (line.get("proposal") or {}).get("empty") is True
              and line["proposal"]["patch_sha256"] == line.get("candidate_diff_sha256") == EMPTY_SHA256
              and line["proposal"]["attempts"] == 1 and line["proposal"]["exit_code"] == 0
              and line["proposal"]["timed_out"] is False
              and no_spend(fake) and not main_applies(fake)
              and os.path.isfile(os.path.join(scratch, "propose-empty", "decision.json"))
              and os.path.getsize(os.path.join(scratch, "propose-empty", "candidate.diff")) == 0)
        check("propose: the empty-proposal reason names the log, the timeout and the alternatives",
              bool(line.get("reasons")) and "the proposer changed nothing" in line["reasons"][0]
              and "proposer.log" in line["reasons"][0] and f"--propose-timeout (now {PROPOSE_TIMEOUT}s)" in line["reasons"][0]
              and "--candidate-patch" in line["reasons"][0] and "decision: INVALID (exit 2)" in err)
        check("propose: an empty proposal still records the proposer's reply and the (empty) touched paths, "
              "with the empty delta's sha256 and size",
              line.get("proposal_record") == {"reply_text": "proposer: nothing to change", "touched_paths": [],
                                              "diff_sha256": EMPTY_SHA256, "diff_bytes": 0})

        fake = FakeRun(ab_codes=[0], real=real_run, real_programs=(failing,))
        code, fake, ledger, _, _ = iterate(["--propose", "--proposer-cmd", failing], fake, "propose-fail",
                                           floor_path=rich_floor)
        line = ledger[-1] if ledger else {}
        check("propose: a proposer that exits non-zero is INVALID (exit 2) with its code and log; no candidate is captured",
              code == 2 and line.get("decision") == "INVALID" and line.get("aborted_in") == "propose"
              and line["proposal"]["exit_code"] == 3 and line["proposal"]["empty"] is None
              and line["proposal"]["patch_sha256"] is None and line["proposal"]["attempts"] == 1
              and line["proposal"]["timed_out"] is False and line.get("candidate_diff_sha256") is None
              and no_spend(fake) and not main_applies(fake)
              and "proposer: boom" in read_text(os.path.join(scratch, "propose-fail", "proposer.log"))
              and "exited 3" in line["reasons"][0] and "proposer.log" in line["reasons"][0])
        check("propose: a proposer that exits non-zero still records its last output; no delta was captured",
              line.get("proposal_record") == {"reply_text": "proposer: boom", "touched_paths": [],
                                              "diff_sha256": None, "diff_bytes": None})

        fake = FakeRun(ab_codes=[0], real=real_run, real_programs=(slow,))
        code, fake, ledger, _, _ = iterate(["--propose", "--proposer-cmd", slow, "--propose-timeout", "1"], fake,
                                           "propose-slow", floor_path=rich_floor)
        line = ledger[-1] if ledger else {}
        check("propose: a proposer that exceeds --propose-timeout is killed with its process group and is INVALID (exit 2)",
              code == 2 and line.get("decision") == "INVALID" and line.get("aborted_in") == "propose"
              and line["proposal"]["timed_out"] is True and line["proposal"]["exit_code"] is None
              and line["proposal"]["timeout"] == 1 and line["proposal"]["empty"] is None
              and line["proposal"]["attempts"] == 1 and no_spend(fake)
              and "exceeded --propose-timeout 1s" in line["reasons"][0]
              and "proposer: starting" in read_text(os.path.join(scratch, "propose-slow", "proposer.log")))
        check("propose: a proposer that times out still records what it printed before it was killed",
              (line.get("proposal_record") or {}).get("reply_text") == "proposer: starting"
              and line["proposal_record"]["touched_paths"] == [] and line["proposal_record"]["diff_sha256"] is None)

        fake = FakeRun()
        code, fake, ledger, _, _ = iterate(["--propose", "--proposer-cmd", os.path.join(scratch, "no-such-proposer")],
                                           fake, "propose-missing", floor_path=rich_floor)
        check("propose: a --proposer-cmd that is not an executable file aborts at preflight, before anything runs",
              code == 2 and ledger[-1]["aborted_in"] == "preflight"
              and "not found or not executable" in ledger[-1]["reasons"][0]
              and ledger[-1]["proposal"]["attempts"] == 0 and no_spend(fake) and no_clone(fake)
              and not proposer_calls(fake))
        fake = FakeRun(ab_codes=[0], real=real_run, real_programs=(writer,))
        code, fake, ledger, _, _ = iterate(["--propose", "--proposer-cmd", writer], fake, "propose-norows")
        check("propose: a noise floor without overall rows cannot render the prompt; preflight aborts, nothing runs",
              code == 2 and ledger[-1]["aborted_in"] == "preflight"
              and "proposer prompt cannot be rendered" in ledger[-1]["reasons"][0]
              and "overall.metrics" in ledger[-1]["reasons"][0]
              and no_spend(fake) and no_clone(fake) and not proposer_calls(fake))

        fake = FakeRun(real=real_run, real_programs=(writer,))
        code, fake, ledger, _, err = iterate(["--propose", "--proposer-cmd", writer, "--dry-run"], fake,
                                             "propose-dry", floor_path=rich_floor)
        check("dry-run --propose: exit 0, the plan shows the propose step with the prompt as a hash, nothing runs or "
              "is written",
              code == 0 and "[propose]" in err and "<prompt sha256 " in err and "rsi-propose-propose-dry" in err
              and expected_prompt not in err
              and no_spend(fake) and no_clone(fake) and not proposer_calls(fake)
              and not ledger and not os.path.exists(os.path.join(scratch, "propose-dry")))

        # ---- Propose + apply over a real throwaway repository ---------------
        # git runs for real here (clone, checkout, add, diff, apply); cargo and
        # rsi_replay.py stay canned. REPO_ROOT and LOOP_DIR point at the
        # throwaway repo for the duration of each case.
        def raw_git(cwd, *argv):
            return subprocess.run(["git", "-c", "user.name=selftest", "-c", "user.email=selftest@localhost",
                                   "-c", "commit.gpgsign=false", *argv],
                                  cwd=cwd, check=True, capture_output=True, text=True).stdout

        def make_repo(path):
            os.makedirs(os.path.join(path, "src"))
            for name, text in (("src/lib.rs", "fn main() {}\n"), ("README.md", "base\n"),
                               (".gitignore", "target/\nmeasurement/\nCargo.lock\n"), ("Cargo.lock", "# selftest\n")):
                with open(os.path.join(path, name), "w", encoding="utf-8") as handle:
                    handle.write(text)
            raw_git(path, "init", "--quiet", "-b", "main")
            raw_git(path, "add", "-A")
            raw_git(path, "commit", "--quiet", "-m", "base")
            # Written after the commit, so its mtime does not predate HEAD.
            binary = os.path.join(path, "target", "release", "a")
            os.makedirs(os.path.dirname(binary))
            with open(binary, "wb") as handle:
                handle.write(b"baseline-binary")
            os.chmod(binary, 0o755)
            return path

        def in_fresh_repo(extra, fake, stamp):
            repo = make_repo(os.path.join(scratch, "repo-" + stamp))
            # The driver reads the main tree with cwd=None (rev-parse, status,
            # log), i.e. from the process cwd: rsi.sh launches it from the repo
            # root, so the case does the same.
            saved = REPO_ROOT, LOOP_DIR, os.getcwd()
            globals()["REPO_ROOT"], globals()["LOOP_DIR"] = repo, os.path.join(repo, "measurement", "loop")
            os.chdir(repo)
            try:
                return iterate(extra, fake, stamp, floor_path=rich_floor)
            finally:
                os.chdir(saved[2])
                globals()["REPO_ROOT"], globals()["LOOP_DIR"] = saved[0], saved[1]

        def real_fake(*programs, **kwargs):
            return FakeRun(real=real_run, real_programs=("git", *programs), **kwargs)

        repo = os.path.join(scratch, "repo-realkeep")
        fake = real_fake(git_writer, ab_codes=[0])
        code, fake, ledger, _, err = in_fresh_repo(["--propose", "--proposer-cmd", git_writer, "--apply-on-keep"],
                                                   fake, "realkeep")
        line = ledger[-1] if ledger else {}
        diff_text = read_text(os.path.join(repo, "measurement", "loop", "realkeep", "candidate.diff"))
        check("apply (real git): a KEEP proposal is applied to the main tree with git apply; exactly its paths change, "
              "nothing is committed",
              code == 0 and line.get("decision") == "KEEP" and line.get("applied") is True
              and line.get("applied_paths") == ["src/lib.rs", "src/new_file.rs"]
              and raw_git(repo, "status", "--porcelain", "-uall").splitlines() == [" M src/lib.rs", "?? src/new_file.rs"]
              and read_text(os.path.join(repo, "src", "lib.rs")) == 'fn main() { println!("proposed"); }\n'
              and read_text(os.path.join(repo, "src", "new_file.rs")) == "pub fn new() {}\n"
              and raw_git(repo, "rev-list", "--count", "HEAD").strip() == "1"
              and "diff --git a/src/lib.rs b/src/lib.rs" in diff_text
              and "diff --git a/src/new_file.rs b/src/new_file.rs" in diff_text
              and line.get("candidate_diff_sha256") == hashlib.sha256(diff_text.encode("utf-8")).hexdigest()
              and line["proposal"]["patch_sha256"] == line["candidate_diff_sha256"]
              and line["proposal"]["empty"] is False and line["proposal"]["exit_code"] == 0
              and "applied: candidate.diff -> main tree, nothing committed; 2 change(s):" in err
              and " M src/lib.rs" in err and "?? src/new_file.rs" in err)
        check("propose (real git): the record lists the paths `git status` reports in the isolate before the "
              "delta is staged, the proposer's reply, and the delta's sha256 and size",
              line.get("proposal_record") == {"reply_text": "proposer: done",
                                              "touched_paths": ["src/lib.rs", "src/new_file.rs"],
                                              "diff_sha256": line.get("candidate_diff_sha256"),
                                              "diff_bytes": os.path.getsize(os.path.join(
                                                  repo, "measurement", "loop", "realkeep", "candidate.diff"))})
        for ab_code, name, exit_code in ((1, "REJECT", 1), (3, "INCONCLUSIVE", 3)):
            repo = os.path.join(scratch, "repo-real" + name.lower())
            fake = real_fake(git_writer, ab_codes=[ab_code])
            code, fake, ledger, _, err = in_fresh_repo(["--propose", "--proposer-cmd", git_writer, "--apply-on-keep"],
                                                       fake, "real" + name.lower())
            check(f"apply (real git): a {name} proposal with --apply-on-keep leaves the main tree untouched "
                  f"(exit {exit_code})",
                  code == exit_code and ledger[-1]["decision"] == name and ledger[-1]["applied"] is False
                  and ledger[-1].get("applied_paths") is None
                  and raw_git(repo, "status", "--porcelain", "-uall") == ""
                  and read_text(os.path.join(repo, "src", "lib.rs")) == "fn main() {}\n"
                  and not os.path.exists(os.path.join(repo, "src", "new_file.rs"))
                  and "applied:" not in err)
        repo = os.path.join(scratch, "repo-realempty")
        fake = real_fake(nothing, ab_codes=[0])
        code, fake, ledger, _, _ = in_fresh_repo(["--propose", "--proposer-cmd", nothing], fake, "realempty")
        check("propose (real git): a proposer that writes nothing yields an empty candidate.diff from the real "
              "`git diff`; INVALID (exit 2), no build, the main tree untouched",
              code == 2 and ledger[-1]["decision"] == "INVALID" and ledger[-1]["aborted_in"] == "propose"
              and ledger[-1]["proposal"]["empty"] is True
              and os.path.getsize(os.path.join(repo, "measurement", "loop", "realempty", "candidate.diff")) == 0
              and no_spend(fake) and raw_git(repo, "status", "--porcelain", "-uall") == "")
        check("propose (real git): an empty proposal records no path from the real `git status`, a 0-byte delta "
              "and the reply",
              ledger[-1].get("proposal_record") == {"reply_text": "proposer: nothing to change", "touched_paths": [],
                                                    "diff_sha256": EMPTY_SHA256, "diff_bytes": 0})
        repo = os.path.join(scratch, "repo-realdry")
        fake = real_fake(git_writer)
        code, fake, ledger, _, err = in_fresh_repo(["--propose", "--proposer-cmd", git_writer, "--dry-run"], fake,
                                                   "realdry")
        check("dry-run --propose (real git): exit 0 over a real repository, the plan is printed, no measurement/ dir "
              "is created",
              code == 0 and "[propose]" in err and "[apply]" not in err
              and not os.path.exists(os.path.join(repo, "measurement")) and not ledger
              and raw_git(repo, "status", "--porcelain", "-uall") == "")

        fake = FakeRun(ab_codes=[0], apply_code=1)
        code, fake, ledger, _, _ = iterate(["--candidate-patch", patch, "--apply-on-keep"], fake, "applyfail")
        check("apply: a candidate.diff git refuses on KEEP is ABORT (exit 2) at the apply stage, recorded as not applied",
              code == 2 and ledger[-1]["decision"] == "ABORT" and ledger[-1]["aborted_in"] == "apply"
              and ledger[-1]["applied"] is False and "the A/B verdict was KEEP" in ledger[-1]["reasons"][0]
              and "patch failed" in ledger[-1]["reasons"][0]
              and os.path.isfile(os.path.join(scratch, "applyfail", "decision.json")))

        # ---- Proposal memory: the next proposer is shown the last ones ------
        # The ledger now holds every --propose case above plus applyfail; a
        # recorded entry appended last is the newest one the next prompt shows.
        append_ledger(dict(recorded, stamp="20261203-172050"))
        fake = FakeRun(ab_codes=[0], real=recording_run, real_programs=(writer,))
        code, fake, ledger, _, _ = iterate(["--propose", "--proposer-cmd", writer], fake, "propose-memory",
                                           floor_path=rich_floor)
        prompt = proposer_calls(fake)[0][0][-1]
        check("propose: the next proposer's prompt carries the recorded attempts (excerpt, touched paths, size) "
              "next to the one-line entries that have no record",
              code == 0 and f"{block}\n" in prompt and "  said: proposer: starting" in prompt
              and "- applyfail: ABORT (exit 2, aborted in apply); patch " in prompt
              and "- propose-missing: ABORT (exit 2, aborted in preflight); patch ?; files no files." in prompt
              and "none yet" not in prompt and prompt.index(block) < prompt.index("## Budget"))

        # ---- Usage ---------------------------------------------------------
        def exit_code_of(argv):
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                try:
                    return main(argv)
                except SystemExit as exc:
                    return exc.code

        check("usage: --propose-timeout below 1, or a proposer flag without --propose, exits 2",
              exit_code_of(["--propose", "--propose-timeout", "0"]) == 2
              and exit_code_of(["--proposer-cmd", "x"]) == 2
              and exit_code_of(["--propose-timeout", "5"]) == 2
              and exit_code_of(["--propose-model", "m"]) == 2 and exit_code_of(["--propose-agent", "a"]) == 2)
        check("usage: --max-rounds 0 and conflicting modes exit 2",
              exit_code_of(["--max-rounds", "0"]) == 2 and exit_code_of(["--dry-run", "--iteration"]) == 2)
        check("usage: --allow-stale-baseline and --rebuild-baseline are mutually exclusive (exit 2)",
              exit_code_of(["--allow-stale-baseline", "--rebuild-baseline"]) == 2)
        check("usage: --exclude-self without a UUID exits 2", exit_code_of(["--exclude-self", "nope"]) == 2)
    finally:
        globals()["run"], globals()["LOOP_DIR"] = real_run, real_loop_dir
        shutil.rmtree(scratch, ignore_errors=True)

    print(f"\n{len(failures)} failure(s)")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

class GivenAction(argparse.Action):
    """Store the value and mark the flag as given, so an option whose default
    is itself a usable value can still tell the two apart."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, self.dest + "_given", True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--iteration", action="store_true",
                      help="run one complete iteration for real (the default when no other mode is given)")
    mode.add_argument("--dry-run", action="store_true", help="print every planned command and the preflight result; write nothing")
    mode.add_argument("--selftest", action="store_true", help="offline unit tests (mocked subprocess, no model calls, no builds)")
    parser.add_argument("--candidate-patch", metavar="PATH", help="unified diff applied in the isolate")
    parser.add_argument("--candidate-commit", metavar="REV", help="commit the isolate checks out (detached) before the patch")
    parser.add_argument("--propose", action="store_true",
                        help="the agent writes the candidate itself: it runs non-interactively inside the isolate and its "
                             "uncommitted change becomes candidate.diff")
    parser.add_argument("--propose-timeout", type=int, default=PROPOSE_TIMEOUT, action=GivenAction, metavar="S",
                        help="wall-clock limit of the proposer run, with --propose (default: %(default)s)")
    parser.add_argument("--proposer-cmd", default=None, metavar="CMD",
                        help="agent binary that proposes, with --propose; a path relative to the repo root "
                             "(default: target/release/a)")
    parser.add_argument("--propose-model", default=None, metavar="M",
                        help="pass --model to the proposer only, with --propose (default: empty, the replay's --model)")
    parser.add_argument("--propose-agent", default=None, metavar="A",
                        help="pass --agent to the proposer only, with --propose "
                             f"(default: {DEFAULT_PROPOSE_AGENT}, an agent that edits; the replay's --agent when one is given)")
    parser.add_argument("--apply-on-keep", action="store_true", help="on KEEP, git apply candidate.diff to the main tree (refused when it is dirty)")
    parser.add_argument("--raise-power", action="store_true", help="on INCONCLUSIVE, rerun each side up to --max-rounds and re-decide")
    parser.add_argument("--max-rounds", type=int, default=3, metavar="N", help="rounds per side with --raise-power (default: %(default)s)")
    parser.add_argument("--timeout", type=int, default=600, metavar="S", help="per-turn wall-clock limit forwarded to rsi_replay.py (default: %(default)s)")
    parser.add_argument("--json", action="store_true", help="print the decision record as JSON on stdout")
    parser.add_argument("--task", action="append", default=[], metavar="ID",
                        help="task id or unique fragment, repeatable (default: every task rsi_replay.py classifies `replay`)")
    parser.add_argument("--corpus", default=CORPUS_DIR, metavar="DIR", help="corpus directory (default: %(default)s)")
    parser.add_argument("--exclude-self", action="append", default=[], metavar="UUID",
                        help="a session this loop runs in, repeatable (the loop cannot know it; scripts/rsi.sh run "
                             "passes RSI_SELF_SESSION, else the serve turn's A_SERVE_TITLE_SESSION): the corpus "
                             "builder excludes it (rsi_corpus.py --dump --exclude-self UUID) and the loop refuses to "
                             "replay a corpus task that still comes from it")
    parser.add_argument("--noise-report", default=NOISE_DEFAULT, metavar="FILE_OR_DIR",
                        help="rsi_noise.json or a dir holding one, the noise floor (default: %(default)s)")
    parser.add_argument("--model", help="pass --model to the agent on both sides")
    parser.add_argument("--agent", help="pass --agent to the agent on both sides")
    parser.add_argument("--rsi-cmd", default=RSI_CMD_DEFAULT, help="rsi_signals launcher forwarded to rsi_replay.py (default: %(default)s)")
    parser.add_argument("--features", default=DEFAULT_FEATURES, metavar="F1,F2",
                        help="cargo features of the candidate build, as rust_tools/<name> (default: %(default)s; empty for none)")
    parser.add_argument("--expect-diff", default=EXPECT_DIFF, metavar="KEY[,KEY]",
                        help="fingerprint keys rsi_replay.py --ab may see differ (default: %(default)s)")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--allow-stale-baseline", action="store_true",
                          help="proceed against a baseline binary that predates HEAD (recorded as stale_baseline: true)")
    baseline.add_argument("--rebuild-baseline", action="store_true",
                          help="when the baseline binary predates HEAD, rebuild target/release/a from the main tree first (slow)")
    parser.add_argument("--allow-repeat", action="store_true",
                        help="measure a patch the ledger already judged instead of refusing it as a duplicate")
    parser.add_argument("--allow-floor-gap", action="store_true",
                        help="measure even when the noise floor has no row for any selected task (recorded as "
                             "floor_gap_allowed: true)")
    parser.add_argument("--stamp", default=datetime.now().strftime("%Y%m%d-%H%M%S"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.selftest:
        return cmd_selftest()
    if args.max_rounds < 1:
        parser.error("--max-rounds must be at least 1")
    for session in args.exclude_self:
        if not rsi_corpus.SESSION_RE.match(session):
            parser.error(f"--exclude-self {session!r} is not a UUID")
    # A value given without --propose is a usage error rather than a flag
    # silently ignored. --proposer-cmd and --propose-model / --propose-agent
    # are None until here for that reason; --propose-timeout defaults to the
    # budget itself, so the marker GivenAction sets is what tells a given
    # value from the default.
    if (getattr(args, "propose_timeout_given", False) or args.proposer_cmd is not None
            or args.propose_model or args.propose_agent) and not args.propose:
        parser.error("--propose-timeout, --proposer-cmd, --propose-model and --propose-agent go with --propose")
    if args.proposer_cmd is None:
        args.proposer_cmd = BASELINE_BINARY
    if args.propose_timeout < 1:
        parser.error("--propose-timeout must be at least 1")
    if os.path.isdir(os.path.join(LOOP_DIR, args.stamp)):
        print(f"rsi_loop: stamp already exists: {LOOP_REL}/{args.stamp}", file=sys.stderr)
        return 2
    if not args.task:
        args.task = resolve_default_tasks(args.corpus)
        if not args.task:
            print("rsi_loop: no task classified `replay` in the corpus; pass --task", file=sys.stderr)
            return 2

    install_interrupt_handlers()
    record = {"runs": {"baseline": [], "candidate": []}, "run_exit_codes": {}, "applied": False}
    try:
        pre = preflight(args, args.stamp)
        if args.propose:
            # What preflight knows about the proposer, then the run's outcome
            # as run_proposer and the candidate capture fill it in.
            record["proposal"] = {**(pre.get("proposal") or {}), "attempts": 0, "exit_code": None, "timed_out": False,
                                  "wall_seconds": None, "empty": None, "patch_sha256": None}
        for warning in pre["warnings"]:
            print(f"warning: {warning}", file=sys.stderr)
        if args.dry_run:
            # The plan is always shown, so a failing preflight still exposes
            # every command the iteration would have run.
            plan = build_plan(args, pre)
            record["plan"] = [format_step(step) for step in plan]
            print("planned commands:", file=sys.stderr)
            for step in plan:
                print(f"  {format_step(step)}", file=sys.stderr)
            if pre["problems"]:
                record["decision"] = "ABORT"
                record["exit_code"] = 2
                record["aborted_in"] = "preflight"
                record["reasons"] = pre["problems"]
                print("preflight: the iteration would abort here (reasons below)", file=sys.stderr)
                return finish(args, pre, record, True)
            if pre.get("baseline_binary", {}).get("stale") and not args.rebuild_baseline:
                record["stale_baseline"] = True
                if not args.allow_stale_baseline:
                    record["decision"] = "INVALID"
                    record["exit_code"] = 2
                    record["aborted_in"] = "baseline"
                    record["reasons"] = [stale_baseline_reason(pre)]
                    print("baseline: the iteration would abort here (reasons below)", file=sys.stderr)
                    return finish(args, pre, record, True)
            record["decision"] = "DRY-RUN"
            record["exit_code"] = 0
            record["reasons"] = ["preflight ok; nothing was executed"]
            return finish(args, pre, record, True)
        if pre["problems"]:
            record["decision"] = "ABORT"
            record["exit_code"] = 2
            record["aborted_in"] = "preflight"
            record["reasons"] = pre["problems"]
            os.makedirs(guard_write(os.path.join(LOOP_DIR, args.stamp)), exist_ok=False)
            return finish(args, pre, record, False)
        plan = build_plan(args, pre)
        decision = execute(args, pre, plan, record)
        return finish(args, pre, record, False)
    except GuardError as exc:
        print(f"rsi_loop: guardrail: {exc}", file=sys.stderr)
        return 2
    except Interrupted as exc:
        print(f"rsi_loop: interrupted by {exc}", file=sys.stderr)
        return 128 + exc.signum
    except Exception as exc:  # a crashed driver must not look like a decision
        print(f"rsi_loop: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
