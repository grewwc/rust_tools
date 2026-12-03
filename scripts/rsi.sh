#!/bin/bash
# One-click runner for the `rsi_signals` binary (src/bin/rsi_signals.rs), the
# RSI corpus builder (scripts/rsi_corpus.py) and the RSI loop driver
# (scripts/rsi_loop.py).
#
# Builds the binary incrementally (cargo no-ops when it is up to date) and then
# runs the requested command, so there is no manual compile step before taking
# a measurement or adding sessions to the corpus. `run` and `loop` skip that
# build: the loop drives rsi_replay.py, which builds rsi_signals through this
# script itself when it reads the signals.
#
# Usage:
#   scripts/rsi.sh              One-click: snapshot the most recently modified
#                               session (newest `<id>.assets` directory).
#   scripts/rsi.sh <args...>    Every argument is passed verbatim, e.g.
#                                 --session-id <ID> [--pretty]
#                                 round --manifest <path> [--pretty]
#                                 compare --baseline <p> --current <p> [--policy <p>]
#   scripts/rsi.sh corpus <window> [--exclude <id>]...
#                               Add sessions to measurement/corpus: dump the
#                               window from the session store into
#                               source_dump.json (--merge: archived tasks
#                               survive), rebuild tasks.jsonl + manifest.json
#                               from it, and verify. <window> is
#                                 --days N | --since DAY [--until DAY]
#                               e.g. `scripts/rsi.sh corpus --days 1`. Every
#                               extra argument goes to `rsi_corpus.py --dump`
#                               (--tier, --no-profile, ...). Offline: no model
#                               call, the store is only read.
#   scripts/rsi.sh run [flags]  One complete RSI iteration as a single command:
#                               check the prerequisites, resolve the candidate,
#                               call `loop --iteration`, print a summary (stderr)
#                               and exit with the loop's code. Every failed
#                               check names the command that fixes it:
#                                 - a tracked change under the build inputs
#                                   (src/, crates/, Cargo.toml, build.rs,
#                                   .cargo/, rust-toolchain*)
#                                 - measurement/corpus lacks tasks.jsonl or
#                                   manifest.json
#                                 - the noise floor is missing
#                                 - the candidate is empty
#                               Candidate, by precedence:
#                                 --candidate-commit REV   commit the isolate
#                                                           checks out (detached)
#                                 --candidate-patch PATH   unified diff applied
#                                                           in the isolate
#                                 --propose                the agent writes the
#                                                           candidate itself,
#                                                           non-interactively in
#                                                           the isolate (its
#                                                           uncommitted change is
#                                                           candidate.diff); a
#                                                           commit / patch given
#                                                           too is applied first
#                                 (none)                   the worktree diff of
#                                                           the tracked files,
#                                                           `git diff HEAD
#                                                           --binary`, saved as
#                                                           measurement/candidates/
#                                                           <stamp>.diff (the
#                                                           directory carries a
#                                                           self-ignoring
#                                                           .gitignore, so the
#                                                           patch never counts
#                                                           as a dirty tree)
#                               Flags read here:
#                                 --dry-run          same checks and candidate,
#                                                    then `loop --dry-run`: no
#                                                    clone, build or model call
#                                 --iteration        the default (a run for real)
#                                 --task ID          repeatable; default: every
#                                                    task rsi_replay.py classifies
#                                                    `replay`
#                                 --corpus DIR       default measurement/corpus
#                                 --noise-report X   rsi_noise.json or a dir
#                                                    holding one; default
#                                                    measurement/noise
#                                 --stamp STAMP      iteration directory under
#                                                    measurement/loop/
#                                                    (default: a timestamp)
#                               Flags forwarded verbatim: --apply-on-keep, --json,
#                               --raise-power, --max-rounds N, --timeout S,
#                               --model M, --agent A, --rsi-cmd CMD, --features
#                               F1,F2, --expect-diff KEY[,KEY], --propose-timeout
#                               S (default 7200), --proposer-cmd CMD,
#                               --propose-model M, --propose-agent A (with
#                               --propose: the model / agent the proposer
#                               runs with; default empty, i.e. the proposer
#                               inherits --model / --agent),
#                               --exclude-self UUID.
#                               Self-exclusion: the loop refuses a corpus task
#                               that comes from the session `run` itself runs
#                               in, so that session is passed as
#                               --exclude-self: RSI_SELF_SESSION, else the
#                               serve turn's A_SERVE_TITLE_SESSION when the
#                               runtime set one. With neither, one warning and
#                               no self-exclusion: the session store cannot
#                               name the live session (its newest directory is
#                               not it), so nothing is guessed.
#                               Examples:
#                                 scripts/rsi.sh run --dry-run
#                                 scripts/rsi.sh run
#                                 scripts/rsi.sh run --task rsi-day-2d5922a0 --raise-power
#                                 scripts/rsi.sh run --candidate-commit feat/x --apply-on-keep
#                                 scripts/rsi.sh run --candidate-patch measurement/candidates/my.diff --json
#                                 scripts/rsi.sh run --propose --apply-on-keep
#                                 scripts/rsi.sh run --propose --propose-model M --propose-agent A
#   scripts/rsi.sh loop <args...>
#                               One autonomous RSI iteration
#                               (scripts/rsi_loop.py): preflight, candidate
#                               isolate, build, two replays, --ab verdict,
#                               ledger. Every argument is passed verbatim,
#                               e.g. `loop --dry-run --candidate-patch <p>` or
#                               `loop --selftest`. Nothing is committed.
#   make rsi                    Same as the no-argument form.
#   make rsi-loop               Same as `loop --selftest`.
#
# Environment:
#   RSI_PROFILE=release   Build with --release and run target/release/rsi_signals.
#   RSI_HISTORY_ROOT      Sessions root for the one-click default and for
#                         `corpus` (default: $HOME/.history_file.sessions, the
#                         same placement the binary derives from its history
#                         file).
#   RSI_CORPUS_DIR        Corpus directory for `corpus`
#                         (default: measurement/corpus).
#   RSI_SELF_SESSION      Session `run` is executed in (a UUID), passed to the
#                         loop as --exclude-self. Falls back to the serve
#                         turn's A_SERVE_TITLE_SESSION when the runtime set it.
#
# The repo root is resolved from this script's own path, so it works from any
# cwd; the binary then runs with the repo root as its cwd, so relative paths in
# arguments resolve against the repo root.
#
# Exit codes are the binary's (0 ok, 1 gate not PASS, 2 usage/data error). The
# build step's exit code propagates unchanged, and the one-click default exits 2
# when no session directory is found. `corpus` exits with the first failing
# step's code (rsi_corpus.py: 0 ok, 1 a verify check failed, 2 usage/data
# error). `loop` exits with rsi_loop.py's code (0 KEEP, 1 REJECT, 2 INVALID,
# ABORT or usage, 3 INCONCLUSIVE). `run` exits with that same loop code, or 2
# when one of its own checks fails. Only the one-click default and the `run`
# progress and summary lines write to stderr, so stdout is always the binary's
# JSON (with `run --json`, the loop's decision record).

set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$script_dir/.."

# `run`: one complete RSI iteration behind a single command. The checks below
# mirror the loop's preflight so a failure comes with the command that fixes
# it; the loop's own preflight stays the authority. Dispatched before the build
# below for the same reason as `loop`.
if [ "${1:-}" = "run" ]; then
    shift

    # --flag=V -> --flag V, so every flag read below has one shape.
    argv=()
    for arg in "$@"; do
        case "$arg" in
            --candidate-commit=*|--candidate-patch=*|--task=*|--corpus=*|--noise-report=*|--stamp=*|\
            --propose-timeout=*|--proposer-cmd=*|--propose-model=*|--propose-agent=*|--exclude-self=*)
                argv+=("${arg%%=*}" "${arg#*=}") ;;
            *) argv+=("$arg") ;;
        esac
    done
    set -- ${argv[@]+"${argv[@]}"}

    dry_run=0
    apply_on_keep=0
    propose=0
    candidate_commit=
    candidate_patch=
    corpus=measurement/corpus
    noise_report=measurement/noise
    stamp=
    stamp_given=0
    exclude_self=0
    tasks=()
    loop_args=()
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --dry-run) dry_run=1; shift ;;
            --iteration) dry_run=0; shift ;;
            --apply-on-keep) apply_on_keep=1; loop_args+=("$1"); shift ;;
            --propose) propose=1; loop_args+=("$1"); shift ;;
            --selftest)
                echo "rsi run: --selftest is a loop mode: scripts/rsi.sh loop --selftest" >&2
                exit 2 ;;
            -h|--help)
                sed -n '2,/^$/p' "$script_dir/$(basename "$0")" | sed 's/^# \{0,1\}//'
                exit 0 ;;
            --propose-model|--propose-agent)
                # Forwarded as a pair, so a missing value is refused here; the
                # loop reads them with --propose. Not given: nothing is passed
                # and the proposer inherits --model / --agent (the default).
                if [ "$#" -lt 2 ]; then
                    echo "rsi run: $1 needs a value" >&2
                    exit 2
                fi
                loop_args+=("$1" "$2")
                shift 2 ;;
            --candidate-commit|--candidate-patch|--task|--corpus|--noise-report|--stamp|--exclude-self)
                if [ "$#" -lt 2 ]; then
                    echo "rsi run: $1 needs a value" >&2
                    exit 2
                fi
                case "$1" in
                    --candidate-commit) candidate_commit=$2 ;;
                    --candidate-patch) candidate_patch=$2 ;;
                    --task) tasks+=("$2") ;;
                    --corpus) corpus=$2 ;;
                    --noise-report) noise_report=$2 ;;
                    --stamp) stamp=$2; stamp_given=1 ;;
                    --exclude-self) exclude_self=1 ;;
                esac
                loop_args+=("$1" "$2")
                shift 2 ;;
            *) loop_args+=("$1"); shift ;;
        esac
    done

    # Build inputs: a tracked change there leaves target/release/a (the
    # baseline) unattributable to HEAD. The loop owns this decision: with an
    # isolated candidate (--propose, --candidate-commit, --candidate-patch) it
    # warns and records dirty_build_inputs_ignored instead of aborting, so this
    # pre-check only refuses the worktree mode and otherwise defers to it.
    isolated=0
    for arg in "${loop_args[@]}"; do
        case "$arg" in
            --propose|--candidate-commit|--candidate-commit=*|--candidate-patch|--candidate-patch=*) isolated=1 ;;
        esac
    done
    dirty=$(GIT_OPTIONAL_LOCKS=0 git status --porcelain -uall -- src crates Cargo.toml build.rs .cargo 'rust-toolchain*' \
            | grep -v '^??' || true)
    if [ -n "$dirty" ] && [ "$isolated" -eq 0 ]; then
        echo "rsi run: tracked changes under the build inputs (src/, crates/, Cargo.toml, build.rs, .cargo/, rust-toolchain*):" >&2
        printf '  %s\n' "$dirty" >&2
        cat >&2 <<'EOF'
  target/release/a is the baseline and must be attributable to HEAD, so the loop refuses this tree.
  Fix: put the change on a branch that is NOT checked out, then measure that commit:
    git switch -c rsi-candidate && git add -A && git commit -m "rsi candidate" && git switch -
    scripts/rsi.sh run --candidate-commit rsi-candidate
  or export it, restore the tree yourself, then measure the patch:
    git diff HEAD --binary > measurement/candidates/my.diff
    scripts/rsi.sh run --candidate-patch measurement/candidates/my.diff
EOF
        exit 2
    fi

    # Corpus: tasks.jsonl and manifest.json (the loop also checks their sha).
    if [ ! -f "$corpus/tasks.jsonl" ] || [ ! -f "$corpus/manifest.json" ]; then
        echo "rsi run: corpus missing: $corpus (expected tasks.jsonl and manifest.json)" >&2
        echo "  Fix: build it from the session store (offline, no model call), e.g." >&2
        echo "    scripts/rsi.sh corpus --days 7" >&2
        echo "  or point at another one: scripts/rsi.sh run --corpus DIR" >&2
        exit 2
    fi

    # Default tasks: what rsi_replay.py classifies `replay` (the loop's own
    # default), spelled out so the plan and the hints below name them.
    if [ ${#tasks[@]} -eq 0 ]; then
        listed=$(python3 scripts/rsi_replay.py --list --jsonl --corpus "$corpus" 2>&1) || {
            echo "rsi run: cannot list the tasks of the corpus at $corpus:" >&2
            printf '%s\n' "$listed" | tail -n 5 >&2
            echo "  Fix: rebuild it, e.g. scripts/rsi.sh corpus --days 7" >&2
            exit 2
        }
        for task in $(printf '%s\n' "$listed" | python3 -c '
import json, sys
for line in sys.stdin:
    if line.strip() and json.loads(line).get("verdict") == "replay":
        print(json.loads(line)["task_id"])'); do
            tasks+=("$task")
            loop_args+=(--task "$task")
        done
    fi
    task_flags=
    task_list=
    for task in ${tasks[@]+"${tasks[@]}"}; do
        task_flags="$task_flags --task $task"
        task_list="$task_list $task"
    done

    # Noise floor: --ab returns INCONCLUSIVE without one, by design.
    if [ -f "$noise_report" ]; then
        floor=$noise_report
    elif [ -f "$noise_report/rsi_noise.json" ]; then
        floor=$noise_report/rsi_noise.json
    else
        echo "rsi run: noise floor missing: $noise_report (expected rsi_noise.json); --ab cannot judge without it" >&2
        echo "  Fix: create it from at least 3 replays of ONE configuration (same binary, corpus, model, agent):" >&2
        for index in 1 2 3; do
            echo "    python3 scripts/rsi_replay.py --run${task_flags:- --task <task-id>} --out measurement/replay/noise-$index" >&2
        done
        echo "    python3 scripts/rsi_replay.py --noise measurement/replay/noise-1 measurement/replay/noise-2 measurement/replay/noise-3 --out $noise_report" >&2
        replay_dirs=$(find measurement/replay -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort || true)
        if [ "$(printf '%s\n' "$replay_dirs" | grep -c .)" -ge 2 ]; then
            echo "  or, from the replay dirs that already exist:" >&2
            echo "    python3 scripts/rsi_replay.py --noise $(printf '%s ' $replay_dirs)--out $noise_report" >&2
        fi
        exit 2
    fi

    # Candidate: explicit, the agent's own (--propose), or the worktree diff of
    # the tracked files. The stamp names both the patch and the iteration
    # directory. With --propose the worktree diff is never taken: the candidate
    # is what the agent writes in the isolate, so an idle worktree is not an
    # error (a commit / patch given too is applied there first, by the loop).
    [ -n "$stamp" ] || stamp=$(date +%Y%m%d-%H%M%S)
    if [ "$propose" -eq 1 ]; then
        echo "rsi run: candidate = the agent's own proposal (--propose)" >&2
    elif [ -z "$candidate_commit" ] && [ -z "$candidate_patch" ]; then
        mkdir -p measurement/candidates
        # Self-ignoring: the patches are transient, and the loop refuses
        # --apply-on-keep on any untracked file outside measurement/loop/.
        [ -f measurement/candidates/.gitignore ] || printf '*\n' > measurement/candidates/.gitignore
        candidate_patch=measurement/candidates/$stamp.diff
        git diff HEAD --binary > "$candidate_patch"
        if [ ! -s "$candidate_patch" ]; then
            rm -f "$candidate_patch"
            echo "rsi run: the worktree has no tracked changes, so there is no candidate to measure" >&2
            echo "  Fix: make the change and rerun, or measure a commit or a patch:" >&2
            echo "    scripts/rsi.sh run --candidate-commit REV" >&2
            echo "    scripts/rsi.sh run --candidate-patch PATH" >&2
            exit 2
        fi
        loop_args+=(--candidate-patch "$candidate_patch")
        echo "rsi run: candidate = worktree diff -> $candidate_patch ($(wc -c < "$candidate_patch") bytes)" >&2
        if [ "$apply_on_keep" -eq 1 ]; then
            echo "rsi run: note: --apply-on-keep will be refused, the worktree diff is itself what makes the tree dirty; use --candidate-commit REV on a clean tree" >&2
        fi
    fi
    if [ "$stamp_given" -eq 0 ]; then
        loop_args+=(--stamp "$stamp")
    fi

    # Self-exclusion: the session this command runs in, which the loop refuses
    # to replay a corpus task from. The runtime exports no session id to the
    # commands an agent runs (AI_AGENT_COMMAND is a bare marker) except the
    # serve turn child's A_SERVE_TITLE_SESSION, inherited by the tools it runs;
    # RSI_SELF_SESSION overrides it. Nothing is guessed from the session store:
    # its newest directory is not the live session (asset directories and
    # databases do not correspond one to one, and several sessions can be live
    # at once), so with no value the run proceeds and says so.
    if [ "$exclude_self" -eq 0 ]; then
        self_session=
        self_source=
        if [ -n "${RSI_SELF_SESSION:-}" ]; then
            self_session=$RSI_SELF_SESSION
            self_source=RSI_SELF_SESSION
        elif [ -n "${A_SERVE_TITLE_SESSION:-}" ]; then
            self_session=$A_SERVE_TITLE_SESSION
            self_source=A_SERVE_TITLE_SESSION
        fi
        uuid_re='^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
        if [ -z "$self_session" ]; then
            echo "rsi run: self-exclusion skipped: no session id (set RSI_SELF_SESSION=<uuid> or pass --exclude-self <uuid>)" >&2
        elif [[ "$self_session" =~ $uuid_re ]]; then
            loop_args+=(--exclude-self "$self_session")
        else
            echo "rsi run: self-exclusion skipped: $self_source='$self_session' is not a UUID" >&2
        fi
    fi

    if [ "$dry_run" -eq 1 ]; then
        mode=--dry-run
    else
        mode=--iteration
    fi
    echo "rsi run: tasks:${task_list:- (none)}  corpus: $corpus  noise floor: $floor" >&2
    echo "rsi run: python3 scripts/rsi_loop.py $mode ${loop_args[*]}" >&2

    # The loop's exit code is the verdict; `|| rc=$?` keeps it past `set -e`.
    rc=0
    python3 scripts/rsi_loop.py "$mode" ${loop_args[@]+"${loop_args[@]}"} || rc=$?

    # Human summary on stderr (stdout stays the loop's JSON with --json).
    python3 - "measurement/loop/$stamp" "$rc" "$dry_run" <<'PY' || echo "rsi run: summary unavailable" >&2
import json
import os
import sys

iter_dir, rc, dry_run = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"


def out(text):
    print(f"rsi run: {text}", file=sys.stderr)


def num(value, signed=False):
    if value is None:
        return "n/a"
    text = f"{value:.3f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)
    return f"+{text}" if signed and not text.startswith("-") else text


def pct(value):
    return "n/a" if value is None else f"{value:+.1f}%"


def row(scope, metric):
    out(f"  {scope}{metric['metric']:26s} {num(metric['base']):>12s} -> {num(metric['cand']):<12s} "
        f"delta {num(metric['delta'], True):>12s} {pct(metric['delta_pct']):>8s}   "
        f"tolerance +/-{num(metric['tolerance_abs'])} ({pct(metric['tolerance_pct'])})  {metric['signal']}")


if dry_run:
    out(f"dry-run: nothing was executed and {iter_dir}/ was not created (loop exit {rc})")
    sys.exit(0)

record_path = os.path.join(iter_dir, "decision.json")
if not os.path.isfile(record_path):
    out(f"no decision record at {record_path} (loop exit {rc})")
    sys.exit(0)
with open(record_path, encoding="utf-8") as handle:
    record = json.load(handle)
out(f"decision {record.get('decision')} (exit {rc}), aborted in: {record.get('aborted_in') or '-'}")
for reason in record.get("reasons") or []:
    out(f"  - {reason}")
out(f"iteration {iter_dir}/ (decision.json; ledger measurement/loop/ledger.jsonl)")
proposal = record.get("proposal")
if proposal:
    outcome = f"timed out after {proposal.get('timeout')}s" if proposal.get("timed_out") else f"exit {proposal.get('exit_code')}"
    patch = "empty" if proposal.get("empty") else (proposal.get("patch_sha256") or "not captured")[:12]
    out(f"proposal: {proposal.get('cmd')} ({outcome}, {num(proposal.get('wall_seconds'))}s, attempts "
        f"{proposal.get('attempts')}); candidate.diff sha256 {patch}")
if record.get("applied"):
    out("applied: candidate.diff was applied to the main tree (--apply-on-keep); nothing committed")
    for path in record.get("applied_paths") or []:
        out(f"  {path}")
for index, path in enumerate(record.get("ab_report_paths") or []):
    with open(path, encoding="utf-8") as handle:
        report = json.load(handle)
    out(f"A/B {path}: {report.get('verdict')} (noise floor {(report.get('noise') or {}).get('source')})")
    # The first report in full; the later ones (--raise-power rounds) only what moved.
    for metric in report["overall"]["metrics"]:
        if index and metric["signal"] == "within_noise":
            continue
        row("", metric)
    if len(report.get("tasks") or []) > 1:
        for task in report["tasks"]:
            for metric in task["metrics"]:
                if metric["signal"] != "within_noise":
                    row(f"[{task['task_id']}] ", metric)
PY
    exit "$rc"
fi

# `loop`: one autonomous RSI iteration. Dispatched before the build below:
# the loop drives rsi_replay.py, which builds rsi_signals through this script
# itself when it reads the signals, so building here would only duplicate it.
if [ "${1:-}" = "loop" ]; then
    shift
    exec python3 scripts/rsi_loop.py "$@"
fi

if [ "${RSI_PROFILE:-}" = "release" ]; then
    cargo build --quiet --release --bin rsi_signals
    bin=target/release/rsi_signals
else
    cargo build --quiet --bin rsi_signals
    bin=target/debug/rsi_signals
fi

# `corpus`: dump -> build -> verify. The rebuild reads the counter snapshot
# back from the corpus already on disk (--profile-from-corpus) for the tasks
# the dump carries no frozen profile for, so the legacy tasks keep theirs.
if [ "${1:-}" = "corpus" ]; then
    shift
    corpus="${RSI_CORPUS_DIR:-measurement/corpus}"
    store="${RSI_HISTORY_ROOT:-$HOME/.history_file.sessions}"
    python3 scripts/rsi_corpus.py --dump --store "$store" --signals-bin "$bin" \
        --out "$corpus/source_dump.json" --merge "$@"
    profile_args=()
    if [ -f "$corpus/tasks.jsonl" ]; then
        profile_args=(--profile-from-corpus "$corpus")
    fi
    python3 scripts/rsi_corpus.py --build "$corpus/source_dump.json" --out "$corpus" \
        ${profile_args[@]+"${profile_args[@]}"}
    python3 scripts/rsi_corpus.py --verify "$corpus/source_dump.json" --corpus "$corpus" \
        ${profile_args[@]+"${profile_args[@]}"}
    exit 0
fi

# Any argument (including -h/--help) is passed through untouched.
if [ "$#" -gt 0 ]; then
    exec "$bin" "$@"
fi

# One-click default: the newest `<id>.assets` directory by mtime. A shell loop
# keeps paths with spaces intact; an unmatched glob fails the -d test and falls
# through to the error below.
root="${RSI_HISTORY_ROOT:-$HOME/.history_file.sessions}"
newest=
for dir in "$root"/*.assets; do
    [ -d "$dir" ] || continue
    if [ -z "$newest" ] || [ "$dir" -nt "$newest" ]; then
        newest=$dir
    fi
done
if [ -z "$newest" ]; then
    echo "rsi: no session directory found under $root (expected <id>.assets); set RSI_HISTORY_ROOT or pass --session-id <ID>" >&2
    exit 2
fi
session_id="${newest%.assets}"
session_id="${session_id##*/}"
echo "rsi: using session $session_id" >&2
exec "$bin" --session-id "$session_id"
