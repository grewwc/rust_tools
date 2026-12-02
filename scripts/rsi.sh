#!/bin/bash
# One-click runner for the `rsi_signals` binary (src/bin/rsi_signals.rs) and
# the RSI corpus builder (scripts/rsi_corpus.py).
#
# Builds the binary incrementally (cargo no-ops when it is up to date) and then
# runs the requested command, so there is no manual compile step before taking
# a measurement or adding sessions to the corpus.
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
# ABORT or usage, 3 INCONCLUSIVE). Only the one-click default writes to stderr
# ("rsi: using session <id>"), so stdout is always the binary's JSON.

set -euo pipefail

cd "$(dirname "$0")/.."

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
